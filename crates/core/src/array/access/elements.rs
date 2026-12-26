//! Typed and untyped access to single elements (`array_item`, `iterators.c`).

use std::marker::PhantomData;

use smallvec::SmallVec;

use crate::args::Dims;
use crate::array::NdArray;
use crate::create::{self, IntoArray};
use crate::dtype::TypeNum;
use crate::element::Element;
use crate::error::{Error, Result};
use crate::object::ObjectRef;
use crate::operand::Operand;
use crate::scalar::Scalar;
use crate::strings::vstring;

impl NdArray {
    /// Address of the element at `index`, after bounds checking.
    pub fn ptr_at(&self, index: &[usize]) -> Result<*mut u8> {
        if index.len() != self.ndim() {
            return Err(Error::index(format!(
                "expected {} indices, got {}",
                self.ndim(),
                index.len()
            )));
        }
        let mut p = self.data;
        for (ax, (&i, (&n, &s))) in
            index.iter().zip(self.shape.iter().zip(&self.strides)).enumerate()
        {
            if i >= n {
                return Err(Error::index(format!(
                    "index {i} is out of bounds for axis {ax} with size {n}"
                )));
            }
            p = p.wrapping_offset(i as isize * s);
        }
        Ok(p)
    }

    unsafe fn read_at<T: Element>(&self, p: *const u8) -> Result<T> {
        let kernel = self.exact_reader::<T>()?;
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        unsafe {
            kernel.call(p, 0, out.as_mut_ptr() as *mut u8, 0, 1)?;
            Ok(out.assume_init())
        }
    }

    /// Element at `index` as `T`, or an error if `T` cannot hold it exactly.
    pub fn get<T: Element>(&self, index: &[usize]) -> Result<T> {
        let p = self.ptr_at(index)?;
        unsafe { self.read_at(p) }
    }

    /// `a[index] = value`. The value is a number, a scalar or a zero-dimensional
    /// array; numbers must fit the dtype. Structured elements also take tuples.
    pub fn set(&self, index: &[usize], value: impl IntoArray) -> Result<()> {
        let element = self.element_at(self.ptr_at(index)?);
        match value.as_weak() {
            Some(v) => element.assign_operand(&Operand::Weak(v)),
            None => create::assign_element(&element, &value.into_nested()),
        }
    }

    /// Address of element `i` in C order, which must exist.
    pub(crate) fn ptr_flat(&self, mut i: usize) -> *mut u8 {
        debug_assert!(i < self.size());
        if let &[s] = &self.strides[..] {
            return self.data.wrapping_offset(i as isize * s);
        }
        let mut p = self.data;
        for (&n, &s) in self.shape.iter().zip(&self.strides).rev() {
            p = p.wrapping_offset((i % n) as isize * s);
            i /= n;
        }
        p
    }

    /// Zero-dimensional view of element `i` in C order, which must exist.
    pub(crate) fn view_element(&self, i: usize) -> NdArray {
        self.element_at(self.ptr_flat(i))
    }

    /// View of the element at `p`, an address inside of this array.
    fn element_at(&self, p: *mut u8) -> NdArray {
        // SAFETY: all callers pass the address of an element.
        unsafe { self.view_raw(p, self.dtype.clone(), SmallVec::new(), SmallVec::new()) }
    }

    /// The only element of a size-one array as `T`:
    /// `let m: f64 = a.mean(None)?.item()?;`
    pub fn item<T: Element>(&self) -> Result<T> {
        self.require_single()?;
        unsafe { self.read_at(self.data) }
    }

    fn require_single(&self) -> Result<()> {
        if self.size() == 1 {
            Ok(())
        } else {
            Err(Error::value("can only convert an array of size 1 to a Python scalar"))
        }
    }

    /// `a.item(index)`: one element as a detached value. A single number counts
    /// the elements in C order; otherwise there is one for each axis. Negative
    /// ones count from the end. Without any, the array must have size one.
    pub fn item_at(&self, index: &[isize]) -> Result<Scalar> {
        let mut p = self.data;
        match index {
            [] => return self.to_scalar(),
            &[flat] if self.ndim() != 1 => {
                let size = self.size();
                let Some(i) = wrap_index(flat, size) else {
                    crate::bail!(Index, "index {flat} is out of bounds for size {size}");
                };
                p = self.ptr_flat(i);
            }
            _ if index.len() == self.ndim() => {
                for (ax, &i) in index.iter().enumerate() {
                    let n = self.shape[ax];
                    let Some(i) = wrap_index(i, n) else {
                        crate::bail!(
                            Index,
                            "index {i} is out of bounds for axis {ax} with size {n}"
                        );
                    };
                    p = p.wrapping_offset(i as isize * self.strides[ax]);
                }
            }
            _ => crate::bail!(Value, "incorrect number of indices for array"),
        }
        // SAFETY: the address of an element.
        unsafe { self.scalar_at(p) }
    }

    /// The only element of a size-one array with its own type (`a[()]`).
    pub fn to_scalar(&self) -> Result<Scalar> {
        self.require_single()?;
        // SAFETY: the address of the only element.
        unsafe { self.scalar_at(self.data) }
    }

    /// The element at `p` with its own type.
    ///
    /// # Safety
    /// `p` must be the address of an element of this array.
    pub(crate) unsafe fn scalar_at(&self, mut p: *mut u8) -> Result<Scalar> {
        let size = self.dtype.itemsize();
        let mut native: SmallVec<[u8; 16]>;
        match self.dtype.num() {
            // A structured element is a view, whatever the byte order of its fields.
            TypeNum::Void => {}
            TypeNum::User if !self.dtype.is_native() => {
                return self.element_at(p).astype(self.dtype.to_native())?.to_scalar();
            }
            num if self.dtype.is_swapped() => {
                let part = match num {
                    TypeNum::Unicode => 4,
                    _ if num.is_complex() => size / 2,
                    _ => size.max(1),
                };
                native = SmallVec::from_slice(unsafe { std::slice::from_raw_parts(p, size) });
                native.chunks_exact_mut(part).for_each(<[u8]>::reverse);
                p = native.as_mut_ptr();
            }
            _ => {}
        }
        unsafe {
            if let Some(v) = Scalar::read_number(self.dtype.num(), p) {
                return Ok(v);
            }
            Ok(match self.dtype.num() {
                TypeNum::String => {
                    let mut v = std::slice::from_raw_parts(p, size).to_vec();
                    v.truncate(v.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1));
                    Scalar::Bytes(v)
                }
                TypeNum::Unicode => {
                    let read = |i| (p as *const u32).add(i).read_unaligned();
                    let mut v: Vec<u32> = (0..size / 4).map(read).collect();
                    v.truncate(v.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1));
                    Scalar::Str(v)
                }
                TypeNum::VString => Scalar::VString(vstring::get(p).map(str::to_owned)),
                TypeNum::DateTime => Scalar::DateTime(i64::read(p), self.dtype.datetime_meta()),
                TypeNum::TimeDelta => Scalar::TimeDelta(i64::read(p), self.dtype.datetime_meta()),
                TypeNum::Object => Scalar::Object(ObjectRef::load(p)),
                _ => {
                    let v = self.element_at(p);
                    // Only elements with fields are references into the array.
                    let v = if self.dtype.has_fields() { v } else { v.copy()? };
                    Scalar::Void(Box::new(v))
                }
            })
        }
    }

    /// Iterate over the elements in C order. `T` must be this array's exact
    /// element type.
    pub fn iter<T: Element>(&self) -> Result<Iter<'_, T>> {
        if self.dtype.num().canonical() != T::NUM || self.dtype.is_swapped() {
            return Err(Error::type_(format!(
                "cannot iterate over {:?} as {:?}",
                self.dtype,
                T::DTYPE
            )));
        }
        Ok(Iter {
            array: self,
            index: SmallVec::from_elem(0, self.ndim()),
            ptr: self.data,
            left: self.size(),
            _elem: PhantomData,
        })
    }
}

/// Position from the start, or `None` if there is no such element.
fn wrap_index(i: isize, n: usize) -> Option<usize> {
    let i = if i < 0 { i.checked_add_unsigned(n)? } else { i };
    usize::try_from(i).ok().filter(|&i| i < n)
}

/// C-order element iterator returned by [`NdArray::iter`].
pub struct Iter<'a, T> {
    array: &'a NdArray,
    index: Dims,
    ptr: *mut u8,
    left: usize,
    _elem: PhantomData<T>,
}

impl<T: Element> Iterator for Iter<'_, T> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let v = unsafe { T::read(self.ptr) };
        let a = self.array;
        for ax in (0..a.shape.len()).rev() {
            self.index[ax] += 1;
            if self.index[ax] < a.shape[ax] {
                self.ptr = self.ptr.wrapping_offset(a.strides[ax]);
                break;
            }
            self.ptr = self.ptr.wrapping_offset(-a.strides[ax] * (a.shape[ax] as isize - 1));
            self.index[ax] = 0;
        }
        Some(v)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}
impl<T: Element> ExactSizeIterator for Iter<'_, T> {}
