//! Copies, conversions and typed access to elements.

use std::marker::PhantomData;

use smallvec::SmallVec;

use super::{NdArray, memory_error};
use crate::args::{Dims, Order};
use crate::cast::{self, CastLoop, CastOpts};
use crate::dtype::{DType, IntoDType, TypeNum};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::object::ObjectRef;
use crate::operand::Operand;
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder};
use crate::strings::vstring;

impl NdArray {
    // ----------------------------------------------------------------- //
    // Whole arrays
    // ----------------------------------------------------------------- //

    /// Independent copy in C order: `a.copy()`.
    pub fn copy(&self) -> Result<NdArray> {
        self.copy_order(Order::C)
    }

    /// Independent copy with the given memory order.
    pub fn copy_order(&self, order: Order) -> Result<NdArray> {
        self.converted(&self.dtype, order)
    }

    /// Copy converted to `dtype`: `a.astype(dtype)`. Like in NumPy, any
    /// conversion is allowed.
    pub fn astype(&self, dtype: impl IntoDType) -> Result<NdArray> {
        self.converted(&dtype.into_dtype()?, Order::K)
    }

    /// Copy with this dtype and order, without checking casting safety.
    pub(crate) fn converted(&self, dtype: &DType, order: Order) -> Result<NdArray> {
        let fortran = match order {
            Order::F => true,
            Order::A => self.is_f_contiguous() && !self.is_c_contiguous(),
            _ => false,
        };
        let out = unsafe {
            match order {
                Order::K => Self::uninit_k_order(&self.shape, dtype, &[&self.strides])?,
                _ if fortran => Self::uninit(&self.shape, dtype, Order::F)?,
                _ => Self::uninit(&self.shape, dtype, Order::C)?,
            }
        };
        out.assign(self)?;
        Ok(out)
    }

    /// Set every element: `a[...] = value`.
    pub fn fill(&self, value: impl Into<Operand>) -> Result<()> {
        self.assign_operand(&value.into())
    }

    /// Elements in C order as `T`. Fails if a value cannot be represented
    /// exactly; to convert on purpose, call [`astype`](NdArray::astype) first.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let n = self.size();
        let kernel = self.exact_reader::<T>()?;
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|_| memory_error(&self.shape, &T::DTYPE, n.saturating_mul(size_of::<T>())))?;
        let mut dst = out.as_mut_ptr() as *mut u8;
        let nest = LoopNest::new(&self.shape, &[(self.data, &self.strides)], NestOrder::C);
        unsafe {
            nest.run(|p, s, n| {
                kernel.call(p[0], s[0], dst, size_of::<T>() as isize, n)?;
                dst = dst.add(n * size_of::<T>());
                Ok(())
            })?;
            out.set_len(n);
        }
        Ok(out)
    }

    /// Kernel that turns elements into `T` or fails.
    fn exact_reader<T: Element>(&self) -> Result<CastLoop> {
        let same = self.dtype.num().canonical() == T::NUM;
        cast::read_cast::<T>(&self.dtype, CastOpts { same_value: !same })
    }

    // ----------------------------------------------------------------- //
    // Single elements
    // ----------------------------------------------------------------- //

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

    /// `a[index] = value`
    pub fn set(&self, index: &[usize], value: impl Into<Operand>) -> Result<()> {
        let p = self.ptr_at(index)?;
        let element =
            unsafe { self.view_raw(p, self.dtype.clone(), SmallVec::new(), SmallVec::new()) };
        element.assign_operand(&value.into())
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

    /// The only element of a size-one array with its own type (`a[()]`).
    pub fn to_scalar(&self) -> Result<Scalar> {
        self.require_single()?;
        if !self.dtype.is_native() {
            return self.astype(self.dtype.to_native())?.to_scalar();
        }
        let (p, size) = (self.data as *const u8, self.dtype.itemsize());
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
                    let v = self.view_layout(0, SmallVec::new(), SmallVec::new())?;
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
