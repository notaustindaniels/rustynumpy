//! The N-dimensional array.

use std::marker::PhantomData;
use std::sync::Arc;

use bitflags::bitflags;
use smallvec::SmallVec;

use crate::args::{
    Dims, IntoShape, MAXDIMS, Order, Strides, c_strides, checked_size, f_strides, fmt_shape,
};
use crate::cast::{self, CastTo};
use crate::dtype::DType;
use crate::element::Element;
use crate::error::{Detail, Error, ErrorKind, Result};
use crate::scalar::Scalar;
use crate::storage::Storage;
use crate::strided::{LoopNest, NestOrder, best_axis_order};

bitflags! {
    /// Array flags with the bit values of NumPy's C API.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct ArrayFlags: u32 {
        const C_CONTIGUOUS = 0x0001;
        const F_CONTIGUOUS = 0x0002;
        const OWNDATA = 0x0004;
        const ALIGNED = 0x0100;
        const WRITEABLE = 0x0400;
        const WRITEBACKIFCOPY = 0x2000;
    }
}

/// An N-dimensional, strided, dynamically typed array.
///
/// `NdArray` is a *handle*: like assigning a NumPy array to a new name,
/// `clone()` shares the elements, and so do views made by slicing, `reshape`
/// or `transpose`. Writing through one handle is visible through all others.
/// Use [`NdArray::copy`] for an independent array.
///
/// # Thread safety
///
/// Because handles alias mutable memory, `NdArray` is neither `Send` nor
/// `Sync`. All element access goes through raw pointer reads and writes, never
/// through long-lived `&[T]`/`&mut [T]`, which is what makes aliasing handles
/// sound within one thread.
#[derive(Clone)]
pub struct NdArray {
    data: *mut u8,
    dtype: DType,
    shape: Dims,
    strides: Strides,
    flags: ArrayFlags,
    storage: Arc<Storage>,
}

impl NdArray {
    // ----------------------------------------------------------------- //
    // Construction
    // ----------------------------------------------------------------- //

    /// Assemble an array from raw parts and compute its flags.
    ///
    /// # Safety
    /// Every element reachable through `data`, `shape` and `strides` must lie
    /// inside `storage` and hold an initialised value of `dtype`.
    pub unsafe fn from_raw_parts(
        storage: Arc<Storage>,
        data: *mut u8,
        dtype: DType,
        shape: Dims,
        strides: Strides,
        writeable: bool,
    ) -> NdArray {
        debug_assert_eq!(shape.len(), strides.len());
        let mut a = NdArray { data, dtype, shape, strides, flags: ArrayFlags::empty(), storage };
        a.flags.set(ArrayFlags::WRITEABLE, writeable);
        a.update_flags();
        a
    }

    fn allocate(shape: Dims, dtype: DType, strides: Strides, zero: bool) -> Result<NdArray> {
        // Subarray dtypes add their dimensions to the array's.
        if let Some((base, sub)) = dtype.subarray_parts() {
            let base = base.clone();
            let order_f = !strides.is_empty()
                && strides.len() > 1
                && strides[0].unsigned_abs() < strides[strides.len() - 1].unsigned_abs();
            let mut full = shape;
            full.extend_from_slice(sub);
            let st = if order_f {
                f_strides(&full, base.itemsize())
            } else {
                c_strides(&full, base.itemsize())
            };
            return Self::allocate(full, base, st, zero);
        }
        if shape.len() > MAXDIMS {
            return Err(Error::value(format!(
                "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
                shape.len()
            )));
        }
        let too_big = || {
            Error::value(
                "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.",
            )
        };
        let count = checked_size(&shape).ok_or_else(too_big)?;
        let nbytes = count
            .checked_mul(dtype.itemsize())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(too_big)?;
        let storage = if zero || dtype.is_refcounted() {
            Storage::zeroed(nbytes)
        } else {
            unsafe { Storage::uninit(nbytes) }
        };
        let Some(mut storage) = storage else {
            return Err(memory_error(&shape, &dtype, nbytes));
        };
        storage.set_items(dtype.clone(), count);
        let data = storage.as_ptr();
        let mut a =
            unsafe { Self::from_raw_parts(Arc::new(storage), data, dtype, shape, strides, true) };
        a.flags.insert(ArrayFlags::OWNDATA);
        Ok(a)
    }

    /// New zero-filled array (`np.zeros`). Zero bytes are the zero value of
    /// every dtype; object elements become `None` and must be filled in.
    pub fn zeros(shape: impl IntoShape, dtype: impl Into<DType>) -> Result<NdArray> {
        Self::zeros_order(shape, dtype, Order::C)
    }

    /// [`NdArray::zeros`] with a memory order (`F` or C for everything else).
    pub fn zeros_order(
        shape: impl IntoShape,
        dtype: impl Into<DType>,
        order: Order,
    ) -> Result<NdArray> {
        let (shape, dtype) = (shape.into_shape(), dtype.into());
        let st = strides_for(&shape, &dtype, order);
        Self::allocate(shape, dtype, st, true)
    }

    /// New array without initialised contents, for outputs that are about to
    /// be overwritten completely.
    ///
    /// # Safety
    /// Every element must be written before it is read. (Refcounted dtypes are
    /// zeroed, so they are always safe.)
    pub unsafe fn uninit(
        shape: impl IntoShape,
        dtype: impl Into<DType>,
        order: Order,
    ) -> Result<NdArray> {
        let (shape, dtype) = (shape.into_shape(), dtype.into());
        let st = strides_for(&shape, &dtype, order);
        Self::allocate(shape, dtype, st, false)
    }

    /// Like [`NdArray::uninit`], laid out so that iterating it matches the
    /// combined memory order of `like` (the `order='K'` rule).
    ///
    /// # Safety
    /// See [`NdArray::uninit`]. All stride lists must have one entry per axis.
    pub unsafe fn uninit_k_order(
        shape: &[usize],
        dtype: impl Into<DType>,
        like: &[&[isize]],
    ) -> Result<NdArray> {
        let dtype = dtype.into();
        let mut st: Strides = SmallVec::from_elem(0, shape.len());
        let mut acc = dtype.itemsize() as isize;
        for &ax in best_axis_order(shape, like).iter().rev() {
            st[ax] = acc;
            acc *= shape[ax].max(1) as isize;
        }
        Self::allocate(SmallVec::from_slice(shape), dtype, st, false)
    }

    /// One-dimensional array taking ownership of `v` without copying.
    pub fn from_vec<T: Element>(v: Vec<T>) -> NdArray {
        let n = v.len();
        let storage = Storage::from_vec(v);
        let data = storage.as_ptr();
        let mut a = unsafe {
            Self::from_raw_parts(
                Arc::new(storage),
                data,
                T::DTYPE,
                SmallVec::from_slice(&[n]),
                SmallVec::from_slice(&[size_of::<T>() as isize]),
                true,
            )
        };
        a.flags.insert(ArrayFlags::OWNDATA);
        a
    }

    /// Array of the given shape taking ownership of C-ordered data.
    pub fn from_shape_vec<T: Element>(shape: impl IntoShape, v: Vec<T>) -> Result<NdArray> {
        let shape = shape.into_shape();
        if checked_size(&shape) != Some(v.len()) {
            return Err(Error::value(format!(
                "cannot reshape array of size {} into shape {}",
                v.len(),
                fmt_shape(&shape)
            )));
        }
        let mut a = Self::from_vec(v);
        a.strides = c_strides(&shape, a.dtype.itemsize());
        a.shape = shape;
        a.update_flags();
        Ok(a)
    }

    /// One-dimensional array copying `s`.
    pub fn from_slice<T: Element>(s: &[T]) -> NdArray {
        Self::from_vec(s.to_vec())
    }

    /// Zero-dimensional array holding `v`.
    pub fn from_elem<T: Element>(v: T) -> NdArray {
        let mut a = Self::from_vec(vec![v]);
        a.shape = SmallVec::new();
        a.strides = SmallVec::new();
        a.update_flags();
        a
    }

    // ----------------------------------------------------------------- //
    // Attributes
    // ----------------------------------------------------------------- //

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Byte step along each axis.
    #[inline]
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    /// Number of elements.
    #[inline]
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    #[inline]
    pub fn itemsize(&self) -> usize {
        self.dtype.itemsize()
    }
    /// `size * itemsize`, not counting gaps between elements.
    pub fn nbytes(&self) -> usize {
        self.size() * self.itemsize()
    }
    #[inline]
    pub fn dtype(&self) -> &DType {
        &self.dtype
    }
    #[inline]
    pub fn flags(&self) -> ArrayFlags {
        self.flags
    }
    /// Address of the first element.
    #[inline]
    pub fn data_ptr(&self) -> *mut u8 {
        self.data
    }
    /// The memory block this array keeps alive.
    #[inline]
    pub fn storage(&self) -> &Arc<Storage> {
        &self.storage
    }
    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        self.flags.contains(ArrayFlags::C_CONTIGUOUS)
    }
    #[inline]
    pub fn is_f_contiguous(&self) -> bool {
        self.flags.contains(ArrayFlags::F_CONTIGUOUS)
    }
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.flags.contains(ArrayFlags::ALIGNED)
    }
    #[inline]
    pub fn is_writeable(&self) -> bool {
        self.flags.contains(ArrayFlags::WRITEABLE)
    }

    /// Error for writes to read-only arrays.
    pub fn require_writeable(&self) -> Result<()> {
        if self.is_writeable() {
            Ok(())
        } else {
            Err(Error::value("assignment destination is read-only"))
        }
    }

    /// Set the writeable flag of *this handle* (views keep theirs).
    pub fn set_writeable(&mut self, writeable: bool) {
        self.flags.set(ArrayFlags::WRITEABLE, writeable);
    }

    /// Recompute the contiguity and alignment flags from the layout.
    pub(crate) fn update_flags(&mut self) {
        let item = self.dtype.itemsize() as isize;
        let (mut c, mut f) = (true, true);
        if !self.shape.contains(&0) {
            let mut sd = item;
            for (&n, &s) in self.shape.iter().zip(&self.strides).rev() {
                if n != 1 {
                    c &= s == sd;
                    sd = sd.wrapping_mul(n as isize);
                }
            }
            let mut sd = item;
            for (&n, &s) in self.shape.iter().zip(&self.strides) {
                if n != 1 {
                    f &= s == sd;
                    sd = sd.wrapping_mul(n as isize);
                }
            }
        }
        self.flags.set(ArrayFlags::C_CONTIGUOUS, c);
        self.flags.set(ArrayFlags::F_CONTIGUOUS, f);

        let align = self.dtype.alignment().max(1);
        let aligned = self.shape.contains(&0) || {
            let mut bits = self.data as usize;
            for (&n, &s) in self.shape.iter().zip(&self.strides) {
                if n > 1 {
                    bits |= s as usize;
                }
            }
            bits.is_multiple_of(align)
        };
        self.flags.set(ArrayFlags::ALIGNED, aligned);
    }

    // ----------------------------------------------------------------- //
    // Views
    // ----------------------------------------------------------------- //

    /// New handle to the same elements with a different layout. The view is as
    /// writeable as `self` and never owns its data.
    ///
    /// # Safety
    /// Same contract as [`NdArray::from_raw_parts`].
    pub unsafe fn view_raw(
        &self,
        data: *mut u8,
        dtype: DType,
        shape: Dims,
        strides: Strides,
    ) -> NdArray {
        unsafe {
            Self::from_raw_parts(
                self.storage.clone(),
                data,
                dtype,
                shape,
                strides,
                self.is_writeable(),
            )
        }
    }

    /// `a.view()`: another handle to the same elements.
    pub fn view(&self) -> NdArray {
        let mut v = self.clone();
        v.flags.remove(ArrayFlags::OWNDATA);
        v
    }

    /// Reverse the axes (`a.T`).
    pub fn t(&self) -> NdArray {
        let mut v = self.view();
        v.shape.reverse();
        v.strides.reverse();
        v.update_flags();
        v
    }

    /// Strides that broadcast `self` to `shape`, or `None` if incompatible.
    pub fn broadcast_strides(&self, shape: &[usize]) -> Option<Strides> {
        let lead = shape.len().checked_sub(self.ndim())?;
        let mut st: Strides = SmallVec::from_elem(0, shape.len());
        for i in 0..self.ndim() {
            let (have, want) = (self.shape[i], shape[lead + i]);
            if have == want {
                st[lead + i] = if have == 1 { 0 } else { self.strides[i] };
            } else if have != 1 {
                return None;
            }
        }
        Some(st)
    }

    /// Read-only view broadcast to `shape` (`np.broadcast_to`).
    pub fn broadcast_to(&self, shape: impl IntoShape) -> Result<NdArray> {
        let shape = shape.into_shape();
        let Some(st) = self.broadcast_strides(&shape) else {
            return Err(Error::value(format!(
                "operands could not be broadcast together with remapped shapes \
                 [original->remapped]: {}  and requested shape {}",
                fmt_shape(&self.shape),
                fmt_shape(&shape)
            )));
        };
        let mut v = unsafe { self.view_raw(self.data, self.dtype.clone(), shape, st) };
        v.set_writeable(false);
        Ok(v)
    }

    // ----------------------------------------------------------------- //
    // Copying and conversion
    // ----------------------------------------------------------------- //

    /// Independent copy with the given memory order.
    pub fn copy(&self, order: Order) -> Result<NdArray> {
        self.convert(&self.dtype.clone(), order)
    }

    /// Copy converted to `dtype` without checking casting safety.
    pub fn convert(&self, dtype: &DType, order: Order) -> Result<NdArray> {
        let out = unsafe {
            match order {
                Order::K => Self::uninit_k_order(&self.shape, dtype, &[&self.strides])?,
                Order::A if self.is_f_contiguous() && !self.is_c_contiguous() => {
                    Self::uninit(&self.shape[..], dtype, Order::F)?
                }
                Order::A => Self::uninit(&self.shape[..], dtype, Order::C)?,
                o => Self::uninit(&self.shape[..], dtype, o)?,
            }
        };
        out.assign(self)?;
        Ok(out)
    }

    /// `self[...] = src` with broadcasting and unchecked ("unsafe") casting.
    ///
    /// Overlapping memory is not handled here yet: see the `overlap` module.
    pub fn assign(&self, src: &NdArray) -> Result<()> {
        self.require_writeable()?;
        let Some(src_st) = src.broadcast_strides(&self.shape) else {
            return Err(Error::value(format!(
                "could not broadcast input array from shape {} into shape {}",
                fmt_shape(&src.shape),
                fmt_shape(&self.shape)
            )));
        };
        let kernel = cast::get_cast(&src.dtype, &self.dtype)?;
        let nest = LoopNest::new(
            &self.shape,
            &[(self.data, &self.strides), (src.data, &src_st)],
            NestOrder::Any,
        );
        unsafe { nest.run(|p, s, n| kernel.call(p[1], s[1], p[0], s[0], n)) }
    }

    /// Set every element to `value` (converted to this array's dtype).
    pub fn fill<T: Element>(&self, value: T) -> Result<()> {
        self.assign(&NdArray::from_elem(value))
    }

    /// Elements in C order, converted to `T`.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let n = self.size();
        let mut out: Vec<T> = Vec::with_capacity(n);
        let kernel = cast::get_cast(&self.dtype, &T::DTYPE)?;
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

    /// Element at `index`, converted to `T`.
    pub fn get<T: Element>(&self, index: &[usize]) -> Result<T> {
        let p = self.ptr_at(index)?;
        let kernel = cast::get_cast(&self.dtype, &T::DTYPE)?;
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        unsafe {
            kernel.call(p, 0, out.as_mut_ptr() as *mut u8, 0, 1)?;
            Ok(T::read(out.as_ptr() as *const u8))
        }
    }

    /// Store `value` at `index`, converted to this array's dtype.
    pub fn set<T: Element>(&self, index: &[usize], value: T) -> Result<()> {
        self.require_writeable()?;
        let p = self.ptr_at(index)?;
        let kernel = cast::get_cast(&T::DTYPE, &self.dtype)?;
        unsafe { kernel.call(&value as *const T as *const u8, 0, p, 0, 1) }
    }

    /// The only element of a size-one array (`a.item()`), numeric dtypes only
    /// until the scalar module covers the rest.
    pub fn item(&self) -> Result<Scalar> {
        if self.size() != 1 {
            return Err(Error::value("can only convert an array of size 1 to a Python scalar"));
        }
        let native = if self.dtype.is_native() {
            self.clone()
        } else {
            self.convert(&self.dtype.to_native(), Order::K)?
        };
        unsafe { Scalar::read_number(native.dtype.num(), native.data) }
            .ok_or_else(|| Error::not_implemented(format!("item() for {:?}", self.dtype)))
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

/// Placeholder until the printing module provides NumPy's `repr`.
impl std::fmt::Debug for NdArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NdArray(shape={:?}, dtype={})", self.shape(), self.dtype)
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

fn strides_for(shape: &[usize], dtype: &DType, order: Order) -> Strides {
    match order {
        Order::F => f_strides(shape, dtype.itemsize()),
        _ => c_strides(shape, dtype.itemsize()),
    }
}

fn memory_error(shape: &[usize], dtype: &DType, nbytes: usize) -> Error {
    const UNITS: [&str; 7] = ["bytes", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let unit = (nbytes.max(1).ilog2() / 10).min(6) as usize;
    let value = nbytes as f64 / 1024f64.powi(unit as i32);
    let amount = if unit == 0 {
        format!("{nbytes} bytes")
    } else {
        let digits = if value < 10.0 {
            2
        } else if value < 100.0 {
            1
        } else {
            0
        };
        format!("{value:.digits$} {}", UNITS[unit])
    };
    let shape_text = match shape {
        [n] => format!("({n},)"),
        _ => format!("({})", shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    };
    Error::with_detail(
        ErrorKind::Memory,
        format!(
            "Unable to allocate {amount} for an array with shape {shape_text} and data type {dtype}"
        ),
        Detail::Memory { shape: shape.to_vec(), dtype: dtype.clone() },
    )
}

// `CastTo` is re-exported for kernels that convert single values.
#[allow(unused_imports)]
use CastTo as _;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_share_memory() {
        let a = NdArray::from_shape_vec([2, 3], vec![1i64, 2, 3, 4, 5, 6]).unwrap();
        let t = a.t();
        assert_eq!(t.shape(), &[3, 2]);
        assert!(t.is_f_contiguous() && !t.is_c_contiguous());
        assert_eq!(t.to_vec::<i64>().unwrap(), vec![1, 4, 2, 5, 3, 6]);
        t.set(&[2, 0], 30i64).unwrap();
        assert_eq!(a.get::<i64>(&[0, 2]).unwrap(), 30);
        assert_eq!(a.iter::<i64>().unwrap().collect::<Vec<_>>(), vec![1, 2, 30, 4, 5, 6]);
    }

    #[test]
    fn conversion_and_broadcast_assign() {
        let a = NdArray::from_vec(vec![1.9f64, -1.9, f64::NAN]);
        let b = a.convert(&DType::I32, Order::K).unwrap();
        assert_eq!(b.to_vec::<i32>().unwrap(), vec![1, -1, i32::MIN]);
        let z = NdArray::zeros([2, 3], DType::F32).unwrap();
        z.assign(&b).unwrap();
        assert_eq!(z.get::<f64>(&[1, 1]).unwrap(), -1.0);
        assert!(z.assign(&NdArray::zeros(4, DType::F32).unwrap()).is_err());
    }

    #[test]
    fn read_only_and_errors() {
        let mut a = NdArray::zeros(3, DType::U8).unwrap();
        a.set_writeable(false);
        assert_eq!(a.fill(1u8).unwrap_err().kind(), ErrorKind::Value);
        let e = NdArray::zeros([1 << 40, 1 << 10], DType::F64).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Memory);
        assert_eq!(
            e.message(),
            "Unable to allocate 8.00 PiB for an array with shape (1099511627776, 1024) and data type float64"
        );
    }

    #[test]
    fn k_order_copy_keeps_layout() {
        let a = NdArray::zeros([2, 3, 4], DType::F64).unwrap();
        let t = a.t().copy(Order::K).unwrap();
        assert_eq!(t.strides(), a.t().strides());
        assert_eq!(a.t().copy(Order::C).unwrap().strides(), &[48, 16, 8]);
    }
}
