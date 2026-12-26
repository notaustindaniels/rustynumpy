//! Inputs of a call: arrays, and numbers that never become arrays.

use smallvec::SmallVec;

use crate::args::Order;
use crate::array::NdArray;
use crate::cast::{CastOpts, get_cast};
use crate::dtype::{DType, TypeNum};
use crate::element::{Element, c64, c128};
use crate::error::Result;
use crate::operand::WeakScalar;

/// One element of a dtype without references, up to 16 bytes, without an allocation.
#[repr(align(16))]
pub(super) struct Slot([u8; 16]);

impl Slot {
    pub const ZERO: Slot = Slot([0; 16]);
    /// For reading only.
    #[inline]
    pub fn ptr(&self) -> *mut u8 {
        self.0.as_ptr().cast_mut()
    }
}

/// An input of a call.
pub(in crate::ufunc) enum Held<'a> {
    Borrowed(&'a NdArray),
    Owned(Box<NdArray>),
    /// A single element.
    Element(Element16),
    /// A plain number whose dtype is not settled yet.
    Number,
}

/// A zero-dimensional operand on the stack.
pub(in crate::ufunc) struct Element16 {
    slot: Slot,
    dtype: DType,
}

/// Are these the same builtin type of number in native byte order?
#[inline]
pub(in crate::ufunc) fn same_number(a: &DType, b: &DType) -> bool {
    a.num() == b.num()
        && (a.num().is_number() || a.num().is_bool())
        && !a.is_swapped()
        && !b.is_swapped()
}

impl<'a> Held<'a> {
    /// `value` as an element of `dtype`. An integer that is out of range for an
    /// integer dtype is an `OverflowError`.
    pub fn number(value: &WeakScalar, dtype: &DType) -> Result<Held<'a>> {
        Ok(match simple_number(value, dtype) {
            Some(slot) => Held::Element(Element16 { slot, dtype: dtype.clone() }),
            None => Held::Owned(Box::new(value.to_array(dtype)?)),
        })
    }

    /// The operand converted to `dtype`. Floating point errors are reported as errors
    /// of the cast.
    pub fn converted(&self, dtype: &DType) -> Result<Held<'a>> {
        let small = dtype.itemsize() <= size_of::<Slot>() && !dtype.is_refcounted();
        if !small || !self.shape().is_empty() || dtype.itemsize() == 0 {
            let array = match self {
                Held::Borrowed(a) => converted(a, dtype)?,
                Held::Owned(a) => converted(a, dtype)?,
                Held::Element(_) => converted(&self.to_array()?, dtype)?,
                Held::Number => unreachable!("numbers get a dtype first"),
            };
            return Ok(Held::Owned(Box::new(array)));
        }
        let cast = get_cast(self.dtype(), dtype, CastOpts::default())?;
        let mut slot = Slot::ZERO;
        // SAFETY: one element on both sides; the slot is large and aligned enough.
        cast.checked(|| unsafe { cast.call(self.data_ptr(), 0, slot.0.as_mut_ptr(), 0, 1) })?;
        Ok(Held::Element(Element16 { slot, dtype: dtype.clone() }))
    }

    /// The array, unless the operand is a copied single element.
    pub fn array(&self) -> Option<&NdArray> {
        match self {
            Held::Borrowed(a) => Some(a),
            Held::Owned(a) => Some(a),
            _ => None,
        }
    }

    #[inline]
    pub fn dtype(&self) -> &DType {
        match self {
            Held::Borrowed(a) => a.dtype(),
            Held::Owned(a) => a.dtype(),
            Held::Element(e) => &e.dtype,
            Held::Number => unreachable!("numbers get a dtype first"),
        }
    }
    /// The first element. Kernels only read inputs.
    #[inline]
    pub fn data_ptr(&self) -> *mut u8 {
        match self {
            Held::Borrowed(a) => a.data_ptr(),
            Held::Owned(a) => a.data_ptr(),
            Held::Element(e) => e.slot.ptr(),
            Held::Number => std::ptr::null_mut(),
        }
    }
    #[inline]
    pub fn shape(&self) -> &[usize] {
        match self {
            Held::Borrowed(a) => a.shape(),
            Held::Owned(a) => a.shape(),
            _ => &[],
        }
    }
    #[inline]
    pub fn strides(&self) -> &[isize] {
        match self {
            Held::Borrowed(a) => a.strides(),
            Held::Owned(a) => a.strides(),
            _ => &[],
        }
    }
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.array().is_none_or(NdArray::is_aligned)
    }
    /// C and Fortran contiguous?
    #[inline]
    pub fn contiguity(&self) -> (bool, bool) {
        self.array().map_or((true, true), |a| (a.is_c_contiguous(), a.is_f_contiguous()))
    }
    /// The operand as an array of its own.
    pub fn to_array(&self) -> Result<NdArray> {
        match self {
            Held::Borrowed(a) => Ok((*a).clone()),
            Held::Owned(a) => Ok((**a).clone()),
            Held::Element(e) => {
                let array = NdArray::zeros((), &e.dtype)?;
                // SAFETY: one element of a dtype without references.
                unsafe {
                    array.data_ptr().copy_from_nonoverlapping(self.data_ptr(), e.dtype.itemsize());
                }
                Ok(array)
            }
            Held::Number => unreachable!("numbers get a dtype first"),
        }
    }
}

/// New array with the elements of `a` converted to `dtype`.
pub(in crate::ufunc) fn converted(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    // SAFETY: `copy_elements` writes every element.
    let new = unsafe {
        if a.ndim() > 1 {
            NdArray::uninit_k_order(a.shape(), dtype, &[a.strides()])?
        } else {
            NdArray::uninit(SmallVec::from_slice(a.shape()), dtype, Order::C)?
        }
    };
    super::copy_elements(a, &new)?;
    Ok(new)
}

/// The conversions of numbers that need neither a message nor an allocation.
pub(super) fn simple_number(value: &WeakScalar, dtype: &DType) -> Option<Slot> {
    if dtype.is_swapped() {
        return None;
    }
    let mut slot = Slot::ZERO;
    let to = slot.0.as_mut_ptr();
    // SAFETY (all writes): 16 aligned bytes are enough for every type below.
    let (re, im) = match value {
        WeakScalar::Int(v) => {
            let v = v.as_i64()?;
            macro_rules! store {
                ($t:ty) => {
                    unsafe { <$t as Element>::write(to, v.try_into().ok()?) }
                };
            }
            match dtype.num() {
                TypeNum::Byte => store!(i8),
                TypeNum::UByte => store!(u8),
                TypeNum::Short => store!(i16),
                TypeNum::UShort => store!(u16),
                TypeNum::Int => store!(i32),
                TypeNum::UInt => store!(u32),
                TypeNum::Long | TypeNum::LongLong => store!(i64),
                TypeNum::ULong | TypeNum::ULongLong => store!(u64),
                _ => return simple_float(v as f64, 0., dtype, slot),
            }
            return Some(slot);
        }
        WeakScalar::Float(v) => (*v, 0.),
        WeakScalar::Complex(v) if dtype.num().is_complex() => (v.re, v.im),
        WeakScalar::Complex(_) => return None,
    };
    simple_float(re, im, dtype, slot)
}

fn simple_float(re: f64, im: f64, dtype: &DType, mut slot: Slot) -> Option<Slot> {
    let to = slot.0.as_mut_ptr();
    // A finite number that becomes infinite is reported.
    let narrow = |v: f64| Some(v as f32).filter(|f| f.is_finite() || !v.is_finite());
    unsafe {
        match dtype.num() {
            TypeNum::Float => f32::write(to, narrow(re)?),
            TypeNum::Double | TypeNum::LongDouble => f64::write(to, re),
            TypeNum::CFloat => c64::write(to, c64::new(narrow(re)?, narrow(im)?)),
            TypeNum::CDouble | TypeNum::CLongDouble => c128::write(to, c128::new(re, im)),
            _ => return None,
        }
    }
    Some(slot)
}
