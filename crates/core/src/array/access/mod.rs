//! Copies, conversions and access to elements (`ctors.c`, `methods.c`,
//! `convert.c`).

mod elements;
mod layout;
mod nested;

pub use elements::Iter;
pub(crate) use layout::sized;
pub use nested::NestedList;

use super::assign::{assign_with, is_long, require_cast};
use super::{NdArray, memory_error};
use crate::args::{Casting, Order};
use crate::cast::{self, CastLoop, CastOpts};
use crate::create::{self, IntoArray};
use crate::dtype::{DType, DateTimeUnit, IntoDType, TypeArg, TypeNum};
use crate::element::Element;
use crate::error::Result;
use crate::strided::{LoopNest, NestOrder};

/// Options of [`NdArray::astype_with`].
#[derive(Clone, Debug)]
pub struct AstypeOpts {
    /// Memory order of the result; `K` follows this array.
    pub order: Order,
    /// Which conversions are allowed. `same_value` allows those between numbers,
    /// provided that no value changes.
    pub casting: Casting,
    /// Without `copy`, an array that has the dtype and order already is returned
    /// as it is.
    pub copy: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AstypeOpts {
    fn default() -> Self {
        AstypeOpts { order: Order::K, casting: Casting::Unsafe, copy: true, __more: () }
    }
}

/// Is `dtype` meant as a class, whose parameters are up to the data? True for
/// strings without a length and `datetime64` or `timedelta64` without a unit.
pub(crate) fn as_type_arg(dtype: &DType) -> TypeArg {
    let open_unit =
        dtype.num().is_datetime() && dtype.datetime_meta().base == DateTimeUnit::Generic;
    if dtype.is_unsized() || open_unit {
        TypeArg::Class(dtype.class())
    } else {
        TypeArg::Instance(dtype.clone())
    }
}

/// Can arrays of these dtypes take each other's place without a conversion?
pub(crate) fn same_layout(a: &DType, b: &DType) -> bool {
    is_long(a) == is_long(b) && cast::equiv_types(a, b)
}

impl NdArray {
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
    ///
    /// ```
    /// use rustynumpy_core::{DType, NdArray};
    /// let a = NdArray::from_vec(vec![1.9, -1.9]);
    /// assert_eq!(a.astype(DType::I32)?.to_vec::<i32>()?, [1, -1]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn astype(&self, dtype: impl IntoDType) -> Result<NdArray> {
        self.astype_with(dtype, &AstypeOpts::default())
    }

    /// `a.astype(dtype, order, casting, copy=copy)`. Fails if `casting` does not
    /// allow the conversion.
    pub fn astype_with(&self, dtype: impl IntoDType, opts: &AstypeOpts) -> Result<NdArray> {
        let dtype = self.adapted(&dtype.into_dtype()?)?;
        let ordered = self.has_order(opts.order)
            && (opts.order != Order::A || self.is_c_contiguous() || self.is_f_contiguous());
        if !opts.copy && ordered && same_layout(&dtype, &self.dtype) {
            return Ok(self.clone());
        }
        require_cast(&self.dtype, &dtype, opts.casting, self.ndim() == 0)?;
        let casting = match opts.casting {
            Casting::SameValue => Casting::SameValue,
            _ => Casting::Unsafe,
        };
        self.converted_with(&dtype, opts.order, casting)
    }

    /// The dtype `astype(dtype)` converts to: missing lengths and units come from
    /// the array.
    pub(crate) fn adapted(&self, dtype: &DType) -> Result<DType> {
        match as_type_arg(dtype) {
            TypeArg::Class(class) => cast::adapt_dtype(self, class),
            TypeArg::Instance(dtype) => Ok(dtype),
        }
    }

    /// Is the memory laid out as `order` asks (`STRIDING_OK`)?
    pub(crate) fn has_order(&self, order: Order) -> bool {
        match order {
            Order::K | Order::A => true,
            Order::C => self.is_c_contiguous(),
            Order::F => self.is_f_contiguous(),
        }
    }

    /// Copy with this dtype and order, without checking casting safety.
    pub(crate) fn converted(&self, dtype: &DType, order: Order) -> Result<NdArray> {
        self.converted_with(dtype, order, Casting::Unsafe)
    }

    fn converted_with(&self, dtype: &DType, order: Order, casting: Casting) -> Result<NdArray> {
        // SAFETY: the assignment writes every element.
        let out = unsafe { self.uninit_like(None, dtype, order)? };
        if self.dtype.num() == TypeNum::Object && dtype.subarray_parts().is_some() {
            let made = cast::objects_to_subarrays(self, dtype)?;
            assign_with(&out, &made, casting, None)?;
            return Ok(out);
        }
        if out.ndim() > self.ndim() {
            // The assignment converts to the elements of the subarrays, but there has to be a
            // conversion to the subarrays themselves.
            cast::cast_info(&self.dtype, dtype)?;
        }
        assign_with(&out, &self.with_inner_ones(out.ndim() - self.ndim())?, casting, None)?;
        Ok(out)
    }

    /// View with `n` more axes of length 1 at the end, which broadcasts every
    /// element to the dimensions that a subarray dtype adds to an array.
    pub(crate) fn with_inner_ones(&self, n: usize) -> Result<NdArray> {
        if n == 0 {
            return Ok(self.clone());
        }
        let (mut shape, mut strides) = (self.shape.clone(), self.strides.clone());
        shape.extend(std::iter::repeat_n(1, n));
        strides.extend(std::iter::repeat_n(0, n));
        self.view_layout(0, shape, strides)
    }

    /// Set every element: `a.fill(value)`. The value is one that can be assigned to
    /// a single element, such as a number or a zero-dimensional array.
    pub fn fill(&self, value: impl IntoArray) -> Result<()> {
        create::fill(self, value)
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
        // SAFETY: the runs add up to the `n` elements that were reserved.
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
}
