//! `round` and `trace` (`PyArray_Round`, `PyArray_Trace` in `multiarray/calculation.c`,
//! `PyArray_Diagonal` in `multiarray/item_selection.c`).

use super::{free_functions, type_number_only};
use crate::args::{Axis, Casting, Dims, Order, Strides, normalize_axis_index};
use crate::array::{NdArray, assign_with, isfortran};
use crate::bail;
use crate::dtype::{DType, TypeArg};
use crate::error::Result;
use crate::ufunc::ReduceOpts;
use crate::umath::ufuncs;

/// Keyword arguments of [`round_with`].
#[derive(Clone, Debug, Default)]
pub struct RoundOpts {
    /// An array with as many elements as the input.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`trace_with`].
#[derive(Clone, Debug)]
pub struct TraceOpts {
    /// Which diagonal: positive ones are above the main diagonal, negative ones below.
    pub offset: isize,
    /// The axes that span the matrices, by default 0 and 1.
    pub axis1: isize,
    pub axis2: isize,
    /// Dtype to compute with and of the result, as for `sum`.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for TraceOpts {
    fn default() -> Self {
        TraceOpts { offset: 0, axis1: 0, axis2: 1, dtype: None, out: None, __more: () }
    }
}

impl NdArray {
    /// Round to the given number of decimals; a negative one rounds to tens, hundreds, and
    /// so on. Halves go to the nearest even value.
    ///
    /// The numbers are scaled by a power of ten and back, so that the last digit of the
    /// result can be off, and large numbers can overflow.
    pub fn round(&self, decimals: i32) -> Result<NdArray> {
        self.round_with(decimals, &RoundOpts::default())
    }

    /// [`NdArray::round`] with keyword arguments.
    pub fn round_with(&self, decimals: i32, opts: &RoundOpts) -> Result<NdArray> {
        let out = opts.out.as_ref();
        if out.is_some_and(|out| out.size() != self.size()) {
            bail!(Value, "invalid output shape");
        }
        let num = self.dtype().num();
        if num.is_complex() {
            let result = match out {
                Some(out) => out.clone(),
                None => self.copy_order(Order::K)?,
            };
            result.set_real(self.real()?.round(decimals)?)?;
            result.set_imag(self.imag()?.round(decimals)?)?;
            return Ok(result);
        }
        if decimals >= 0 && num.is_integer() {
            let Some(out) = out else { return self.copy_order(Order::K) };
            assign_with(out, self, Casting::SameKind, None)?;
            return Ok(out.clone());
        }
        if decimals == 0 {
            let Some(out) = out else { return ufuncs::RINT.call([self.into()]) };
            ufuncs::RINT.call_into([self.into()], out)?;
            return Ok(out.clone());
        }

        let (scale, unscale) = match decimals > 0 {
            true => (&ufuncs::MULTIPLY, &ufuncs::DIVIDE),
            false => (&ufuncs::DIVIDE, &ufuncs::MULTIPLY),
        };
        let factor = power_of_ten(decimals.unsigned_abs().min(i32::MAX as u32));
        let order = if isfortran(self) { Order::F } else { Order::C };
        let back = out.is_none() && num.is_integer();
        let result = match out {
            Some(out) => out.clone(),
            None => {
                let dtype = if back { &DType::F64 } else { self.dtype() };
                // SAFETY: the first ufunc writes all elements, or nobody gets the array.
                unsafe { NdArray::uninit(Dims::from_slice(self.shape()), dtype, order)? }
            }
        };
        scale.call_into([self.into(), factor.into()], &result)?;
        ufuncs::RINT.call_into([(&result).into()], &result)?;
        unscale.call_into([(&result).into(), factor.into()], &result)?;
        if back { result.converted(self.dtype(), order) } else { Ok(result) }
    }

    /// Sum of the diagonals of the matrices in the first two axes.
    pub fn trace(&self) -> Result<NdArray> {
        self.trace_with(&TraceOpts::default())
    }

    /// [`NdArray::trace`] with keyword arguments.
    pub fn trace_with(&self, opts: &TraceOpts) -> Result<NdArray> {
        let TraceOpts { offset, axis1, axis2, dtype, out, __more: () } = opts;
        if [offset, axis1, axis2].iter().any(|v| i32::try_from(**v).is_err()) {
            bail!(Overflow, "Python int too large to convert to C int");
        }
        let opts = ReduceOpts {
            axis: Axis::One(-1),
            dtype: type_number_only(dtype),
            out: out.clone(),
            ..<_>::default()
        };
        ufuncs::ADD.reduce_with(&diagonals(self, *offset, *axis1, *axis2)?, &opts)
    }
}

free_functions! {
    /// Round the elements of `a` to the given number of decimals: see [`NdArray::round`].
    round round_with(decimals: i32) RoundOpts;
    /// Sum of the diagonal of `a`: see [`NdArray::trace`].
    trace trace_with() TraceOpts;
}
pub use round as around;
pub use round_with as around_with;

/// `10 ** n` as NumPy computes it for rounding: by multiplications, so that large powers differ from
/// the closest `f64` in the last digits.
#[doc(hidden)]
pub fn power_of_ten(n: u32) -> f64 {
    const EXACT: [f64; 9] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
    if let Some(p) = EXACT.get(n as usize) {
        return *p;
    }
    let mut p = 1e9_f64;
    for _ in 9..n {
        p *= 10.0;
        if p.is_infinite() {
            break;
        }
    }
    p
}

/// View of the diagonals of the matrices in two axes, along a new last axis.
fn diagonals(a: &NdArray, offset: isize, axis1: isize, axis2: isize) -> Result<NdArray> {
    let ndim = a.ndim();
    if ndim < 2 {
        bail!(Value, "diag requires an array of at least two dimensions");
    }
    let axis1 = normalize_axis_index(axis1, ndim, Some("axis1"))?;
    let axis2 = normalize_axis_index(axis2, ndim, Some("axis2"))?;
    if axis1 == axis2 {
        bail!(Value, "axis1 and axis2 cannot be the same");
    }
    let (rows, columns) = (a.shape()[axis1], a.shape()[axis2]);
    let (down, right) = (a.strides()[axis1], a.strides()[axis2]);
    let skip = offset.unsigned_abs();
    let (n, start) = match offset >= 0 {
        true => (rows.min(columns.saturating_sub(skip)), right),
        false => (columns.min(rows.saturating_sub(skip)), down),
    };
    let (mut shape, mut strides) = (Dims::new(), Strides::new());
    for axis in (0..ndim).filter(|axis| *axis != axis1 && *axis != axis2) {
        shape.push(a.shape()[axis]);
        strides.push(a.strides()[axis]);
    }
    shape.push(n);
    strides.push(down + right);
    // Without elements the start does not matter, and could be anywhere.
    let start = if n == 0 { 0 } else { skip as isize * start };
    a.view_layout(start, shape, strides)
}
