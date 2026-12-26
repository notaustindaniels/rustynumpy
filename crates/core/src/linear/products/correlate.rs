//! `correlate` and `convolve` (`_pyarray_correlate` in `multiarray/multiarraymodule.c`,
//! `PyArray_CorrelatemodeConverter` in `multiarray/conversion_utils.c`, `_core/numeric.py`).

use std::str::FromStr;

use super::{Order, behaved, common_dtype, dot_loops, run};
use crate::array::NdArray;
use crate::bail;
use crate::create::{ArrayOpts, array_with};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::operand::Operand;
use crate::s;
use crate::ufuncs;

/// Which part of the correlation or convolution of sequences with `m` and `n` elements to compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CorrelateMode {
    /// Where the sequences overlap completely: `max(m, n) - min(m, n) + 1` elements.
    Valid,
    /// The middle `max(m, n)` elements of `Full`.
    Same,
    /// Wherever the sequences overlap: `m + n - 1` elements.
    Full,
}

/// The names NumPy accepts: `valid`, `same` and `full`.
impl FromStr for CorrelateMode {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "valid" => Ok(CorrelateMode::Valid),
            "same" => Ok(CorrelateMode::Same),
            "full" => Ok(CorrelateMode::Full),
            // Abbreviations and capitals were allowed once.
            _ if s.starts_with(['v', 'V', 's', 'S', 'f', 'F']) => {
                bail!(Value, "Use one of 'valid', 'same', or 'full' for convolve/correlate mode")
            }
            _ => bail!(Value, "mode must be one of 'valid', 'same', or 'full' (got '{s}')"),
        }
    }
}

/// The numbers NumPy accepts: 0 for `valid`, 1 for `same`, 2 for `full`.
impl TryFrom<i64> for CorrelateMode {
    type Error = Error;
    fn try_from(mode: i64) -> Result<Self> {
        match mode {
            0 => Ok(CorrelateMode::Valid),
            1 => Ok(CorrelateMode::Same),
            2 => Ok(CorrelateMode::Full),
            _ if i32::try_from(mode).is_ok() => {
                bail!(Value, "integer convolve/correlate mode must be 0, 1, or 2")
            }
            _ => bail!(Type, "convolve/correlate mode not understood"),
        }
    }
}

/// Options of [`correlate_with`] and [`convolve_with`].
#[derive(Clone, Debug, Default)]
pub struct CorrelateOpts {
    /// By default `Valid` for `correlate` and `Full` for `convolve`.
    pub mode: Option<CorrelateMode>,
    #[doc(hidden)]
    pub __more: (),
}

/// Cross-correlation of two sequences where they overlap completely: `np.correlate(a, v)`.
///
/// Element `k` is the sum of `a[n + k] * conj(v[n])` over `n`.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_core::linear::products::correlate;
/// let c = correlate(&array([1.0, 2.0, 3.0])?, &array([0.0, 1.0, 0.5])?)?;
/// assert_eq!(c.to_vec::<f64>()?, [3.5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn correlate(a: impl Into<Operand>, v: impl Into<Operand>) -> Result<NdArray> {
    correlate_with(a, v, &CorrelateOpts::default())
}

/// `np.correlate(a, v, mode)`
pub fn correlate_with(
    a: impl Into<Operand>,
    v: impl Into<Operand>,
    opts: &CorrelateOpts,
) -> Result<NdArray> {
    let mode = opts.mode.unwrap_or(CorrelateMode::Valid);
    correlation(&a.into().to_array()?, &v.into().to_array()?, mode, true)
}

/// The older `multiarray.correlate`: `v` is not conjugated, and if it is the longer sequence the
/// result is in reverse order.
pub fn correlate_unconjugated(
    a: impl Into<Operand>,
    v: impl Into<Operand>,
    mode: CorrelateMode,
) -> Result<NdArray> {
    correlation(&a.into().to_array()?, &v.into().to_array()?, mode, false)
}

/// Convolution of two sequences: `np.convolve(a, v)`.
///
/// Element `n` is the sum of `a[m] * v[n - m]` over `m`.
pub fn convolve(a: impl Into<Operand>, v: impl Into<Operand>) -> Result<NdArray> {
    convolve_with(a, v, &CorrelateOpts::default())
}

/// `np.convolve(a, v, mode)`
pub fn convolve_with(
    a: impl Into<Operand>,
    v: impl Into<Operand>,
    opts: &CorrelateOpts,
) -> Result<NdArray> {
    let vector = |x: Operand| {
        let x = x.to_array()?;
        if x.ndim() > 0 {
            return Ok(x);
        }
        array_with(&x, &ArrayOpts { copy: None, ndmin: 1, ..Default::default() })
    };
    let (mut a, mut v) = (vector(a.into())?, vector(v.into())?);
    if a.shape()[0] == 0 {
        bail!(Value, "a cannot be empty");
    }
    if v.shape()[0] == 0 {
        bail!(Value, "v cannot be empty");
    }
    if v.shape()[0] > a.shape()[0] {
        (a, v) = (v, a);
    }
    correlation(&a, &v.i(s![..;-1])?, opts.mode.unwrap_or(CorrelateMode::Full), false)
}

/// A contiguous vector of this dtype.
fn vector(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    if a.ndim() < 1 {
        bail!(Value, "object of too small depth for desired array");
    }
    if a.ndim() > 1 {
        bail!(Value, "object too deep for desired array");
    }
    let a = behaved(a, dtype)?;
    // NumPy asks for a writeable array too. The copy of a single element gets another step, see
    // `v_step` below.
    let usable = a.is_c_contiguous() && (a.size() != 1 || a.is_writeable());
    if usable { Ok(a) } else { a.copy_order(Order::C) }
}

/// `conj`: as in `correlate` conjugate `v`, and return the result in the right order also if `v` is
/// the longer sequence.
fn correlation(a: &NdArray, v: &NdArray, mode: CorrelateMode, conj: bool) -> Result<NdArray> {
    let dtype = common_dtype(a, v)?;
    let (mut a, mut v) = (vector(a, &dtype)?, vector(v, &dtype)?);
    if conj && dtype.num().is_complex() {
        v = ufuncs::CONJUGATE.call([v.into()])?;
    }
    if a.size() == 0 {
        bail!(Value, "first array argument cannot be empty");
    }
    if v.size() == 0 {
        bail!(Value, "second array argument cannot be empty");
    }
    let swapped = a.size() < v.size();
    if swapped {
        (a, v) = (v, a);
    }
    let n = v.size();
    // Results for which `v` sticks out at either end.
    let (left, right) = match mode {
        CorrelateMode::Valid => (0, 0),
        CorrelateMode::Same => (n / 2, n - n / 2 - 1),
        CorrelateMode::Full => (n - 1, n - 1),
    };
    let middle = a.size() - n + 1;
    // SAFETY: the loops below write every element.
    let out = unsafe { NdArray::uninit(left + middle + right, &dtype, Order::C)? };
    let Some(loops) = dot_loops(dtype.num()) else {
        bail!(Value, "function not available for this data type");
    };

    let size = dtype.itemsize() as isize;
    // A single element keeps the step it had. If that is negative, as in `convolve`, BLAS does not
    // get to see it, which decides between infinities and NaN in complex products.
    let v_step = v.strides()[0];
    let (first, step) = if swapped && conj { (out.size() - 1, -size) } else { (0, size) };
    // The products of the `n` elements of `a` and `v` from these on, and of the `count - 1` parts
    // of `a` after it, from element `k` of the result on.
    let products = |func, a_start: usize, v_start: usize, n: usize, k: usize, count: usize| {
        // SAFETY: both have these elements, as has the result.
        unsafe {
            let args = [
                a.data_ptr().offset(a_start as isize * size),
                v.data_ptr().offset(v_start as isize * size),
                out.data_ptr().offset(first as isize * size + k as isize * step),
            ];
            run(func, &args, &[count, n], &[size, 0, step, size, v_step])
        }
    };
    for k in 0..left {
        products(loops.dot, 0, left - k, n - left + k, k, 1)?;
    }
    products(loops.correlate, 0, 0, n, left, middle)?;
    for k in 1..=right {
        products(loops.dot, middle - 1 + k, 0, n - k, left + middle - 1 + k, 1)?;
    }
    Ok(out)
}
