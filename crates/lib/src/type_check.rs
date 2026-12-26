//! `nan_to_num`, `real_if_close`, `iscomplex`, `isreal` (`lib/_type_check_impl.py`) and
//! `asarray_chkfinite` (`lib/_function_base_impl.py`).

use rustynumpy_core::args::Order;
use rustynumpy_core::create::{
    ArrayOpts, AsarrayOpts, CopytoOpts, IntoArray, array_with, asanyarray, asarray_with,
    copyto_with,
};
use rustynumpy_core::dtype::info::finfo;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::{DType, NdArray, Operand, Result, bail, umath};

use crate::functions::{isneginf, isposinf};
use crate::number::{mul, truth};

/// Which elements have an imaginary part other than zero: `np.iscomplex(x)`.
///
/// ```
/// use rustynumpy_core::c128;
/// use rustynumpy_lib::type_check::iscomplex;
/// let x = [c128::new(1.0, 1.0), c128::new(1.0, 0.0)];
/// assert_eq!(iscomplex(x)?.to_vec::<bool>()?, [true, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn iscomplex(x: impl IntoArray) -> Result<NdArray> {
    let x = asanyarray(x)?;
    if x.dtype().num().is_complex() {
        return x.imag()?.ne(0);
    }
    NdArray::zeros(x.shape(), DType::BOOL)
}

/// Which elements have an imaginary part of zero: `np.isreal(x)`.
pub fn isreal(x: impl IntoArray) -> Result<NdArray> {
    asanyarray(x)?.imag()?.eq(0)
}

/// Options of [`nan_to_num_with`].
#[derive(Clone, Debug)]
pub struct NanToNumOpts {
    /// Write to a copy (`Some(true)`) or to the array itself: only if that is possible
    /// (`None`), or with an error otherwise (`Some(false)`).
    pub copy: Option<bool>,
    /// Replacement for NaN: a number, or an array of them.
    pub nan: Operand,
    /// Replacement for infinity, the largest finite number of the dtype by default.
    pub posinf: Option<Operand>,
    /// Replacement for negative infinity, the smallest finite number by default.
    pub neginf: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for NanToNumOpts {
    fn default() -> Self {
        NanToNumOpts { copy: Some(true), nan: 0.0.into(), posinf: None, neginf: None, __more: () }
    }
}

/// A copy with 0 for NaN and very large numbers for infinities: `np.nan_to_num(x)`. The parts of
/// complex numbers are treated on their own.
///
/// ```
/// use rustynumpy_lib::type_check::nan_to_num;
/// let y = nan_to_num([f64::NAN, f64::INFINITY, 1.5])?;
/// assert_eq!(y.to_vec::<f64>()?, [0.0, f64::MAX, 1.5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nan_to_num(x: impl IntoArray) -> Result<NdArray> {
    nan_to_num_with(x, &NanToNumOpts::default())
}

/// `np.nan_to_num(x, copy, nan, posinf, neginf)`
pub fn nan_to_num_with(x: impl IntoArray, opts: &NanToNumOpts) -> Result<NdArray> {
    let x = array_with(x, &ArrayOpts { copy: opts.copy, ..Default::default() })?;
    let num = x.dtype().num();
    let parts = if num.is_complex() {
        vec![x.real()?, x.imag()?]
    } else if num.is_float() {
        vec![x.clone()]
    } else {
        return Ok(x);
    };
    let dtype = parts[0].dtype().to_native();
    let limits = finfo(&dtype)?;
    let limit = |given: &Option<Operand>, value: f64| match given {
        Some(v) => Ok(v.clone()),
        None => NdArray::from_elem(value).astype(&dtype).map(Operand::from),
    };
    let largest = limit(&opts.posinf, limits.max)?;
    let smallest = limit(&opts.neginf, limits.min)?;
    for part in &parts {
        // All masks come first, as a replacement can be infinite itself.
        let masks = [umath::isnan(part)?, isposinf(part)?, isneginf(part)?];
        for (value, mask) in [&opts.nan, &largest, &smallest].into_iter().zip(masks) {
            let opts = CopytoOpts { where_: Some(mask), ..Default::default() };
            copyto_with(part, value, &opts)?;
        }
    }
    Ok(x)
}

/// Options of [`real_if_close_with`].
#[derive(Clone, Debug)]
pub struct RealIfCloseOpts {
    /// Largest imaginary part that counts as zero: in machine epsilons if this is more than 1,
    /// otherwise the number itself.
    pub tol: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for RealIfCloseOpts {
    fn default() -> Self {
        RealIfCloseOpts { tol: 100.into(), __more: () }
    }
}

/// The real parts if all imaginary parts are close to zero, otherwise the array itself:
/// `np.real_if_close(a)`.
///
/// ```
/// use rustynumpy_core::c128;
/// use rustynumpy_lib::type_check::real_if_close;
/// let a = real_if_close([c128::new(2.1, 4e-14), c128::new(5.2, 3e-15)])?;
/// assert_eq!(a.to_vec::<c128>()?[0].im, 4e-14);
/// let a = real_if_close([c128::new(2.1, 4e-15), c128::new(5.2, 3e-15)])?;
/// assert_eq!(a.to_vec::<f64>()?, [2.1, 5.2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn real_if_close(a: impl IntoArray) -> Result<NdArray> {
    real_if_close_with(a, &RealIfCloseOpts::default())
}

/// `np.real_if_close(a, tol)`
pub fn real_if_close_with(a: impl IntoArray, opts: &RealIfCloseOpts) -> Result<NdArray> {
    let a = asanyarray(a)?;
    if !a.dtype().num().is_complex() {
        return Ok(a);
    }
    let mut tol = opts.tol.clone();
    let is_factor = match &tol {
        Operand::Weak(WeakScalar::Int(v)) => v.to_f64()? > 1.0,
        Operand::Weak(WeakScalar::Float(v)) => *v > 1.0,
        Operand::Weak(WeakScalar::Complex(_)) => {
            bail!(Type, "'>' not supported between instances of 'complex' and 'int'")
        }
        Operand::Array(tol) => truth(&umath::greater(tol, 1)?.into())?,
    };
    if is_factor {
        let real = DType::builtin(a.dtype().num().real_part());
        let eps = NdArray::from_elem(finfo(&real)?.eps).astype(&real)?;
        tol = mul(eps, tol)?;
    }
    let close = umath::absolute(a.imag()?)?.lt(tol)?;
    if truth_value(&close.all(None)?)? { a.real() } else { Ok(a) }
}

/// Options of [`asarray_chkfinite_with`].
#[derive(Clone, Debug)]
pub struct AsarrayChkfiniteOpts {
    pub dtype: Option<DType>,
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AsarrayChkfiniteOpts {
    fn default() -> Self {
        AsarrayChkfiniteOpts { dtype: None, order: Order::K, __more: () }
    }
}

/// `np.asarray(a)`, or a `ValueError` if there is an infinity or NaN:
/// `np.asarray_chkfinite(a)`.
///
/// ```
/// use rustynumpy_lib::type_check::asarray_chkfinite;
/// assert!(asarray_chkfinite([1.0, 2.0]).is_ok());
/// assert!(asarray_chkfinite([1.0, f64::NAN]).unwrap_err().to_string().contains("infs or NaNs"));
/// ```
pub fn asarray_chkfinite(a: impl IntoArray) -> Result<NdArray> {
    asarray_chkfinite_with(a, &AsarrayChkfiniteOpts::default())
}

/// `np.asarray_chkfinite(a, dtype, order)`
pub fn asarray_chkfinite_with(a: impl IntoArray, opts: &AsarrayChkfiniteOpts) -> Result<NdArray> {
    let opts = AsarrayOpts { dtype: opts.dtype.clone(), order: opts.order, ..Default::default() };
    let a = asarray_with(a, &opts)?;
    let num = a.dtype().num();
    if (num.is_float() || num.is_complex()) && !truth_value(&umath::isfinite(&a)?.all(None)?)? {
        bail!(Value, "array must not contain infs or NaNs");
    }
    Ok(a)
}
