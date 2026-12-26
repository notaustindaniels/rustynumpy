//! Checks in units in the last place.

use rustynumpy_core::args::fmt_tuple;
use rustynumpy_core::create::{
    ArrayOpts, AsarrayOpts, IntoArray, array_with, asarray, asarray_with,
};
use rustynumpy_core::dtype::info::common_type;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::index::funcs::where_;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::printing::array_format;
use rustynumpy_core::{DType, Index, NdArray, Operand, Result, bail, umath};

use super::arrays::general;
use super::{AssertionError, failure, pass};
use crate::statistics::scalars::multiply;

/// Do two arrays agree up to `nulp` units in the last place? The unit is the distance from the
/// larger of the two numbers to the next one.
///
/// ```
/// use rustynumpy_lib::testing::check_array_almost_equal_nulp;
///
/// let error = check_array_almost_equal_nulp([1.0], [1.0 + 4.0 * f64::EPSILON], 1).unwrap_err();
/// assert_eq!(error.to_string(), "Arrays are not equal to 1 ULP (max is 4)");
/// ```
pub fn check_array_almost_equal_nulp(
    x: impl IntoArray,
    y: impl IntoArray,
    nulp: impl Into<Operand>,
) -> Result<(), AssertionError> {
    let (x, y, nulp) = (asarray(x)?, asarray(y)?, nulp.into());
    let (ax, ay) = (umath::absolute(&x)?, umath::absolute(&y)?);
    let larger = where_(umath::greater(&ax, &ay)?, &ax, &ay)?;
    let limit = multiply(nulp.clone(), umath::spacing(larger)?)?;
    let difference = umath::absolute(umath::subtract(&x, &y)?)?;
    if truth_value(&difference.rich_compare(&limit, CmpOp::Le)?.all(None)?)? {
        return Ok(());
    }
    let nulp = match &nulp {
        Operand::Array(a) => array_format(a, "")?,
        Operand::Weak(v) => super::Item::from(v.clone()).repr()?,
    };
    if x.dtype().num().is_complex() || y.dtype().num().is_complex() {
        return Err(failure(format!("Arrays are not equal to {nulp} ULP")));
    }
    let largest = nulp_diff(&x, &y)?.max(None)?;
    let largest = array_format(&largest, "g")?;
    Err(failure(format!("Arrays are not equal to {nulp} ULP (max is {largest})")))
}

/// Keyword arguments of [`check_array_max_ulp_with`].
#[derive(Clone, Debug)]
pub struct ArrayMaxUlpOpts {
    /// How many units in the last place the elements may differ.
    pub maxulp: Operand,
    /// Convert the arrays to this dtype first.
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ArrayMaxUlpOpts {
    fn default() -> Self {
        ArrayMaxUlpOpts { maxulp: 1.into(), dtype: None, __more: () }
    }
}

/// Do all elements of two arrays differ by at most one unit in the last place? Gives the
/// differences, see [`nulp_diff`].
pub fn check_array_max_ulp(
    a: impl IntoArray,
    b: impl IntoArray,
) -> Result<NdArray, AssertionError> {
    check_array_max_ulp_with(a, b, &ArrayMaxUlpOpts::default())
}

/// [`check_array_max_ulp`] with keyword arguments.
pub fn check_array_max_ulp_with(
    a: impl IntoArray,
    b: impl IntoArray,
    opts: &ArrayMaxUlpOpts,
) -> Result<NdArray, AssertionError> {
    let ArrayMaxUlpOpts { maxulp, dtype, __more: () } = opts;
    let differences = nulp_diff_dtype(a, b, dtype.clone())?;
    if !truth_value(&differences.rich_compare(maxulp, CmpOp::Le)?.all(None)?)? {
        return Err(failure(format!(
            "Arrays are not almost equal up to {} ULP (max difference is {} ULP)",
            general(maxulp)?,
            array_format(&differences.max(None)?, "g")?
        )));
    }
    Ok(differences)
}

/// How many floating point numbers lie between each element of `x` and that of `y`, as numbers
/// of their common type. The result has an additional first dimension of length 1. All NaNs are
/// the same number.
///
/// ```
/// use rustynumpy_lib::testing::nulp_diff;
/// assert_eq!(nulp_diff(1.0, 1.0 + f64::EPSILON)?.to_vec::<f64>()?, [1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nulp_diff(x: impl IntoArray, y: impl IntoArray) -> Result<NdArray> {
    nulp_diff_dtype(x, y, None)
}

/// [`nulp_diff`] of arrays that are converted to a dtype first.
pub fn nulp_diff_dtype(
    x: impl IntoArray,
    y: impl IntoArray,
    dtype: Option<DType>,
) -> Result<NdArray> {
    let opts = AsarrayOpts { dtype, ..Default::default() };
    let (x, y) = (asarray_with(x, &opts)?, asarray_with(y, &opts)?);
    let common = common_type([&x, &y])?;
    if x.dtype().num().is_complex() || y.dtype().num().is_complex() {
        bail!(NotImplemented, "_nulp not implemented for complex array");
    }
    let prepare = |a: NdArray| -> Result<NdArray> {
        let opts = ArrayOpts { dtype: Some(common.clone()), ..Default::default() };
        let a = array_with([a], &opts)?;
        a.set_index(&[Index::from(umath::isnan(&a)?)], f64::NAN)?;
        Ok(a)
    };
    let (x, y) = (prepare(x)?, prepare(y)?);
    if x.shape() != y.shape() {
        bail!(
            Value,
            "Arrays do not have the same shape: {} - {}",
            fmt_tuple(x.shape()),
            fmt_tuple(y.shape())
        );
    }
    let difference = umath::subtract(ordinals(&x)?, ordinals(&y)?)?;
    umath::absolute(difference.astype(common)?)
}

/// Numbers as integers in the same order, so that neighbours differ by one.
fn ordinals(a: &NdArray) -> Result<NdArray> {
    let (dtype, smallest) = match a.dtype() {
        d if *d == DType::F16 => (DType::I16, i64::from(i16::MIN)),
        d if *d == DType::F32 => (DType::I32, i64::from(i32::MIN)),
        d if *d == DType::F64 => (DType::I64, i64::MIN),
        d => bail!(Value, "Unsupported dtype {d}"),
    };
    // Floating point numbers have a sign and a magnitude.
    let bits = a.view_dtype(dtype)?;
    let negative = [Index::from(umath::less(&bits, 0)?)];
    let smallest = Operand::Weak(WeakScalar::Int(smallest.into()));
    bits.set_index(&negative, umath::subtract(smallest, bits.index(&negative)?)?)?;
    Ok(bits)
}

/// [`check_array_almost_equal_nulp`] that panics.
#[track_caller]
pub fn assert_array_almost_equal_nulp(
    x: impl IntoArray,
    y: impl IntoArray,
    nulp: impl Into<Operand>,
) {
    pass(check_array_almost_equal_nulp(x, y, nulp))
}

/// [`check_array_max_ulp`] that panics.
#[track_caller]
pub fn assert_array_max_ulp(a: impl IntoArray, b: impl IntoArray) -> NdArray {
    pass(check_array_max_ulp(a, b))
}

/// [`check_array_max_ulp_with`] that panics.
#[track_caller]
pub fn assert_array_max_ulp_with(
    a: impl IntoArray,
    b: impl IntoArray,
    opts: &ArrayMaxUlpOpts,
) -> NdArray {
    pass(check_array_max_ulp_with(a, b, opts))
}
