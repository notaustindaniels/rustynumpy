//! `fix`, `isposinf` and `isneginf` (`lib/_ufunclike_impl.py`).

use rustynumpy_core::create::{IntoArray, asanyarray};
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{NdArray, Operand, Result, err, ufuncs, umath};

/// Options of [`fix_with`], [`isposinf_with`] and [`isneginf_with`].
#[derive(Clone, Debug, Default)]
pub struct OutOpts {
    /// Array to write the result to.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

fn call(ufunc: &UFunc, inputs: &[Operand], opts: &OutOpts) -> Result<NdArray> {
    let out = opts.out.iter().cloned().map(Some).collect();
    Ok(ufunc.call_with(inputs, &UFuncOpts { out, ..Default::default() })?.remove(0))
}

/// Round to the nearest integer towards zero: `np.fix(x)`. NumPy recommends `trunc` instead and
/// issues a `DeprecationWarning`.
pub fn fix(x: impl IntoArray) -> Result<NdArray> {
    fix_with(x, &OutOpts::default())
}

/// `np.fix(x, out)`
pub fn fix_with(x: impl IntoArray, opts: &OutOpts) -> Result<NdArray> {
    warn(
        Category::Deprecation,
        "numpy.fix is deprecated. Use numpy.trunc instead, which is faster and follows the Array \
         API standard.",
    )?;
    call(&ufuncs::TRUNC, &[asanyarray(x)?.into()], opts)
}

/// Which elements are positive infinity: `np.isposinf(x)`. A `TypeError` for complex numbers.
///
/// ```
/// use rustynumpy_lib::functions::isposinf;
/// let x = [f64::NEG_INFINITY, 0.0, f64::INFINITY];
/// assert_eq!(isposinf(x)?.to_vec::<bool>()?, [false, false, true]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn isposinf(x: impl IntoArray) -> Result<NdArray> {
    isposinf_with(x, &OutOpts::default())
}

/// `np.isposinf(x, out)`
pub fn isposinf_with(x: impl IntoArray, opts: &OutOpts) -> Result<NdArray> {
    is_infinite(&asanyarray(x)?, false, opts)
}

/// Which elements are negative infinity: `np.isneginf(x)`. A `TypeError` for complex numbers.
pub fn isneginf(x: impl IntoArray) -> Result<NdArray> {
    isneginf_with(x, &OutOpts::default())
}

/// `np.isneginf(x, out)`
pub fn isneginf_with(x: impl IntoArray, opts: &OutOpts) -> Result<NdArray> {
    is_infinite(&asanyarray(x)?, true, opts)
}

fn is_infinite(x: &NdArray, negative: bool, opts: &OutOpts) -> Result<NdArray> {
    let is_inf = umath::isinf(x)?;
    let signbit = umath::signbit(x).and_then(|s| if negative { Ok(s) } else { umath::invert(s) });
    let signbit = signbit.map_err(|e| {
        if !e.is_type_error() {
            return e;
        }
        err!(
            Type,
            "This operation is not supported for {} values because it would be ambiguous.",
            x.dtype()
        )
        .with_cause(e)
    })?;
    call(&ufuncs::LOGICAL_AND, &[is_inf.into(), signbit.into()], opts)
}
