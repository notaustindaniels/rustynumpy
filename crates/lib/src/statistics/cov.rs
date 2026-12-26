//! `cov` and `corrcoef` (`lib/_function_base_impl.py`).

use rustynumpy_core::create::{
    ArrayOpts, AsarrayOpts, array_with, asarray_with, concatenate, zeros,
};
use rustynumpy_core::dtype::{ResultArg, result_type};
use rustynumpy_core::linear::products::dot;
use rustynumpy_core::manip::diag;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::ufuncs;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{DType, NdArray, NewAxis, Operand, Result, bail, s, umath};

use super::average::{AverageOpts, average_with};
use super::scalars::{self, is_less};

/// Options of [`cov_with`].
#[derive(Clone, Debug)]
pub struct CovOpts {
    /// More variables and observations, in the same form as the first ones.
    pub y: Option<NdArray>,
    /// Is each row a variable and each column an observation? Otherwise it is the other way
    /// round.
    pub rowvar: bool,
    /// Divide by the number of observations, not by one less.
    pub bias: bool,
    /// Divide by the number of observations minus this number, whatever `bias` says. It has to
    /// be an integer.
    pub ddof: Option<f64>,
    /// How often each observation is repeated.
    pub fweights: Option<NdArray>,
    /// How much each observation counts.
    pub aweights: Option<NdArray>,
    /// Dtype of the result: at least `float64` by default.
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CovOpts {
    fn default() -> Self {
        CovOpts {
            y: None,
            rowvar: true,
            bias: false,
            ddof: None,
            fweights: None,
            aweights: None,
            dtype: None,
            __more: (),
        }
    }
}

/// Options of [`corrcoef_with`].
#[derive(Clone, Debug)]
pub struct CorrcoefOpts {
    /// See [`CovOpts::y`].
    pub y: Option<NdArray>,
    /// See [`CovOpts::rowvar`].
    pub rowvar: bool,
    /// Dtype of the result: at least `float64` by default.
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CorrcoefOpts {
    fn default() -> Self {
        CorrcoefOpts { y: None, rowvar: true, dtype: None, __more: () }
    }
}

/// Covariances of the variables in the rows of `m`, whose columns are observations.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::statistics::cov;
///
/// let m = NdArray::from_shape_vec([2, 3], vec![0.0, 1.0, 2.0, 2.0, 1.0, 0.0])?;
/// assert_eq!(cov(&m)?.to_vec::<f64>()?, [1.0, -1.0, -1.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn cov(m: &NdArray) -> Result<NdArray> {
    cov_with(m, &CovOpts::default())
}

/// `np.cov(m, y, rowvar, bias, ddof, fweights, aweights, dtype=dtype)`
///
/// If both kinds of weights are given and `fweights` is a `float64` array, its elements are
/// multiplied by the `aweights`: NumPy uses the memory of the argument, too.
pub fn cov_with(m: &NdArray, opts: &CovOpts) -> Result<NdArray> {
    let CovOpts { y, rowvar, bias, ddof, fweights, aweights, dtype, __more: () } = opts;
    if let Some(ddof) = ddof {
        if ddof.is_nan() {
            bail!(Value, "cannot convert float NaN to integer");
        } else if ddof.is_infinite() {
            bail!(Overflow, "cannot convert float infinity to integer");
        } else if ddof.trunc() != *ddof {
            bail!(Value, "ddof must be integer");
        }
    }
    if m.ndim() > 2 {
        bail!(Value, "m has more than 2 dimensions");
    }
    if y.as_ref().is_some_and(|y| y.ndim() > 2) {
        bail!(Value, "y has more than 2 dimensions");
    }
    let dtype = match dtype {
        Some(dtype) => dtype.clone(),
        None => {
            let args = [Some(m), y.as_ref()].into_iter().flatten().map(ResultArg::from);
            result_type(args.chain([DType::F64.into()]))?
        }
    };
    let matrix = |a: &NdArray, copy| {
        let dtype = Some(dtype.clone());
        array_with(a, &ArrayOpts { dtype, copy, ndmin: 2, ..Default::default() })
    };
    let mut x = matrix(m, Some(true))?;
    if !rowvar && m.ndim() != 1 {
        x = x.t();
    }
    if x.shape()[0] == 0 {
        return zeros(0, DType::F64)?.reshape([0, 0]);
    }
    if let Some(y) = y {
        let mut y = matrix(y, None)?;
        if !rowvar && y.shape()[0] != 1 {
            y = y.t();
        }
        x = concatenate(&[x, y], 0)?;
    }
    let ddof = ddof.unwrap_or(if *bias { 0.0 } else { 1.0 });
    let weights = Weights::new(fweights.as_ref(), aweights.as_ref(), x.shape()[1])?;

    let average =
        AverageOpts { weights: weights.product.clone(), returned: true, ..<_>::default() };
    let average = average_with(&x, 1, &average)?;
    let sum = average.sum_of_weights.expect("asked for").i(0)?;
    let mut fact: Operand = match (&weights.product, &weights.aweights) {
        (None, _) => (x.shape()[1] as f64 - ddof).into(),
        _ if ddof == 0.0 => sum.into(),
        (_, None) => scalars::subtract(&sum, ddof)?,
        (Some(w), Some(aweights)) => {
            // The builtin `sum` adds from left to right.
            let mut total = Operand::from(0);
            for v in umath::multiply(w, aweights)?.to_vec::<f64>()? {
                total = scalars::add(total, NdArray::from_elem(v))?;
            }
            scalars::subtract(&sum, scalars::divide(scalars::multiply(ddof, total)?, &sum)?)?
        }
    };
    if !is_less(&0.into(), &fact)? && !is_nan(&fact)? {
        warn(Category::Runtime, "Degrees of freedom <= 0 for slice")?;
        fact = 0.0.into();
    }
    ufuncs::SUBTRACT.call_into([(&x).into(), average.average.i(s![.., NewAxis])?.into()], &x)?;
    let transposed = match &weights.product {
        None => x.t(),
        Some(w) => umath::multiply(&x, w)?.t(),
    };
    let c = dot(&x, conjugate(transposed)?)?;
    ufuncs::MULTIPLY.call_into([(&c).into(), umath::divide(1, fact)?.into()], &c)?;
    c.squeeze(None)
}

fn is_nan(v: &Operand) -> Result<bool> {
    rustynumpy_core::dtype_ops::truth_value(&umath::not_equal(v, v)?)
}

/// `a.conj()`: only complex numbers and objects have another conjugate.
fn conjugate(a: NdArray) -> Result<NdArray> {
    let num = a.dtype().num();
    if num.is_complex() || !num.is_number() { umath::conjugate(a) } else { Ok(a) }
}

struct Weights {
    aweights: Option<NdArray>,
    /// The product of those that are given.
    product: Option<NdArray>,
}

impl Weights {
    fn new(fweights: Option<&NdArray>, aweights: Option<&NdArray>, n: usize) -> Result<Weights> {
        let floats = AsarrayOpts { dtype: Some(DType::F64), ..Default::default() };
        let check = |w: &NdArray, name: &str| -> Result<()> {
            if w.ndim() > 1 {
                bail!(Runtime, "cannot handle multidimensional {name}");
            }
            if w.ndim() == 0 {
                bail!(Index, "tuple index out of range");
            }
            if w.shape()[0] != n {
                bail!(Runtime, "incompatible numbers of samples and {name}");
            }
            if scalars::any(&w.lt(0)?)? {
                bail!(Value, "{name} cannot be negative");
            }
            Ok(())
        };
        let mut product = None;
        if let Some(fweights) = fweights {
            let fweights = asarray_with(fweights, &floats)?;
            let whole = fweights.eq(fweights.round(0)?)?.all(None)?;
            if !whole.item::<bool>()? {
                bail!(Type, "fweights must be integer");
            }
            check(&fweights, "fweights")?;
            product = Some(fweights);
        }
        let Some(aweights) = aweights else { return Ok(Weights { aweights: None, product }) };
        let aweights = asarray_with(aweights, &floats)?;
        check(&aweights, "aweights")?;
        match &product {
            None => product = Some(aweights.clone()),
            Some(w) => ufuncs::MULTIPLY.call_into([w.into(), (&aweights).into()], w)?,
        }
        Ok(Weights { aweights: Some(aweights), product })
    }
}

/// Correlation coefficients of the variables in the rows of `x`: their covariances divided by
/// their standard deviations.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::statistics::corrcoef;
///
/// let x = NdArray::from_shape_vec([2, 3], vec![0.0, 1.0, 2.0, 2.0, 1.0, 0.0])?;
/// assert_eq!(corrcoef(&x)?.to_vec::<f64>()?, [1.0, -1.0, -1.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn corrcoef(x: &NdArray) -> Result<NdArray> {
    corrcoef_with(x, &CorrcoefOpts::default())
}

/// `np.corrcoef(x, y, rowvar, dtype=dtype)`
pub fn corrcoef_with(x: &NdArray, opts: &CorrcoefOpts) -> Result<NdArray> {
    let CorrcoefOpts { y, rowvar, dtype, __more: () } = opts.clone();
    let c = cov_with(x, &CovOpts { y, rowvar, dtype, ..Default::default() })?;
    if c.ndim() == 0 {
        // Not a number, or one.
        return umath::divide(&c, &c);
    }
    let deviations = umath::sqrt(diag(&c, 0)?.real()?)?;
    let divide = |by: NdArray| ufuncs::DIVIDE.call_into([(&c).into(), by.into()], &c);
    divide(deviations.i(s![.., NewAxis])?)?;
    divide(deviations.i(s![NewAxis, ..])?)?;

    // The absolute value of complex coefficients can be larger than one nevertheless.
    let clip = |part: NdArray| -> Result<()> {
        let opts =
            UFuncOpts { out: [Some(part.clone())].into_iter().collect(), ..Default::default() };
        ufuncs::CLIP.call_with(&[part.into(), (-1).into(), 1.into()], &opts).map(drop)
    };
    clip(c.real()?)?;
    if c.dtype().num().is_complex() {
        clip(c.imag()?)?;
    }
    Ok(c)
}
