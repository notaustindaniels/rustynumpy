//! Tools for series of any basis (`numpy/polynomial/polyutils.py`): checks and conversions of
//! coefficients, the linear maps between domain and window, and the text of numbers.
//!
//! The algorithms that all bases share, private in NumPy, are in [`generic`](crate::generic).

use rustynumpy_core::create::{ArrayOpts, IntoArray, array, array_with};
use rustynumpy_core::dtype::info::common_type;
use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::printing::{
    FloatMode, FormatFloatPositionalOpts, FormatFloatScientificOpts, Sign, Trim,
    format_float_positional_with, format_float_scientific_with, get_printoptions,
};
use rustynumpy_core::{DType, NdArray, Operand, Result, TypeNum, bail, c128, err, umath};
use rustynumpy_math::fpe;

use crate::number::{self, settle};

/// Options of [`as_series_with`].
#[derive(Clone, Debug)]
pub struct AsSeriesOpts {
    /// Remove trailing zeros.
    pub trim: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AsSeriesOpts {
    fn default() -> Self {
        AsSeriesOpts { trim: true, __more: () }
    }
}

/// Copies of the coefficients as vectors of their common dtype, without trailing zeros:
/// `polyutils.as_series(alist)`.
///
/// Integers become `float64`. If any vector holds objects, all results do.
///
/// ```
/// use rustynumpy_polynomial::polyutils::as_series;
/// let series = as_series([vec![1, 2, 0], vec![0]])?;
/// assert_eq!(series[0].to_vec::<f64>()?, [1.0, 2.0]);
/// assert_eq!(series[1].to_vec::<f64>()?, [0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn as_series(alist: impl IntoIterator<Item = impl IntoArray>) -> Result<Vec<NdArray>> {
    as_series_with(alist, &AsSeriesOpts::default())
}

/// `polyutils.as_series(alist, trim)`
pub fn as_series_with(
    alist: impl IntoIterator<Item = impl IntoArray>,
    opts: &AsSeriesOpts,
) -> Result<Vec<NdArray>> {
    let vector = |a| array_with(a, &ArrayOpts { copy: None, ndmin: 1, ..Default::default() });
    let mut arrays = alist.into_iter().map(vector).collect::<Result<Vec<_>>>()?;
    for a in &arrays {
        if a.size() == 0 {
            bail!(Value, "Coefficient array is empty");
        }
        if a.ndim() != 1 {
            bail!(Value, "Coefficient array is not 1-d");
        }
    }
    if opts.trim {
        for a in &mut arrays {
            *a = trimseq(&*a)?;
        }
    }
    let cause = match common_type(arrays.iter()) {
        Ok(dtype) => {
            let copy = |a| {
                let dtype = Some(dtype.clone());
                array_with(a, &ArrayOpts { dtype, copy: Some(true), ..Default::default() })
            };
            return arrays.iter().map(copy).collect();
        }
        Err(e) => e,
    };
    let is_object = |a: &NdArray| a.dtype().num() == TypeNum::Object;
    if !arrays.iter().any(is_object) {
        return Err(err!(Value, "Coefficient arrays have no common type").with_cause(cause));
    }
    let object = |a: &NdArray| if is_object(a) { a.copy() } else { a.astype(DType::OBJECT) };
    arrays.iter().map(object).collect()
}

/// `[c] = as_series([c])`
pub(crate) fn one_series(c: impl IntoArray) -> Result<NdArray> {
    Ok(as_series([c])?.remove(0))
}

/// `[c] = as_series([c], trim=False)`
pub(crate) fn untrimmed(c: impl IntoArray) -> Result<NdArray> {
    Ok(as_series_with([c], &AsSeriesOpts { trim: false, ..Default::default() })?.remove(0))
}

/// `[c1, c2] = as_series([c1, c2])`
pub(crate) fn two_series(c1: impl IntoArray, c2: impl IntoArray) -> Result<(NdArray, NdArray)> {
    let mut both = as_series([c1.into_nested(), c2.into_nested()])?;
    let c2 = both.remove(1);
    Ok((both.remove(0), c2))
}

/// What [`trimseq`] can shorten: arrays, and lists of numbers.
pub trait TrimSeq {
    /// The shortened sequence: a view of an array, and a new list otherwise.
    type Output;
    #[doc(hidden)]
    fn trimmed(self) -> Result<Self::Output>;
}

impl TrimSeq for &NdArray {
    type Output = NdArray;
    fn trimmed(self) -> Result<NdArray> {
        if self.ndim() == 0 {
            bail!(Type, "len() of unsized object");
        }
        // Comparisons by ufuncs forget the floating point errors of the product that is trimmed
        // here. Python's, one by one, do not, and `Series::compose` wants to know them.
        let errors = fpe::get();
        let trimmed = trimmed_view(self);
        fpe::raise(errors);
        trimmed
    }
}

fn trimmed_view(a: &NdArray) -> Result<NdArray> {
    let len = a.shape()[0];
    let is_zero = |i: usize| -> Result<bool> { Ok(!number::is_true(&a.i(i)?.ne(0)?.into())?) };
    if len == 0 || !is_zero(len - 1)? {
        return Ok(a.clone());
    }
    let is_plain = a.ndim() == 1 && a.dtype().num().is_number();
    let kept = if is_plain {
        let nonzero = a.ne(0)?.to_vec::<bool>()?;
        nonzero.iter().rposition(|&v| v).map_or(1, |last| last + 1)
    } else {
        let mut kept = len;
        while kept > 1 && is_zero(kept - 1)? {
            kept -= 1;
        }
        kept
    };
    a.i(..kept)
}

impl TrimSeq for NdArray {
    type Output = NdArray;
    fn trimmed(self) -> Result<NdArray> {
        (&self).trimmed()
    }
}

impl<T: Clone + Into<Operand>> TrimSeq for Vec<T> {
    type Output = Vec<T>;
    fn trimmed(mut self) -> Result<Vec<T>> {
        while let Some(last) = self.last() {
            if self.len() == 1 || !number::equals(&last.clone().into(), 0)? {
                break;
            }
            self.pop();
        }
        Ok(self)
    }
}

/// The sequence without the zeros at its end. If all elements are zero, the first one stays:
/// `polyutils.trimseq(seq)`.
///
/// Unlike [`trimcoef`] this accepts empty sequences, and returns a view of an array.
///
/// ```
/// use rustynumpy_polynomial::polyutils::trimseq;
/// assert_eq!(trimseq(vec![0, 1, 0, 0])?, [0, 1]);
/// assert_eq!(trimseq(vec![0.0, 0.0])?, [0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn trimseq<S: TrimSeq>(seq: S) -> Result<S::Output> {
    seq.trimmed()
}

/// Options of [`trimcoef_with`].
#[derive(Clone, Debug)]
pub struct TrimcoefOpts {
    /// Coefficients count as zero if their absolute value is at most this.
    pub tol: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for TrimcoefOpts {
    fn default() -> Self {
        TrimcoefOpts { tol: 0.into(), __more: () }
    }
}

/// The coefficients without the zeros at the end: `polyutils.trimcoef(c)`. If all are zero, the
/// result is a single zero.
///
/// ```
/// use rustynumpy_polynomial::polyutils::{TrimcoefOpts, trimcoef, trimcoef_with};
/// assert_eq!(trimcoef([1, 2, 0])?.to_vec::<f64>()?, [1.0, 2.0]);
/// let small = TrimcoefOpts { tol: 1e-3.into(), ..Default::default() };
/// assert_eq!(trimcoef_with([0.0, 1.0, 1e-4], &small)?.to_vec::<f64>()?, [0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn trimcoef(c: impl IntoArray) -> Result<NdArray> {
    trimcoef_with(c, &TrimcoefOpts::default())
}

/// `polyutils.trimcoef(c, tol)`
pub fn trimcoef_with(c: impl IntoArray, opts: &TrimcoefOpts) -> Result<NdArray> {
    if number::is_negative(&opts.tol)? {
        bail!(Value, "tol must be non-negative");
    }
    let c = one_series(c)?;
    let large = umath::absolute(&c)?.gt(&opts.tol)?.nonzero()?;
    let [large] = large.as_slice() else {
        bail!(Value, "too many values to unpack (expected 1)");
    };
    if large.size() == 0 {
        return umath::multiply(c.i(..1)?, 0);
    }
    let last = large.i(-1)?.item::<i64>()?;
    c.i(..last + 1)?.copy()
}

/// The smallest interval that contains all points, as an array of its ends:
/// `polyutils.getdomain(x)`. For complex points it is the smallest rectangle, as an array of its
/// lower left and upper right corners.
///
/// ```
/// use rustynumpy_polynomial::polyutils::getdomain;
/// assert_eq!(getdomain([3, -1, 2])?.to_vec::<f64>()?, [-1.0, 3.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn getdomain(x: impl IntoArray) -> Result<NdArray> {
    let x = untrimmed(x)?;
    if x.dtype().num().is_complex() {
        let (re, im) = (x.real()?, x.imag()?);
        let ends = |a: &NdArray| -> Result<[f64; 2]> {
            Ok([a.min(None)?.astype(DType::F64)?.item()?, a.max(None)?.astype(DType::F64)?.item()?])
        };
        let ([left, right], [bottom, top]) = (ends(&re)?, ends(&im)?);
        return array([c128::new(left, bottom), c128::new(right, top)]);
    }
    array([settle(x.min(None)?)?, settle(x.max(None)?)?])
}

/// The first two items of a domain or window. `last_first`: look at the second one first.
pub(crate) fn ends(interval: Sequence, last_first: bool) -> Result<(Operand, Operand)> {
    let is_list = matches!(interval, Sequence::List(_));
    let Some(items) = interval.items() else {
        bail!(Index, "too many indices for array: array is 0-dimensional, but 1 were indexed");
    };
    let item = |i: usize| match items.get(i) {
        Some(Operand::Array(a)) if a.ndim() == 0 => settle(a.copy()?),
        Some(v) => Ok(v.clone()),
        None if is_list => bail!(Index, "list index out of range"),
        None => {
            bail!(Index, "index {i} is out of bounds for axis 0 with size {}", items.len())
        }
    };
    if last_first {
        let last = item(1)?;
        return Ok((item(0)?, last));
    }
    Ok((item(0)?, item(1)?))
}

/// `off` and `scl` such that `off + scl * x` maps the interval `old` to `new`:
/// `polyutils.mapparms(old, new)`.
///
/// Intervals are arrays or lists of two numbers. If both are lists of numbers without dtype, the
/// results have none as well, and do not change the dtype of what they calculate with.
///
/// ```
/// use rustynumpy_polynomial::polyutils::mapparms;
/// let (off, scl) = mapparms([-1, 1], [0, 1])?;
/// assert_eq!(off.to_array()?.item::<f64>()?, 0.5);
/// assert_eq!(scl.to_array()?.item::<f64>()?, 0.5);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mapparms(old: impl Into<Sequence>, new: impl Into<Sequence>) -> Result<(Operand, Operand)> {
    use number::{divide, multiply, subtract};
    let (old0, old1) = ends(old.into(), true)?;
    let oldlen = subtract(&old1, &old0)?;
    let (new0, new1) = ends(new.into(), true)?;
    let newlen = subtract(&new1, &new0)?;
    let off = subtract(&multiply(&old1, &new0)?, &multiply(&old0, &new1)?)?;
    Ok((divide(&off, &oldlen)?, divide(&newlen, &oldlen)?))
}

/// The points after the linear map of the interval `old` to `new`:
/// `polyutils.mapdomain(x, old, new)`.
///
/// The result is a number without dtype if `x` and all ends of the intervals are.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_polynomial::polyutils::mapdomain;
/// let x = array([0.0, 0.5, 1.0])?;
/// let y = mapdomain(&x, [0, 1], [-1, 1])?.to_array()?;
/// assert_eq!(y.to_vec::<f64>()?, [-1.0, 0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mapdomain(
    x: impl Into<Operand>,
    old: impl Into<Sequence>,
    new: impl Into<Sequence>,
) -> Result<Operand> {
    let (off, scl) = mapparms(old, new)?;
    number::add(&off, &number::multiply(&scl, &x.into())?)
}

/// Options of [`format_float_with`].
#[derive(Clone, Debug, Default)]
pub struct FormatFloatOpts {
    /// Put numbers with an exponent in parentheses.
    pub parens: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// The number as it appears in the text of a series: `polyutils.format_float(x)`. What is no
/// float is just converted to text.
///
/// The digits follow the print options `precision`, `floatmode`, `sign`, `nanstr` and `infstr`.
///
/// ```
/// use rustynumpy_polynomial::polyutils::format_float;
/// assert_eq!(format_float(0.5)?, "0.5");
/// assert_eq!(format_float(1e10)?, "1.0e+10");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn format_float(x: impl Into<Operand>) -> Result<String> {
    format_float_with(x, &FormatFloatOpts::default())
}

/// `polyutils.format_float(x, parens)`
pub fn format_float_with(x: impl Into<Operand>, opts: &FormatFloatOpts) -> Result<String> {
    let x = x.into();
    let value = match &x {
        Operand::Weak(v @ WeakScalar::Float(_)) => number::to_float(v)?,
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_float() => {
            a.astype(DType::F64)?.item()?
        }
        _ => return number::text(&x),
    };
    let print = get_printoptions()?;
    if value.is_nan() {
        return Ok(print.nanstr);
    }
    if value.is_infinite() {
        return Ok(print.infstr);
    }
    let precision = Some(print.precision);
    let fixed = print.floatmode == FloatMode::Fixed;
    let (trim, unique) = if fixed { (Trim::Keep, false) } else { (Trim::KeepOneZero, true) };
    let sign = print.sign == Sign::Plus;
    // `min(0, -(precision - 1) // 2)`, rounded down
    let exponent = (1 - print.precision).div_euclid(2).min(0);
    let smallest = 10f64.powi(exponent as i32);
    if value != 0.0 && (at_least(&x, 1e8)? || !at_least(&x, smallest)?) {
        let how = FormatFloatScientificOpts { precision, unique, trim, sign, ..Default::default() };
        let text = format_float_scientific_with(x, &how)?;
        return Ok(if opts.parens { format!("({text})") } else { text });
    }
    let how = FormatFloatPositionalOpts {
        precision,
        unique,
        trim,
        sign,
        fractional: true,
        ..Default::default()
    };
    format_float_positional_with(x, &how)
}

/// `np.abs(x) >= limit`, where the limit is rounded to the dtype of `x`.
fn at_least(x: &Operand, limit: f64) -> Result<bool> {
    number::is_true(&umath::absolute(x)?.ge(limit)?.into())
}
