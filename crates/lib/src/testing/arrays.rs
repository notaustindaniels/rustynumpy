//! Checks of arrays: `assert_array_compare` and what is made of it.

use rustynumpy_core::args::fmt_tuple;
use rustynumpy_core::array::broadcast_to;
use rustynumpy_core::create::zeros_like;
use rustynumpy_core::create::{AsarrayOpts, IntoArray, asanyarray, asanyarray_with};
use rustynumpy_core::dtype::{DTypeClass, NaKind, ResultArg, result_type};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::index::funcs::argwhere;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::printing::{
    ArrayReprOpts, array_format, array_repr_with, array2string, get_printoptions, scalar_format,
    scalar_str,
};
use rustynumpy_core::pytext::{FormatArg, format_spec};
use rustynumpy_core::reductions::{IscloseOpts, SumOpts, isclose_with};
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::{
    DType, Error, ErrorKind, Index, NdArray, Operand, Result, Scalar, TypeNum, bail, errstate,
};

use super::item::{Item, object_type_name};
use super::message::{BuildErrMsgOpts, build_err_msg_with, compose};
use super::raises::{is_kind, python_path};
use super::text::len;
use super::{AssertionError, failure, pass};

/// Keyword arguments of [`check_array_compare_with`].
#[derive(Clone, Debug)]
pub struct ArrayCompareOpts {
    /// Printed if the check fails.
    pub err_msg: String,
    /// Show the arrays if the check fails?
    pub verbose: bool,
    pub header: String,
    /// Digits to show of the elements; `None` takes the print options.
    pub precision: Option<isize>,
    /// Is NaN (or NaT) equal to NaN? Then they are not passed to the comparison.
    pub equal_nan: bool,
    /// Are infinities with the same sign equal? Then they are not passed to the comparison.
    pub equal_inf: bool,
    /// Require the same shape and dtype, so that a number is not compared with all elements.
    pub strict: bool,
    /// What to call the arrays.
    pub names: [String; 2],
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ArrayCompareOpts {
    fn default() -> Self {
        ArrayCompareOpts {
            err_msg: String::new(),
            verbose: true,
            header: String::new(),
            precision: Some(6),
            equal_nan: true,
            equal_inf: true,
            strict: false,
            names: ["ACTUAL".to_owned(), "DESIRED".to_owned()],
            __more: (),
        }
    }
}

/// Does `comparison` give true for all elements of two arrays of the same shape? One of them
/// may be a number, which then belongs to all elements of the other. `comparison` gets the
/// elements that are neither NaN nor infinite.
pub fn check_array_compare(
    comparison: impl FnMut(&NdArray, &NdArray) -> Result<NdArray>,
    x: impl IntoArray,
    y: impl IntoArray,
) -> Result<(), AssertionError> {
    check_array_compare_with(comparison, x, y, &ArrayCompareOpts::default())
}

/// [`check_array_compare`] with keyword arguments.
pub fn check_array_compare_with(
    mut comparison: impl FnMut(&NdArray, &NdArray) -> Result<NdArray>,
    x: impl IntoArray,
    y: impl IntoArray,
    opts: &ArrayCompareOpts,
) -> Result<(), AssertionError> {
    let (x, y) = (asanyarray(x)?, asanyarray(y)?);
    compare_arrays(&mut comparison, x, y, opts)
}

type Comparison<'a> = &'a mut dyn FnMut(&NdArray, &NdArray) -> Result<NdArray>;

fn compare_arrays(
    comparison: Comparison,
    mut x: NdArray,
    mut y: NdArray,
    opts: &ArrayCompareOpts,
) -> Result<()> {
    compare_filtered(comparison, &mut x, &mut y, opts).map_err(|e| {
        if !is_kind(e.kind(), ErrorKind::Value) {
            return e;
        }
        // Python's traceback without the lines that name files.
        let (name, text) = (python_path(e.kind()), e.message());
        let text = if text.is_empty() { name } else { format!("{name}: {text}") };
        let header = format!(
            "error during assertion:\n\nTraceback (most recent call last):\n{text}\n\n\n{}",
            opts.header
        );
        let text = message(&[&x, &y], &opts.err_msg, header, opts);
        text.map_or_else(|e| e, |text| Error::value(text).with_cause(e))
    })
}

fn message(
    arrays: &[&NdArray; 2],
    err_msg: &str,
    header: String,
    opts: &ArrayCompareOpts,
) -> Result<String> {
    let opts = BuildErrMsgOpts {
        header,
        verbose: opts.verbose,
        names: opts.names.to_vec(),
        precision: opts.precision,
        __more: (),
    };
    build_err_msg_with(arrays.iter().copied(), err_msg, &opts)
}

/// `type(a.dtype)._is_numeric`
fn is_number(a: &NdArray) -> bool {
    match a.dtype().class() {
        DTypeClass::Concrete(num) => num.is_number(),
        DTypeClass::User(u) => u.get().is_numeric(),
        _ => false,
    }
}

/// The body of `assert_array_compare`. Leaves in `x` and `y` what remains to be compared.
fn compare_filtered(
    comparison: Comparison,
    x: &mut NdArray,
    y: &mut NdArray,
    opts: &ArrayCompareOpts,
) -> Result<()> {
    let (original_x, original_y) = (x.clone(), y.clone());
    let fail = |x: &NdArray, y: &NdArray, reason: &str| {
        let err_msg = format!("{}\n{reason}", opts.err_msg);
        message(&[x, y], &err_msg, opts.header.clone(), opts).map_or_else(|e| e, failure)
    };
    let same_shape = x.shape() == y.shape();
    let comparable = if opts.strict {
        same_shape && x.dtype() == y.dtype()
    } else {
        same_shape || x.ndim() == 0 || y.ndim() == 0
    };
    if !comparable {
        let reason = if same_shape {
            format!("(dtypes {}, {} mismatch)", x.dtype(), y.dtype())
        } else {
            format!("(shapes {}, {} mismatch)", fmt_tuple(x.shape()), fmt_tuple(y.shape()))
        };
        return Err(fail(x, y, &reason));
    }

    // Are these elements at the same places in both arrays? If one is a number, its answer
    // holds for all elements of the other.
    let same_places =
        |x: &NdArray, y: &NdArray, find: &dyn Fn(&NdArray) -> Result<NdArray>, what: &str| {
            let (in_x, in_y) = (find(x)?, find(y)?);
            if any_difference(&in_x, &in_y)? {
                return Err(fail(x, y, &format!("{what} location mismatch:")));
            }
            Ok(if in_x.ndim() == 0 { in_x } else { in_y })
        };
    let is_nan = |a: &NdArray| umath::isnan(a);

    let mut flagged = NdArray::from_elem(false);
    let (num_x, num_y) = (x.dtype().num(), y.dtype().num());
    if is_number(x) && is_number(y) {
        if opts.equal_nan {
            flagged = same_places(x, y, &is_nan, "nan")?;
        }
        if opts.equal_inf {
            // Numbers such as inf+nanj count as NaN.
            let is_inf =
                |a: &NdArray| umath::logical_and(umath::isinf(a)?, umath::invert(&flagged)?);
            let infinite = same_places(x, y, &is_inf, "inf")?;
            check_infinities(x, y, &infinite, &fail)?;
            flagged = umath::bitwise_or(&flagged, &infinite)?;
        }
    } else if num_x.is_datetime() && num_x == num_y {
        if opts.equal_nan {
            flagged = same_places(x, y, &|a| umath::isnat(a), "NaT")?;
        }
    } else if num_x == TypeNum::VString
        && num_y == TypeNum::VString
        && opts.equal_nan
        && x.dtype() == y.dtype()
        && let Some(na) = &x.dtype().vstring_params().na
        && na.kind == NaKind::Nan
    {
        let name = na.name.clone();
        flagged = same_places(x, y, &is_nan, &name)?;
    }

    if flagged.ndim() > 0 {
        let rest = Index::from(umath::invert(&flagged)?);
        (*x, *y) = (x.index(std::slice::from_ref(&rest))?, y.index(&[rest])?);
        if x.size() == 0 {
            return Ok(());
        }
    } else if truth_value(&flagged)? {
        return Ok(());
    }

    let result = comparison(x, y)?;
    let invalid = umath::logical_not(&result)?;
    let results = result.ravel()?;
    if truth_value(&results.all(None)?)? {
        return Ok(());
    }

    let sum = SumOpts { dtype: Some(DType::I64.into()), ..Default::default() };
    let correct = results.sum_with(None, &sum)?.item::<i64>()?;
    let mismatches = results.size() as i64 - correct;
    let elements = if flagged.ndim() > 0 { flagged.size() } else { results.size() };
    let mut remarks = mismatched_elements(mismatches, elements)?;
    if invalid.ndim() > 0 {
        let positions = if flagged.ndim() > 0 {
            argwhere(&umath::invert(&flagged)?)?.index(&[Index::from(&invalid)])?
        } else {
            argwhere(&invalid)?
        };
        let element =
            |at: &[isize]| Ok([element_text(&original_x, at)?, element_text(&original_y, at)?]);
        remarks.push_str(&first_mismatches(&positions, element, &opts.names)?);
    }
    let differences = errstate::ignoring(errstate::ALL, || {
        match describe_differences(x, y, &invalid, &mut remarks) {
            // The elements are no numbers.
            Err(e) if e.is_type_error() => Ok(()),
            result => result,
        }
    });
    differences?;
    Err(fail(&original_x, &original_y, &remarks))
}

fn mismatched_elements(count: i64, size: usize) -> Result<String> {
    let percent = 100.0 * count as f64 / size as f64;
    let percent = format_spec(&FormatArg::Float(percent), ".3g")?;
    Ok(format!("Mismatched elements: {count} / {size} ({percent}%)"))
}

/// `(x == y).all() != True`
fn any_difference(x: &NdArray, y: &NdArray) -> Result<bool> {
    let equal = x.rich_compare(&y.into(), CmpOp::Eq)?;
    Ok(!truth_value(&equal.all(None)?)?)
}

/// Infinities at the same places must have the same sign.
fn check_infinities(
    x: &NdArray,
    y: &NdArray,
    infinite: &NdArray,
    fail: &dyn Fn(&NdArray, &NdArray, &str) -> Error,
) -> Result<()> {
    if !truth_value(&infinite.any(None)?)? {
        return Ok(());
    }
    let (x, y) = if x.ndim() > 0 && y.ndim() > 0 {
        let mask = [Index::from(infinite)];
        (x.index(&mask)?, y.index(&mask)?)
    } else {
        (x.clone(), y.clone())
    };
    if any_difference(&x, &y)? { Err(fail(&x, &y, "inf values mismatch:")) } else { Ok(()) }
}

/// `format(a[at])`; the only element of an array without dimensions belongs to all positions.
fn element_text(a: &NdArray, at: &[isize]) -> Result<String> {
    if a.ndim() == 0 {
        return array_format(a, "");
    }
    if a.dtype().num() == TypeNum::VString {
        // A single element does not know what stands for a missing value.
        let index: Vec<Index> = at.iter().map(|&p| p.into()).collect();
        return array_format(&a.basic_view(&index)?, "");
    }
    match a.item_at(at)? {
        Scalar::Object(o) => scalar_str(&Scalar::Object(o)),
        element => scalar_format(&element, ""),
    }
}

/// Where the first mismatches are, and the elements there.
fn first_mismatches(
    positions: &NdArray,
    elements: impl Fn(&[isize]) -> Result<[String; 2]>,
    names: &[String; 2],
) -> Result<String> {
    let count = positions.shape()[0];
    let mut text = match count {
        1 => "\nMismatch at index:",
        2..=5 => "\nMismatch at indices:",
        _ => "\nFirst 5 mismatches are at indices:",
    }
    .to_owned();
    for i in 0..count.min(5) {
        let position = positions.i(i)?.to_vec::<i64>()?;
        let at: Vec<isize> = position.iter().map(|&p| p as isize).collect();
        let [x, y] = elements(&at)?;
        text.push_str(&format!("\n {position:?}: {x} ({}), {y} ({})", names[0], names[1]));
    }
    Ok(text)
}

/// The largest absolute and relative difference of the elements that are `invalid`. Fails with a
/// `TypeError` as soon as the elements do not support an operation.
fn describe_differences(
    x: &NdArray,
    y: &NdArray,
    invalid: &NdArray,
    remarks: &mut String,
) -> Result<()> {
    let error = umath::absolute(umath::subtract(x, y)?)?;
    let is_object = error.dtype().num() == TypeNum::Object;
    if x.dtype().num().is_unsigned() {
        // One of both has wrapped around.
        let reverse = umath::absolute(umath::subtract(y, x)?)?;
        if error.ndim() == 0 {
            bail!(Type, "return arrays must be of ArrayType");
        }
        ufuncs::MINIMUM.call_into([(&error).into(), reverse.into()], &error)?;
    }
    if is_object && error.ndim() == 0 {
        bail!(Type, "'{}' object is not subscriptable", object_type_name(&error)?);
    }
    let text = |v: &NdArray| if is_object { scalar_str(&v.to_scalar()?) } else { array2string(v) };

    let largest = error.index(&[Index::from(invalid)])?.max(None)?;
    remarks.push_str("\nMax absolute difference among violations: ");
    remarks.push_str(&text(&largest)?);

    // Relative to `y`, like `isclose`
    let nonzero = y.rich_compare(&zeros_like(y)?.into(), CmpOp::Ne)?;
    let relevant = umath::logical_and(invalid, nonzero)?;
    let largest = if truth_value(&relevant.any(None)?)? {
        let mask = [Index::from(&relevant)];
        let y = broadcast_to(y, error.shape())?.index(&mask)?;
        umath::divide(error.index(&mask)?, umath::absolute(y)?)?.max(None)?
    } else {
        NdArray::from_elem(f64::INFINITY)
    };
    let largest = match largest.dtype().num() {
        TypeNum::Object => scalar_str(&largest.to_scalar()?)?,
        _ if is_object => "inf".to_owned(),
        _ => array2string(&largest)?,
    };
    remarks.push_str("\nMax relative difference among violations: ");
    remarks.push_str(&largest);
    Ok(())
}

/// Keyword arguments of [`check_equal_with`](super::check_equal_with),
/// [`check_array_equal_with`] and [`check_array_less_with`].
#[derive(Clone, Debug)]
pub struct EqualOpts {
    /// Printed if the check fails.
    pub err_msg: String,
    /// Show the operands if the check fails?
    pub verbose: bool,
    /// Require arrays of the same shape and dtype, so that a number is not compared with all
    /// elements of an array.
    pub strict: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for EqualOpts {
    fn default() -> Self {
        EqualOpts { err_msg: String::new(), verbose: true, strict: false, __more: () }
    }
}

/// Are two arrays equal? A number is compared with all elements of the other array. NaNs are
/// equal.
pub fn check_array_equal(
    actual: impl IntoArray,
    desired: impl IntoArray,
) -> Result<(), AssertionError> {
    check_array_equal_with(actual, desired, &EqualOpts::default())
}

/// [`check_array_equal`] with keyword arguments.
pub fn check_array_equal_with(
    actual: impl IntoArray,
    desired: impl IntoArray,
    opts: &EqualOpts,
) -> Result<(), AssertionError> {
    let EqualOpts { err_msg, verbose, strict, __more: () } = opts;
    let opts = ArrayCompareOpts {
        err_msg: err_msg.clone(),
        verbose: *verbose,
        header: "Arrays are not equal".to_owned(),
        strict: *strict,
        ..Default::default()
    };
    check_array_compare_with(|x, y| x.rich_compare(&y.into(), CmpOp::Eq), actual, desired, &opts)
}

/// [`check_array_equal_with`] of an array and a dict or dtype. NumPy puts these into an array of
/// objects, which has no counterpart here.
pub(super) fn check_opaque_equal(actual: &Item, desired: &Item, opts: &EqualOpts) -> Result<()> {
    let EqualOpts { err_msg, verbose, strict, __more: () } = opts;
    let ((Item::Array(a), object) | (object, Item::Array(a))) = (actual, desired) else {
        bail!(Type, "one of the operands must be an array");
    };
    let fail = |reason: &str| {
        let shown = [actual, desired].map(|item| match item {
            Item::Array(a) => {
                array_repr_with(a, &ArrayReprOpts { precision: Some(6), ..Default::default() })
            }
            object => {
                let repr = object.repr()?;
                let last_line = "array(".len() * usize::from(!repr.contains('\n'))
                    + len(repr.rsplit('\n').next().unwrap_or_default())
                    + 1;
                // The dtype is on its own line if it does not fit.
                let fits =
                    last_line + "dtype=object)".len() < get_printoptions()?.linewidth as usize;
                let space = if fits { " " } else { "\n      " };
                Ok(format!("array({repr},{space}dtype=object)"))
            }
        });
        let shown = shown.into_iter().collect::<Result<Vec<_>>>()?;
        let header = "Arrays are not equal".to_owned();
        let opts = BuildErrMsgOpts { header, verbose: *verbose, ..Default::default() };
        Err(failure(compose(shown, &format!("{err_msg}\n{reason}"), &opts)?))
    };
    if *strict && a.ndim() > 0 {
        let (x, y) = match actual {
            Item::Array(_) => (fmt_tuple(a.shape()), "()".to_owned()),
            _ => ("()".to_owned(), fmt_tuple(a.shape())),
        };
        return fail(&format!("(shapes {x}, {y} mismatch)"));
    }
    if *strict && a.dtype().num() != TypeNum::Object {
        let (x, y) = match actual {
            Item::Array(_) => (a.dtype().to_string(), "object".to_owned()),
            _ => ("object".to_owned(), a.dtype().to_string()),
        };
        return fail(&format!("(dtypes {x}, {y} mismatch)"));
    }
    // Only the first operand decides how to compare.
    let is_first = matches!(actual, Item::Array(_));
    if is_first && a.dtype().num() == TypeNum::Void {
        bail!(Type, "Cannot compare structured or void to non-void arrays.");
    }
    let mut different = Vec::with_capacity(a.size());
    let flat = a.ravel()?;
    for i in 0..a.size() {
        let element = Item::from(flat.item_at(&[i as isize])?).unboxed()?;
        different.push(!element.equals(object)?);
    }
    let count = different.iter().filter(|&&v| v).count();
    if count == 0 {
        return Ok(());
    }
    let mut remarks = mismatched_elements(count as i64, a.size())?;
    if a.ndim() > 0 {
        let positions = argwhere(&NdArray::from_vec(different).reshape(a.shape())?)?;
        let elements = |at: &[isize]| {
            let (x, y) = (element_text(a, at)?, object.text()?);
            Ok(if is_first { [x, y] } else { [y, x] })
        };
        remarks.push_str(&first_mismatches(
            &positions,
            elements,
            &ArrayCompareOpts::default().names,
        )?);
    }
    fail(&remarks)
}

/// Is every element of `x` less than that of `y`? NaNs at the same places are left out, as are
/// not infinities.
pub fn check_array_less(x: impl IntoArray, y: impl IntoArray) -> Result<(), AssertionError> {
    check_array_less_with(x, y, &EqualOpts::default())
}

/// [`check_array_less`] with keyword arguments.
pub fn check_array_less_with(
    x: impl IntoArray,
    y: impl IntoArray,
    opts: &EqualOpts,
) -> Result<(), AssertionError> {
    let EqualOpts { err_msg, verbose, strict, __more: () } = opts;
    let opts = ArrayCompareOpts {
        err_msg: err_msg.clone(),
        verbose: *verbose,
        header: "Arrays are not strictly ordered `x < y`".to_owned(),
        equal_inf: false,
        strict: *strict,
        names: ["x".to_owned(), "y".to_owned()],
        ..Default::default()
    };
    check_array_compare_with(|x, y| x.rich_compare(&y.into(), CmpOp::Lt), x, y, &opts)
}

/// Keyword arguments of [`check_array_almost_equal_with`].
#[derive(Clone, Debug)]
pub struct ArrayAlmostEqualOpts {
    /// Elements may differ by less than `1.5 * 10**-decimal`.
    pub decimal: i32,
    /// Printed if the check fails.
    pub err_msg: String,
    /// Show the arrays if the check fails?
    pub verbose: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ArrayAlmostEqualOpts {
    fn default() -> Self {
        ArrayAlmostEqualOpts { decimal: 6, err_msg: String::new(), verbose: true, __more: () }
    }
}

/// Do two arrays agree to 6 decimals? Their elements may differ by less than `1.5e-6`.
/// Prefer [`check_allclose`].
pub fn check_array_almost_equal(
    actual: impl IntoArray,
    desired: impl IntoArray,
) -> Result<(), AssertionError> {
    check_array_almost_equal_with(actual, desired, &ArrayAlmostEqualOpts::default())
}

/// [`check_array_almost_equal`] with keyword arguments.
pub fn check_array_almost_equal_with(
    actual: impl IntoArray,
    desired: impl IntoArray,
    opts: &ArrayAlmostEqualOpts,
) -> Result<(), AssertionError> {
    let ArrayAlmostEqualOpts { decimal, err_msg, verbose, __more: () } = opts;
    let compare = |x: &NdArray, y: &NdArray| {
        // No integers, whose smallest value has no absolute value.
        let dtype = result_type([ResultArg::from(y), ResultArg::from(1.0)])?;
        let y = asanyarray_with(y, &AsarrayOpts { dtype: Some(dtype), ..<_>::default() })?;
        let mut difference = umath::absolute(umath::subtract(x, y)?)?;
        let num = difference.dtype().num();
        if num == TypeNum::Object && difference.ndim() == 0 {
            let name = object_type_name(&difference)?;
            bail!(Attribute, "'{name}' object has no attribute 'dtype'");
        }
        if !num.is_number() && num != TypeNum::TimeDelta {
            difference = difference.astype(DType::F64)?;
        }
        difference.rich_compare(&tolerance(*decimal)?.into(), CmpOp::Lt)
    };
    let opts = ArrayCompareOpts {
        err_msg: err_msg.clone(),
        verbose: *verbose,
        header: format!("Arrays are not almost equal to {decimal} decimals"),
        precision: Some(*decimal as isize),
        ..Default::default()
    };
    check_array_compare_with(compare, actual, desired, &opts)
}

/// `1.5 * 10.0**-decimal`
pub(super) fn tolerance(decimal: i32) -> Result<f64> {
    let power = 10f64.powf(-f64::from(decimal));
    if power.is_infinite() {
        bail!(Overflow, "(34, 'Numerical result out of range')");
    }
    Ok(1.5 * power)
}

/// Keyword arguments of [`check_allclose_with`].
#[derive(Clone, Debug)]
pub struct AllcloseOpts {
    /// Tolerance relative to the absolute value of `desired`.
    pub rtol: Operand,
    /// Absolute tolerance. May be a `timedelta64`.
    pub atol: Operand,
    /// Is NaN equal to NaN?
    pub equal_nan: bool,
    /// Printed if the check fails.
    pub err_msg: String,
    /// Show the arrays if the check fails?
    pub verbose: bool,
    /// Require arrays of the same shape and dtype, so that a number is not compared with all
    /// elements of an array.
    pub strict: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AllcloseOpts {
    fn default() -> Self {
        AllcloseOpts {
            rtol: 1e-7.into(),
            atol: 0.into(),
            equal_nan: true,
            err_msg: String::new(),
            verbose: true,
            strict: false,
            __more: (),
        }
    }
}

/// Are two arrays equal up to a relative difference of `1e-7`? NaNs are equal. A number is
/// compared with all elements of the other array.
pub fn check_allclose(
    actual: impl IntoArray,
    desired: impl IntoArray,
) -> Result<(), AssertionError> {
    check_allclose_with(actual, desired, &AllcloseOpts::default())
}

/// [`check_allclose`] with keyword arguments: elements may differ by
/// `atol + rtol * abs(desired)`.
///
/// ```
/// use rustynumpy_lib::testing::{AllcloseOpts, check_allclose_with};
///
/// let opts = AllcloseOpts { rtol: 0.1.into(), ..Default::default() };
/// assert!(check_allclose_with([1.0, 2.0], [1.05, 2.05], &opts).is_ok());
/// ```
pub fn check_allclose_with(
    actual: impl IntoArray,
    desired: impl IntoArray,
    opts: &AllcloseOpts,
) -> Result<(), AssertionError> {
    let AllcloseOpts { rtol, atol, equal_nan, err_msg, verbose, strict, __more: () } = opts;
    let (actual, desired) = (asanyarray(actual)?, asanyarray(desired)?);
    let atol_text = match atol {
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num() == TypeNum::TimeDelta => {
            scalar_str(&a.to_scalar()?)?
        }
        atol => general(atol)?,
    };
    let close = IscloseOpts {
        rtol: rtol.clone(),
        atol: atol.clone(),
        equal_nan: *equal_nan,
        ..Default::default()
    };
    let opts = ArrayCompareOpts {
        err_msg: err_msg.clone(),
        verbose: *verbose,
        header: format!("Not equal to tolerance rtol={}, atol={atol_text}", general(rtol)?),
        equal_nan: *equal_nan,
        strict: *strict,
        ..Default::default()
    };
    compare_arrays(&mut |x, y| isclose_with(x, y, &close), actual, desired, &opts)
}

/// `format(v, 'g')`
pub(super) fn general(v: &Operand) -> Result<String> {
    use rustynumpy_core::operand::WeakScalar;
    match v {
        Operand::Array(a) => array_format(a, "g"),
        Operand::Weak(WeakScalar::Int(v)) => format_spec(&FormatArg::Int(v.to_bigint()), "g"),
        Operand::Weak(WeakScalar::Float(v)) => format_spec(&FormatArg::Float(*v), "g"),
        Operand::Weak(WeakScalar::Complex(v)) => format_spec(&FormatArg::Complex(*v), "g"),
    }
}

/// [`check_array_compare`] that panics.
#[track_caller]
pub fn assert_array_compare(
    comparison: impl FnMut(&NdArray, &NdArray) -> Result<NdArray>,
    x: impl IntoArray,
    y: impl IntoArray,
) {
    pass(check_array_compare(comparison, x, y))
}

/// [`check_array_compare_with`] that panics.
#[track_caller]
pub fn assert_array_compare_with(
    comparison: impl FnMut(&NdArray, &NdArray) -> Result<NdArray>,
    x: impl IntoArray,
    y: impl IntoArray,
    opts: &ArrayCompareOpts,
) {
    pass(check_array_compare_with(comparison, x, y, opts))
}

macro_rules! assertions {
    ($($name:ident = $check:ident, $with:ident = $check_with:ident($opts:ident);)*) => {$(
        #[doc = concat!("[`", stringify!($check), "`] that panics.")]
        #[track_caller]
        pub fn $name(actual: impl IntoArray, desired: impl IntoArray) {
            pass($check(actual, desired))
        }

        #[doc = concat!("[`", stringify!($check_with), "`] that panics.")]
        #[track_caller]
        pub fn $with(actual: impl IntoArray, desired: impl IntoArray, opts: &$opts) {
            pass($check_with(actual, desired, opts))
        }
    )*};
}
assertions! {
    assert_array_equal = check_array_equal,
        assert_array_equal_with = check_array_equal_with(EqualOpts);
    assert_array_less = check_array_less,
        assert_array_less_with = check_array_less_with(EqualOpts);
    assert_array_almost_equal = check_array_almost_equal,
        assert_array_almost_equal_with = check_array_almost_equal_with(ArrayAlmostEqualOpts);
    assert_allclose = check_allclose, assert_allclose_with = check_allclose_with(AllcloseOpts);
}
