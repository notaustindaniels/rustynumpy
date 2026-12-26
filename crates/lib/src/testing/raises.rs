//! Checks of errors and warnings: `assert_raises`, `assert_warns` and `assert_no_warnings`.

use rustynumpy_core::warnings::{Category, record};
use rustynumpy_core::{Error, ErrorKind, Result};

use super::regex::Regex;
use super::text::quoted;
use super::{AssertionError, failure, pass};

/// Is `kind` this exception or a subclass of it?
pub(super) fn is_kind(kind: ErrorKind, expected: ErrorKind) -> bool {
    use ErrorKind::*;
    let bases: &[ErrorKind] = match kind {
        Axis => &[Value, Index],
        Index | Key => &[Lookup],
        NotImplemented | Recursion | TooHard => &[Runtime],
        FileNotFound => &[Os],
        UnicodeEncode | UnicodeDecode => &[Unicode],
        Unicode | LinAlg | PolyDomain => &[Value],
        UFuncBinaryResolution => &[UFuncNoLoop],
        UFuncNoLoop | UFuncInputCasting | UFuncOutputCasting | DTypePromotion => &[Type],
        Mask => &[MaskedArray],
        _ => &[],
    };
    // Everything is an `Exception`.
    kind == expected || expected == Foreign || bases.iter().any(|&base| is_kind(base, expected))
}

/// The name of an exception with that of its module, unless it is one of Python's built-in ones.
pub(super) fn python_path(kind: ErrorKind) -> String {
    use ErrorKind::*;
    let module = match kind {
        Axis | TooHard | DTypePromotion => "numpy.exceptions.",
        LinAlg => "numpy.linalg.",
        Mask | MaskedArray => "numpy.ma.core.",
        PolyDomain => "numpy.polynomial.polyutils.",
        UFuncNoLoop | UFuncBinaryResolution | UFuncInputCasting | UFuncOutputCasting => {
            "numpy._core._exceptions."
        }
        BadZipFile => "zipfile.",
        Zlib => "zlib.",
        Unpickling => "_pickle.",
        Token => "tokenize.",
        _ => "",
    };
    format!("{module}{}", kind.python_name())
}

/// The errors that [`check_raises`] accepts: one kind or several. As in Python, subclasses are
/// accepted as well: `Value` includes `Axis`, `Type` includes `UFuncNoLoop`, and `Foreign`, the
/// class `Exception`, includes everything.
#[derive(Clone, Debug)]
pub struct ErrorKinds {
    kinds: Vec<ErrorKind>,
    is_tuple: bool,
}

impl From<ErrorKind> for ErrorKinds {
    fn from(kind: ErrorKind) -> Self {
        ErrorKinds { kinds: vec![kind], is_tuple: false }
    }
}
impl<const N: usize> From<[ErrorKind; N]> for ErrorKinds {
    fn from(kinds: [ErrorKind; N]) -> Self {
        ErrorKinds { kinds: kinds.to_vec(), is_tuple: true }
    }
}
impl From<&[ErrorKind]> for ErrorKinds {
    fn from(kinds: &[ErrorKind]) -> Self {
        ErrorKinds { kinds: kinds.to_vec(), is_tuple: true }
    }
}

impl ErrorKinds {
    fn include(&self, kind: ErrorKind) -> bool {
        self.kinds.iter().any(|&expected| is_kind(kind, expected))
    }

    fn name(&self) -> String {
        if !self.is_tuple {
            // `__name__` of the private exceptions is that of their public base class.
            let kind = self.kinds[0];
            let is_private = is_kind(kind, ErrorKind::UFuncNoLoop)
                || matches!(kind, ErrorKind::UFuncInputCasting | ErrorKind::UFuncOutputCasting);
            return if is_private { "UFuncTypeError" } else { kind.python_name() }.to_owned();
        }
        let classes = self.kinds.iter().map(|&kind| format!("<class '{}'>", python_path(kind)));
        let classes = classes.collect::<Vec<_>>().join(", ");
        format!("({classes}{})", if self.kinds.len() == 1 { "," } else { "" })
    }
}

/// `f.__name__`, which Python knows only for functions.
fn function_name<F: ?Sized>() -> &'static str {
    let name = std::any::type_name::<F>();
    if name.ends_with("{{closure}}") {
        return "<lambda>";
    }
    let name = name.split('<').next().unwrap_or(name);
    name.rsplit("::").next().unwrap_or(name)
}

/// Does `f` fail with one of these errors? Gives the error. Another error is returned as it is.
///
/// ```
/// use rustynumpy_core::{ErrorKind, NdArray};
/// use rustynumpy_lib::testing::check_raises;
///
/// let a = NdArray::from_vec(vec![1, 2, 3]);
/// let error = check_raises(ErrorKind::Value, || a.reshape([2, 2]))?;
/// assert_eq!(error.to_string(), "cannot reshape array of size 3 into shape (2,2)");
///
/// let failure = check_raises(ErrorKind::Value, || a.reshape([3, 1])).unwrap_err();
/// assert_eq!(failure.to_string(), "ValueError not raised by <lambda>");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn check_raises<T, F: FnOnce() -> Result<T>>(
    expected: impl Into<ErrorKinds>,
    f: F,
) -> Result<Error, AssertionError> {
    let expected = expected.into();
    match f() {
        Err(e) if expected.include(e.kind()) => Ok(e),
        Err(e) => Err(e),
        Ok(_) => {
            Err(failure(format!("{} not raised by {}", expected.name(), function_name::<F>())))
        }
    }
}

/// [`check_raises`], and does the text of the error contain a match of this regular expression?
///
/// The expression has Python's syntax. What has no place in a yes or no question is refused with
/// a `NotImplementedError`: references to groups, conditions, atomic groups, possessive
/// quantifiers, and the flags `i`, `x`, `a`, `L`.
///
/// ```
/// use rustynumpy_core::{ErrorKind, NdArray};
/// use rustynumpy_lib::testing::check_raises_regex;
///
/// let a = NdArray::from_vec(vec![1, 2, 3]);
/// check_raises_regex(ErrorKind::Value, r"size \d+ into shape", || a.reshape([2, 2]))?;
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn check_raises_regex<T, F: FnOnce() -> Result<T>>(
    expected: impl Into<ErrorKinds>,
    pattern: &str,
    f: F,
) -> Result<Error, AssertionError> {
    let regex = Regex::new(pattern)?;
    let error = check_raises(expected, f)?;
    if !regex.is_match(&error.message()) {
        let text = error.message();
        return Err(failure(format!("\"{pattern}\" does not match \"{text}\"")).with_cause(error));
    }
    Ok(error)
}

/// Does `f` issue a warning of this category or a subclass? Gives the result of `f`. The
/// warnings do not reach the installed handler, but those of other categories do.
///
/// NumPy deprecates this function in favour of Python's own tools. These do not exist here, and
/// so there is no `DeprecationWarning`.
///
/// ```
/// use rustynumpy_core::{umath, warnings::Category};
/// use rustynumpy_lib::testing::check_warns;
///
/// let result = check_warns(Category::Runtime, || umath::log(-1.0))?;
/// assert!(result.item::<f64>()?.is_nan());
/// let failure = check_warns(Category::Runtime, || umath::log(1.0)).unwrap_err();
/// assert_eq!(failure.to_string(), "No warning raised when calling <lambda>");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn check_warns<T, F: FnOnce() -> Result<T>>(
    category: Category,
    f: F,
) -> Result<T, AssertionError> {
    let (result, warnings) = record(Some(category), f);
    let result = result?;
    if warnings.is_empty() {
        let name = function_name::<F>();
        return Err(failure(format!("No warning raised when calling {name}")));
    }
    Ok(result)
}

/// Does `f` issue no warnings at all? Gives the result of `f`.
///
/// ```
/// use rustynumpy_core::umath;
/// use rustynumpy_lib::testing::check_no_warnings;
///
/// let failure = check_no_warnings(|| umath::log(0.0)).unwrap_err();
/// assert_eq!(
///     failure.to_string(),
///     "Got warnings when calling <lambda>: \
///      [RuntimeWarning('divide by zero encountered in log')]"
/// );
/// ```
pub fn check_no_warnings<T, F: FnOnce() -> Result<T>>(f: F) -> Result<T, AssertionError> {
    let (result, warnings) = record(None, f);
    let result = result?;
    if warnings.is_empty() {
        return Ok(result);
    }
    let repr = |w: &rustynumpy_core::warnings::Warning| {
        format!("{}({})", w.category.python_name(), quoted(&w.message))
    };
    let all = warnings.iter().map(repr).collect::<Vec<_>>().join(", ");
    Err(failure(format!("Got warnings when calling {}: [{all}]", function_name::<F>())))
}

/// [`check_raises`] that panics.
#[track_caller]
pub fn assert_raises<T, F: FnOnce() -> Result<T>>(expected: impl Into<ErrorKinds>, f: F) -> Error {
    pass(check_raises(expected, f))
}

/// [`check_raises_regex`] that panics.
#[track_caller]
pub fn assert_raises_regex<T, F: FnOnce() -> Result<T>>(
    expected: impl Into<ErrorKinds>,
    pattern: &str,
    f: F,
) -> Error {
    pass(check_raises_regex(expected, pattern, f))
}

/// [`check_warns`] that panics.
#[track_caller]
pub fn assert_warns<T, F: FnOnce() -> Result<T>>(category: Category, f: F) -> T {
    pass(check_warns(category, f))
}

/// [`check_no_warnings`] that panics.
#[track_caller]
pub fn assert_no_warnings<T, F: FnOnce() -> Result<T>>(f: F) -> T {
    pass(check_no_warnings(f))
}
