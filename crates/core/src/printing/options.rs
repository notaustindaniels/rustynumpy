//! Print options (`_core/printoptions.py`, first part of `_core/arrayprint.py`).

use std::cell::RefCell;
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, RwLock};

use crate::array::NdArray;
use crate::error::{Error, Result};
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// When to print how many digits of floats.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum FloatMode {
    /// Always `precision` digits after the point.
    Fixed,
    /// As many digits as identify each number; `precision` is ignored.
    Unique,
    /// Like `Unique`, but at most `precision` digits.
    #[default]
    MaxPrec,
    /// Like `MaxPrec`, but the same number of digits for all elements.
    MaxPrecEqual,
}

impl FloatMode {
    pub fn as_str(self) -> &'static str {
        match self {
            FloatMode::Fixed => "fixed",
            FloatMode::Unique => "unique",
            FloatMode::MaxPrec => "maxprec",
            FloatMode::MaxPrecEqual => "maxprec_equal",
        }
    }
}

impl FromStr for FloatMode {
    type Err = Error;
    fn from_str(s: &str) -> Result<FloatMode> {
        use FloatMode::*;
        [Fixed, Unique, MaxPrec, MaxPrecEqual].into_iter().find(|m| m.as_str() == s).ok_or_else(
            || {
                err!(
                    Value,
                    "floatmode option must be one of \"fixed\", \"unique\", \"maxprec\", \
                     \"maxprec_equal\""
                )
            },
        )
    }
}

/// What to print in front of positive numbers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Sign {
    /// `'-'`: nothing.
    #[default]
    Minus,
    /// `'+'`: a plus sign.
    Plus,
    /// `' '`: a space.
    Space,
}

impl Sign {
    pub fn as_str(self) -> &'static str {
        match self {
            Sign::Minus => "-",
            Sign::Plus => "+",
            Sign::Space => " ",
        }
    }
}

impl FromStr for Sign {
    type Err = Error;
    fn from_str(s: &str) -> Result<Sign> {
        match s {
            "-" => Ok(Sign::Minus),
            "+" => Ok(Sign::Plus),
            " " => Ok(Sign::Space),
            _ => bail!(Value, "sign option must be one of ' ', '+', or '-'"),
        }
    }
}

/// Print like an older version of NumPy. Older modes are less than newer ones.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Legacy {
    /// Spaces for signs, other rules for line breaks, and 0-d arrays like Python objects.
    V1_13,
    /// No spaces after the colons of structured dtypes.
    V1_21,
    /// The `repr` of scalars without their type.
    V1_25,
    /// No `shape=` in the `repr` of summarised arrays.
    V2_1,
    /// Exponents for `float16` and `float32` from the same size on as for `float64`, and no
    /// `shape=` either.
    V2_2,
    /// `False`: print like the current version.
    #[default]
    Off,
}

impl Legacy {
    /// The value of the option in Python, `None` for `False`.
    pub fn as_str(self) -> Option<&'static str> {
        Some(match self {
            Legacy::V1_13 => "1.13",
            Legacy::V1_21 => "1.21",
            Legacy::V1_25 => "1.25",
            Legacy::V2_1 => "2.1",
            Legacy::V2_2 => "2.2",
            Legacy::Off => return None,
        })
    }
}

/// NumPy issues a warning about other versions, and any attempt to print with them is a
/// `TypeError`. Here the text itself is that error.
impl FromStr for Legacy {
    type Err = Error;
    fn from_str(s: &str) -> Result<Legacy> {
        use Legacy::*;
        if let Some(v) =
            [V1_13, V1_21, V1_25, V2_1, V2_2].into_iter().find(|v| v.as_str() == Some(s))
        {
            return Ok(v);
        }
        warnings::warn(
            Category::User,
            "legacy printing option can currently only be '1.13', '1.21', '1.25', '2.1', '2.2' \
             or `False`",
        )?;
        bail!(Type, "'<=' not supported between instances of 'str' and 'int'")
    }
}

/// Which elements a custom formatter is for: the keys of the option `formatter`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum FormatterKey {
    Bool,
    Int,
    TimeDelta,
    DateTime,
    /// `float16`, `float32` and `float64`
    Float,
    LongFloat,
    ComplexFloat,
    LongComplexFloat,
    /// `bytes_`, `str_` and `StringDType`
    NumpyStr,
    Object,
    /// Void elements without fields, and those of user-defined dtypes.
    Void,
    /// All of the above.
    All,
    /// The same as `Int`.
    IntKind,
    /// `Float` and `LongFloat`
    FloatKind,
    /// `ComplexFloat` and `LongComplexFloat`
    ComplexKind,
    /// The same as `NumpyStr`.
    StrKind,
}

impl FormatterKey {
    const NAMES: [(&'static str, FormatterKey); 16] = [
        ("bool", FormatterKey::Bool),
        ("int", FormatterKey::Int),
        ("timedelta", FormatterKey::TimeDelta),
        ("datetime", FormatterKey::DateTime),
        ("float", FormatterKey::Float),
        ("longfloat", FormatterKey::LongFloat),
        ("complexfloat", FormatterKey::ComplexFloat),
        ("longcomplexfloat", FormatterKey::LongComplexFloat),
        ("numpystr", FormatterKey::NumpyStr),
        ("object", FormatterKey::Object),
        ("void", FormatterKey::Void),
        ("all", FormatterKey::All),
        ("int_kind", FormatterKey::IntKind),
        ("float_kind", FormatterKey::FloatKind),
        ("complex_kind", FormatterKey::ComplexKind),
        ("str_kind", FormatterKey::StrKind),
    ];

    /// The key called `name` in Python. NumPy ignores formatters with other keys.
    pub fn from_name(name: &str) -> Option<FormatterKey> {
        Self::NAMES.iter().find(|(n, _)| *n == name).map(|&(_, key)| key)
    }

    /// Name of the key in Python.
    pub fn as_str(self) -> &'static str {
        Self::NAMES.iter().find(|(_, key)| *key == self).expect("all keys have names").0
    }

    /// The key for several types that includes this one.
    fn kind(self) -> Option<FormatterKey> {
        match self {
            FormatterKey::Int => Some(FormatterKey::IntKind),
            FormatterKey::Float | FormatterKey::LongFloat => Some(FormatterKey::FloatKind),
            FormatterKey::ComplexFloat | FormatterKey::LongComplexFloat => {
                Some(FormatterKey::ComplexKind)
            }
            FormatterKey::NumpyStr => Some(FormatterKey::StrKind),
            _ => None,
        }
    }
}

/// Turns an element into text. A missing string comes as the missing-value object of its dtype.
pub type FormatFn = Arc<dyn Fn(&Scalar) -> Result<String> + Send + Sync>;

/// The option `formatter`: functions that replace the usual text of some elements.
///
/// ```
/// use rustynumpy_core::printing::{Array2StringOpts, Formatters, FormatterKey, array2string_with};
/// use rustynumpy_core::{NdArray, Scalar};
///
/// let hex = Formatters::new().with(FormatterKey::Int, |x| match x {
///     Scalar::I64(v) => Ok(format!("{v:#x}")),
///     other => Ok(other.to_string()),
/// });
/// let opts = Array2StringOpts { formatter: Some(hex), ..Default::default() };
/// assert_eq!(array2string_with(&NdArray::from([0i64, 31]), &opts).unwrap(), "[0x0 0x1f]");
/// ```
#[derive(Clone, Default)]
pub struct Formatters(Vec<(FormatterKey, FormatFn)>);

impl Formatters {
    pub fn new() -> Formatters {
        Formatters::default()
    }

    /// Add a formatter, or replace the one with this key.
    pub fn with(
        self,
        key: FormatterKey,
        f: impl Fn(&Scalar) -> Result<String> + Send + Sync + 'static,
    ) -> Formatters {
        self.with_shared(key, Arc::new(f))
    }

    /// [`Formatters::with`] for a function that is shared already.
    pub fn with_shared(mut self, key: FormatterKey, f: FormatFn) -> Formatters {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = f,
            None => self.0.push((key, f)),
        }
        self
    }

    /// The formatter given for exactly this key.
    pub fn get(&self, key: FormatterKey) -> Option<&FormatFn> {
        self.0.iter().find(|(k, _)| *k == key).map(|(_, f)| f)
    }

    /// The formatter given for the type `key` or for its kind, but not for all types.
    pub(super) fn lookup_kind(&self, key: FormatterKey) -> Option<&FormatFn> {
        self.get(key).or_else(|| key.kind().and_then(|kind| self.get(kind)))
    }
}

impl fmt::Debug for Formatters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.0.iter().map(|(key, _)| key.as_str())).finish()
    }
}

/// The option `override_repr`: replaces `repr` of arrays.
#[derive(Clone)]
pub struct OverrideRepr(pub Arc<dyn Fn(&NdArray) -> Result<String> + Send + Sync>);

impl OverrideRepr {
    pub fn new(f: impl Fn(&NdArray) -> Result<String> + Send + Sync + 'static) -> OverrideRepr {
        OverrideRepr(Arc::new(f))
    }
}
impl fmt::Debug for OverrideRepr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OverrideRepr")
    }
}

/// All print options with their values: `np.get_printoptions()`.
#[derive(Clone, Debug)]
pub struct PrintOptions {
    /// Elements at both ends of each axis that a summary shows.
    pub edgeitems: isize,
    /// Arrays with more elements are summarised; may be infinite.
    pub threshold: f64,
    pub floatmode: FloatMode,
    /// Digits after the point of floats.
    pub precision: isize,
    /// Do not use exponents because of small numbers.
    pub suppress: bool,
    /// Characters per line. Where Python allows any number, round it down.
    pub linewidth: isize,
    pub nanstr: String,
    pub infstr: String,
    pub sign: Sign,
    pub formatter: Option<Formatters>,
    pub legacy: Legacy,
    pub override_repr: Option<OverrideRepr>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for PrintOptions {
    fn default() -> Self {
        PrintOptions {
            edgeitems: 3,
            threshold: 1000.0,
            floatmode: FloatMode::MaxPrec,
            precision: 8,
            suppress: false,
            linewidth: 75,
            nanstr: "nan".to_owned(),
            infstr: "inf".to_owned(),
            sign: Sign::Minus,
            formatter: None,
            legacy: Legacy::Off,
            override_repr: None,
            __more: (),
        }
    }
}

/// Arguments of [`set_printoptions`] and [`printoptions`]. What is `None` stays as it is,
/// except for `formatter` and `override_repr`, which are reset.
#[derive(Clone, Debug, Default)]
pub struct PrintOpts {
    pub precision: Option<isize>,
    /// May be infinite, but not NaN.
    pub threshold: Option<f64>,
    pub edgeitems: Option<isize>,
    pub linewidth: Option<isize>,
    pub suppress: Option<bool>,
    pub nanstr: Option<String>,
    pub infstr: Option<String>,
    pub formatter: Option<Formatters>,
    pub sign: Option<Sign>,
    pub floatmode: Option<FloatMode>,
    pub legacy: Option<Legacy>,
    pub override_repr: Option<OverrideRepr>,
    #[doc(hidden)]
    pub __more: (),
}

pub(super) fn check_threshold(threshold: Option<f64>) -> Result<()> {
    if threshold.is_some_and(f64::is_nan) {
        bail!(Value, "threshold must be non-NAN, try sys.maxsize for untruncated representation");
    }
    Ok(())
}

impl PrintOptions {
    /// These options after `np.set_printoptions` with the given arguments.
    pub fn updated(&self, new: &PrintOpts) -> Result<PrintOptions> {
        check_threshold(new.threshold)?;
        let legacy = new.legacy.unwrap_or(self.legacy);
        let sign = match legacy {
            Legacy::V1_13 => Sign::Minus,
            _ => new.sign.unwrap_or(self.sign),
        };
        Ok(PrintOptions {
            edgeitems: new.edgeitems.unwrap_or(self.edgeitems),
            threshold: new.threshold.unwrap_or(self.threshold),
            floatmode: new.floatmode.unwrap_or(self.floatmode),
            precision: new.precision.unwrap_or(self.precision),
            suppress: new.suppress.unwrap_or(self.suppress),
            linewidth: new.linewidth.unwrap_or(self.linewidth),
            nanstr: new.nanstr.as_ref().unwrap_or(&self.nanstr).clone(),
            infstr: new.infstr.as_ref().unwrap_or(&self.infstr).clone(),
            sign,
            formatter: new.formatter.clone(),
            legacy,
            override_repr: new.override_repr.clone(),
            __more: (),
        })
    }
}

/// Supplies the options when no [`printoptions`] block is active. The Python extension reads
/// its context variable here. It is called for every number that is printed on its own, so it
/// should keep what it made of the variable.
pub type Provider = fn() -> Result<Arc<PrintOptions>>;

static PROVIDER: RwLock<Option<Provider>> = RwLock::new(None);

#[derive(Default)]
struct State {
    /// The thread's own settings, `None` for the default.
    own: Option<Arc<PrintOptions>>,
    /// Those of the active [`printoptions`] blocks.
    blocks: Vec<Arc<PrintOptions>>,
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State { own: None, blocks: Vec::new() }) };
}

/// Install (or with `None` remove) the process-wide provider, returning the previous one.
pub fn set_provider(provider: Option<Provider>) -> Option<Provider> {
    let mut slot = PROVIDER.write().unwrap_or_else(|e| e.into_inner());
    std::mem::replace(&mut *slot, provider)
}

/// The active options.
pub(super) fn current() -> Result<Arc<PrintOptions>> {
    if let Some(options) = STATE.with_borrow(|s| s.blocks.last().cloned()) {
        return Ok(options);
    }
    let provider = *PROVIDER.read().unwrap_or_else(|e| e.into_inner());
    match provider {
        Some(p) => p(),
        None => Ok(STATE.with_borrow(|s| s.own.clone()).unwrap_or_default()),
    }
}

/// The active `legacy` option.
pub(crate) fn legacy_mode() -> Result<Legacy> {
    let provided = PROVIDER.read().unwrap_or_else(|e| e.into_inner()).is_some();
    let own = STATE.try_with(|s| {
        let s = s.borrow();
        match s.blocks.last() {
            Some(options) => Some(options.legacy),
            None if provided => None,
            None => Some(s.own.as_ref().map_or(Legacy::Off, |options| options.legacy)),
        }
    });
    match own {
        Ok(Some(legacy)) => Ok(legacy),
        Ok(None) => Ok(current()?.legacy),
        // The thread is ending.
        Err(_) => Ok(Legacy::Off),
    }
}

/// [`legacy_mode`] for text that cannot fail.
pub(crate) fn legacy_or_default() -> Legacy {
    legacy_mode().unwrap_or_default()
}

/// The active print options of this thread.
pub fn get_printoptions() -> Result<PrintOptions> {
    current().map(Arc::unwrap_or_clone)
}

/// Change this thread's print options, or those of the innermost [`printoptions`] block.
///
/// Fails if the threshold is NaN. Has no visible effect while a [`Provider`] supplies the
/// options: change them where it reads them, with [`PrintOptions::updated`].
///
/// ```
/// use rustynumpy_core::printing::{PrintOpts, set_printoptions};
/// use rustynumpy_core::NdArray;
///
/// set_printoptions(&PrintOpts { precision: Some(4), ..Default::default() }).unwrap();
/// assert_eq!(NdArray::from([1.123456789]).to_string(), "[1.1235]");
/// ```
pub fn set_printoptions(opts: &PrintOpts) -> Result<()> {
    let old = STATE.with_borrow(|s| s.blocks.last().or(s.own.as_ref()).cloned());
    let new = Arc::new(old.unwrap_or_default().updated(opts)?);
    // The replaced options are dropped outside of the borrow.
    let _old = STATE.with_borrow_mut(|s| match s.blocks.last_mut() {
        Some(slot) => Some(std::mem::replace(slot, new)),
        None => s.own.replace(new),
    });
    Ok(())
}

/// Run `f` with changed print options: `with np.printoptions(...) as options:`.
///
/// ```
/// use rustynumpy_core::printing::{PrintOpts, printoptions};
/// use rustynumpy_core::NdArray;
///
/// let a = NdArray::from([2.0 / 3.0]);
/// let opts = PrintOpts { precision: Some(2), ..Default::default() };
/// assert_eq!(printoptions(&opts, |_| a.to_string()).unwrap(), "[0.67]");
/// assert_eq!(a.to_string(), "[0.66666667]");
/// ```
pub fn printoptions<R>(opts: &PrintOpts, f: impl FnOnce(&PrintOptions) -> R) -> Result<R> {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            drop(STATE.with_borrow_mut(|s| s.blocks.pop()));
        }
    }
    let options = Arc::new(current()?.updated(opts)?);
    STATE.with_borrow_mut(|s| s.blocks.push(options.clone()));
    let _pop = Pop;
    Ok(f(&options))
}
