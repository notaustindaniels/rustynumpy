//! `StringConverter` (`lib/_iotools.py`): text to values, with a type that may still change.

use std::cell::RefCell;
use std::rc::Rc;

use super::converter::{Builtin, Converter, FieldText};
use super::iotools::{code_points, strip, type_dtype};
use super::value::{Value, array_of_text};
use crate::bail;
use crate::create::{IntoArray, Nested};
use crate::dtype::info::{AbstractType, ScalarClass, issubdtype};
use crate::dtype::{DType, TypeNum};
use crate::element::c128;
use crate::error::{Error, ErrorKind, Result};

/// One step of the order in which [`StringConverter`]s try functions: the scalar type of the
/// values, the function, and the value for missing entries.
#[derive(Clone, Debug)]
pub struct MapperEntry {
    class: ScalarClass,
    func: Converter,
    default: Value,
}

impl MapperEntry {
    pub fn new(
        class: impl Into<ScalarClass>,
        func: Converter,
        default: impl IntoArray,
    ) -> MapperEntry {
        MapperEntry { class: class.into(), func, default: default.into_nested().into() }
    }

    /// An entry whose type is that of `np.array(default)`.
    pub fn from_default(func: Converter, default: impl IntoArray) -> Result<MapperEntry> {
        let default = Value::from(default.into_nested());
        Ok(MapperEntry { class: type_dtype(&default.dtype()?).into(), func, default })
    }

    pub fn class(&self) -> &ScalarClass {
        &self.class
    }
    pub fn func(&self) -> &Converter {
        &self.func
    }
    pub fn default(&self) -> Nested {
        self.default.clone().into()
    }
}

thread_local! {
    static MAPPER: RefCell<Rc<Vec<MapperEntry>>> = RefCell::new(Rc::new(default_mapper()));
}

fn default_mapper() -> Vec<MapperEntry> {
    use AbstractType::{ComplexFloating, Floating, Integer};
    let entry = |class: ScalarClass, func: Builtin, default: Value| MapperEntry {
        class,
        func: func.into(),
        default,
    };
    let int = || Value::Int((-1i64).into());
    let nan = || Value::Float(f64::NAN);
    let complex_nan = || Value::Complex(c128::new(f64::NAN, 0.0));
    let text = || Value::Str(code_points("???"));
    vec![
        entry(DType::BOOL.into(), Builtin::Bool, Value::Bool(false)),
        entry(DType::I64.into(), Builtin::Int, int()),
        entry(DType::F64.into(), Builtin::Float, nan()),
        entry(DType::C128.into(), Builtin::Complex, complex_nan()),
        entry(DType::LONGDOUBLE.into(), Builtin::LongDouble, nan()),
        // For dtypes other than the default ones.
        entry(Integer.into(), Builtin::Int, int()),
        entry(Floating.into(), Builtin::Float, nan()),
        entry(ComplexFloating.into(), Builtin::Complex, complex_nan()),
        // Text accepts everything, so it has to be last.
        entry(DType::str_(0).into(), Builtin::Str, text()),
        entry(DType::bytes(0).into(), Builtin::Bytes, text()),
    ]
}

/// What a [`StringConverter`] starts with.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum ConverterStart {
    /// Boolean values, until there is something else.
    #[default]
    Detect,
    /// Values of this dtype.
    DType(DType),
    /// The values that a function returns.
    Function(Converter),
}

impl From<DType> for ConverterStart {
    fn from(dtype: DType) -> ConverterStart {
        ConverterStart::DType(dtype)
    }
}
impl From<Converter> for ConverterStart {
    fn from(func: Converter) -> ConverterStart {
        ConverterStart::Function(func)
    }
}

/// Options of [`StringConverter::with`].
#[derive(Clone, Debug, Default)]
pub struct StringConverterOpts {
    /// The value for missing entries. `None` chooses one that suits the type.
    pub default: Option<Nested>,
    /// Texts of missing entries. The empty text is always one of them.
    pub missing_values: Vec<String>,
    /// Never change the function or the type.
    pub locked: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`StringConverter::update`].
#[derive(Clone, Debug)]
pub struct UpdateOpts {
    /// The value for missing entries, which determines the type. With `None` the old one stays,
    /// and the value for `testing_value` determines the type.
    pub default: Option<Nested>,
    /// The default is `"1"`.
    pub testing_value: Option<String>,
    /// Further texts of missing entries. `None` removes all of them.
    pub missing_values: Option<Vec<String>>,
    pub locked: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for UpdateOpts {
    fn default() -> UpdateOpts {
        UpdateOpts {
            default: None,
            testing_value: None,
            missing_values: Some(Vec::new()),
            locked: false,
            __more: (),
        }
    }
}

/// Converts texts to values and finds out of which type they are: while there is text that is no
/// value, [`upgrade`](StringConverter::upgrade) goes on from booleans to integers, floating point,
/// complex and text.
///
/// ```
/// use rustynumpy_core::DType;
/// use rustynumpy_core::io::text::StringConverter;
///
/// let mut converter = StringConverter::detect();
/// converter.iterupgrade(&["1", "2.5", ""])?;
/// assert_eq!(converter.dtype()?, DType::F64);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct StringConverter {
    pub(super) func: Converter,
    default: Value,
    pub(super) class: ScalarClass,
    /// The entry of the mapper that is in use.
    status: usize,
    locked: bool,
    /// A value was converted.
    pub(super) checked: bool,
    missing_values: Vec<Vec<u32>>,
    initial_default: Value,
}

/// Would `except ValueError` catch it?
pub(super) fn is_value_error(e: &Error) -> bool {
    matches!(
        e.kind(),
        ErrorKind::Value
            | ErrorKind::Unicode
            | ErrorKind::UnicodeEncode
            | ErrorKind::UnicodeDecode
            | ErrorKind::Axis
            | ErrorKind::LinAlg
            | ErrorKind::PolyDomain
    )
}

/// `np.dtype(class)`
pub(super) fn class_dtype(class: &ScalarClass) -> Result<DType> {
    use AbstractType::*;
    let message = match class {
        ScalarClass::Of(dtype) => return Ok(dtype.clone()),
        ScalarClass::Abstract(Number | Inexact | Floating) => {
            "Converting `np.inexact` or `np.floating` to a dtype not allowed"
        }
        ScalarClass::Abstract(ComplexFloating) => {
            "Converting `np.complex` to a dtype is not allowed."
        }
        ScalarClass::Abstract(Integer | SignedInteger) => {
            "Converting 'np.integer' or 'np.signedinteger' to a dtype is not allowed"
        }
        ScalarClass::Abstract(UnsignedInteger) => {
            "Converting `np.unsignedinteger` to a dtype is not allowed"
        }
        ScalarClass::Abstract(Character) => "Converting `np.character` to a dtype is not allowed",
        ScalarClass::Abstract(_) => "Converting `np.generic` to a dtype is not allowed.",
    };
    bail!(Type, "{message}")
}

/// `_dtypeortype`: times keep their unit, all others only their type.
fn dtype_or_type(dtype: &DType) -> ScalarClass {
    ScalarClass::Of(if dtype.num() == TypeNum::DateTime {
        dtype.clone()
    } else {
        type_dtype(dtype)
    })
}

/// `_find_map_entry`
fn find_entry(mapper: &[MapperEntry], dtype: &DType) -> Option<usize> {
    let class = type_dtype(dtype);
    let is_same = |e: &MapperEntry| matches!(&e.class, ScalarClass::Of(d) if d.class() == class.class() && issubdtype(&class, d));
    mapper
        .iter()
        .position(is_same)
        .or_else(|| mapper.iter().position(|e| issubdtype(&class, e.class.clone())))
}

impl Default for StringConverter {
    fn default() -> StringConverter {
        StringConverter::detect()
    }
}

impl StringConverter {
    /// `StringConverter()`
    pub fn detect() -> StringConverter {
        StringConverter {
            func: Builtin::Bool.into(),
            default: Value::Bool(false),
            class: DType::BOOL.into(),
            status: 0,
            locked: false,
            checked: false,
            missing_values: vec![Vec::new()],
            initial_default: Value::None,
        }
    }

    /// `StringConverter(dtype_or_func)`
    pub fn new(start: impl Into<ConverterStart>) -> Result<StringConverter> {
        StringConverter::with(start, &StringConverterOpts::default())
    }

    /// `StringConverter(dtype_or_func, default, missing_values, locked)`
    pub fn with(
        start: impl Into<ConverterStart>,
        opts: &StringConverterOpts,
    ) -> Result<StringConverter> {
        let missing: Vec<Vec<u32>> = opts.missing_values.iter().map(|s| code_points(s)).collect();
        let default = opts.default.clone().map_or(Value::None, Value::from);
        StringConverter::from_parts(&start.into(), default, &missing, opts.locked)
    }

    pub(super) fn from_parts(
        start: &ConverterStart,
        mut default: Value,
        missing_values: &[Vec<u32>],
        locked: bool,
    ) -> Result<StringConverter> {
        let mut out = StringConverter { locked, ..StringConverter::detect() };
        out.add_missing(missing_values);
        let (func, dtype) = match start {
            ConverterStart::Detect => {
                if !default.is_false()? {
                    out.default = default.clone();
                }
                out.initial_default = default;
                return Ok(out);
            }
            ConverterStart::DType(dtype) => (None, dtype.clone()),
            ConverterStart::Function(func) => {
                if matches!(default, Value::None) {
                    default = match func.call_value(FieldText::Str(&['0' as u32])) {
                        Err(e) if is_value_error(&e) => Value::None,
                        result => result?,
                    };
                }
                (Some(func.clone()), default.dtype()?)
            }
        };
        let mapper = StringConverter::mapper();
        let found = find_entry(&mapper, &dtype);
        out.status = found.unwrap_or(0);
        out.default = match (found, &default) {
            (Some(i), Value::None) => mapper[i].default.clone(),
            _ => default.clone(),
        };
        let entry = found.and_then(|i| mapper.get(i)).or(mapper.last());
        out.func = match (func, entry) {
            (Some(func), _) => func,
            (None, Some(entry)) => entry.func.clone(),
            (None, None) => bail!(Index, "list index out of range"),
        };
        // `int` is not robust enough.
        if out.func.is_builtin(Builtin::Int) {
            out.func = match dtype.num() {
                TypeNum::ULong => Builtin::UInt64,
                TypeNum::Long => Builtin::Int64,
                _ => Builtin::IntOfFloat,
            }
            .into();
        }
        out.class = dtype_or_type(&dtype);
        out.initial_default = default;
        Ok(out)
    }

    /// The functions in the order in which all converters of this thread try them, with their types and values
    /// for missing entries (`StringConverter._mapper`).
    pub fn mapper() -> Rc<Vec<MapperEntry>> {
        MAPPER.with_borrow(Rc::clone)
    }

    /// Replace the entries that all converters of this thread use.
    pub fn set_mapper(entries: Vec<MapperEntry>) {
        MAPPER.set(Rc::new(entries));
    }

    /// Add functions to the [mapper](StringConverter::mapper) in front of its last entry, each
    /// behind the ones before: `StringConverter.upgrade_mapper(func, default)` with
    /// [`MapperEntry::from_default`].
    pub fn upgrade_mapper(entries: impl IntoIterator<Item = MapperEntry>) {
        let mut mapper = StringConverter::mapper().to_vec();
        for entry in entries {
            mapper.insert(mapper.len().saturating_sub(1), entry);
        }
        StringConverter::set_mapper(mapper);
    }

    /// The function in use.
    pub fn func(&self) -> &Converter {
        &self.func
    }
    /// The value for missing entries.
    pub fn default_value(&self) -> Nested {
        self.default.clone().into()
    }
    /// The type of the values.
    pub fn class(&self) -> &ScalarClass {
        &self.class
    }
    /// `np.dtype(converter.type)`, which abstract types do not have.
    pub fn dtype(&self) -> Result<DType> {
        class_dtype(&self.class)
    }
    /// The position of the function in the [mapper](StringConverter::mapper).
    pub fn status(&self) -> usize {
        self.status
    }
    pub fn is_locked(&self) -> bool {
        self.locked
    }
    /// The texts of missing entries.
    pub fn missing_values(&self) -> Vec<String> {
        self.missing_values.iter().map(|s| FieldText::Str(s).to_text()).collect()
    }

    pub(super) fn missing_texts(&self) -> &[Vec<u32>] {
        &self.missing_values
    }

    fn add_missing(&mut self, texts: &[Vec<u32>]) {
        for text in texts {
            if !self.missing_values.contains(text) {
                self.missing_values.push(text.clone());
            }
        }
    }

    /// The value for a text. Text that is neither a value nor missing is a `ValueError`.
    pub fn call(&mut self, value: &str) -> Result<Nested> {
        self.strict(&code_points(value)).map(Nested::from)
    }

    /// The value for a text, or that for missing entries if there is a `ValueError`.
    pub fn call_loose(&self, value: &str) -> Result<Nested> {
        self.loose(&code_points(value)).map(Nested::from)
    }

    pub(super) fn loose(&self, value: &[u32]) -> Result<Value> {
        match self.func.call_value(FieldText::Str(value)) {
            Err(e) if is_value_error(&e) => Ok(self.default.clone()),
            result => result,
        }
    }

    pub(super) fn strict(&mut self, value: &[u32]) -> Result<Value> {
        if let Some(value) = self.try_convert(value)? {
            return Ok(value);
        }
        if self.missing_values.iter().any(|missing| missing == strip(value)) {
            if self.status == 0 {
                self.checked = false;
            }
            return Ok(self.default.clone());
        }
        bail!(Value, "Cannot convert string '{}'", FieldText::Str(value).to_text())
    }

    /// The value, or `None` after a `ValueError`.
    fn try_convert(&self, text: &[u32]) -> Result<Option<Value>> {
        let value = match self.func.call_value(FieldText::Str(text)) {
            Err(e) if is_value_error(&e) => return Ok(None),
            result => result?,
        };
        if !self.func.is_builtin(Builtin::Int) {
            return Ok(Some(value));
        }
        // Integers of any size are values for `int`, but not for the type.
        if let (Value::Int(v), ScalarClass::Of(dtype)) = (&value, &self.class)
            && dtype.num() == TypeNum::Long
            && v.as_i64().is_some()
        {
            return Ok(Some(value));
        }
        if matches!(&self.class, ScalarClass::Of(dtype) if dtype.num() == TypeNum::Object) {
            // Any text can be an object.
            return Ok(Some(value));
        }
        match array_of_text(text, class_dtype(&self.class)?) {
            Ok(_) => Ok(Some(value)),
            Err(e) if is_value_error(&e) || e.kind() == ErrorKind::Overflow => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Go on to the next function.
    fn do_upgrade(&mut self) -> Result<()> {
        if self.locked {
            bail!(ConverterLock, "Converter is locked and cannot be upgraded");
        }
        let mapper = StringConverter::mapper();
        if self.status >= mapper.len() {
            bail!(Converter, "Could not find a valid conversion function");
        }
        if self.status + 1 < mapper.len() {
            self.status += 1;
        }
        let entry = &mapper[self.status];
        self.class = entry.class.clone();
        self.func = entry.func.clone();
        self.default = match &self.initial_default {
            Value::None => entry.default.clone(),
            default => default.clone(),
        };
        Ok(())
    }

    /// Repeat `convert` with one function after the other until it succeeds.
    fn upgrade_until<T>(
        &mut self,
        mut convert: impl FnMut(&mut StringConverter) -> Result<T>,
    ) -> Result<T> {
        let mut is_last = false;
        loop {
            self.checked = true;
            match convert(self) {
                Err(e) if is_value_error(&e) => {}
                result => return result,
            }
            let status = self.status;
            self.do_upgrade()?;
            // The last function is tried again and again.
            if status == self.status && std::mem::replace(&mut is_last, true) {
                bail!(Recursion, "maximum recursion depth exceeded");
            }
        }
    }

    /// The value for a text from the first function that has one, starting with the current one.
    /// A locked converter that would have to change is a `ConverterLockError`.
    pub fn upgrade(&mut self, value: &str) -> Result<Nested> {
        self.upgrade_text(&code_points(value)).map(Nested::from)
    }

    pub(super) fn upgrade_text(&mut self, value: &[u32]) -> Result<Value> {
        self.upgrade_until(|converter| converter.strict(value))
    }

    /// Find the first function that has values for all texts, starting with the current one.
    pub fn iterupgrade<S: AsRef<str>>(&mut self, values: &[S]) -> Result<()> {
        let values: Vec<Vec<u32>> = values.iter().map(|s| code_points(s.as_ref())).collect();
        self.upgrade_all(|| values.iter().map(Vec::as_slice))
    }

    pub(super) fn upgrade_all<'a, I: Iterator<Item = &'a [u32]>>(
        &mut self,
        values: impl Fn() -> I,
    ) -> Result<()> {
        self.upgrade_until(|converter| {
            values().try_for_each(|text| converter.strict(text).map(drop))
        })
    }

    /// Use another function, whose values may be of any type.
    pub fn update(&mut self, func: Converter, opts: &UpdateOpts) -> Result<()> {
        let testing = opts.testing_value.as_deref().map(code_points);
        let missing: Option<Vec<_>> =
            opts.missing_values.as_ref().map(|v| v.iter().map(|s| code_points(s)).collect());
        let default = opts.default.clone().map_or(Value::None, Value::from);
        self.update_parts(func, default, testing.as_deref(), missing.as_deref(), opts.locked)
    }

    pub(super) fn update_parts(
        &mut self,
        func: Converter,
        default: Value,
        testing_value: Option<&[u32]>,
        missing_values: Option<&[Vec<u32>]>,
        locked: bool,
    ) -> Result<()> {
        self.locked = locked;
        let example = match default {
            Value::None => {
                let text = testing_value.filter(|s| !s.is_empty()).unwrap_or(&['1' as u32]);
                match func.call_value(FieldText::Str(text)) {
                    Err(e) if is_value_error(&e) || e.is_type_error() => Value::None,
                    result => result?,
                }
            }
            default => {
                self.default = default.clone();
                default
            }
        };
        self.func = func;
        self.class = dtype_or_type(&example.dtype()?);
        match missing_values {
            None => self.missing_values.clear(),
            Some(texts) => self.add_missing(texts),
        }
        Ok(())
    }
}
