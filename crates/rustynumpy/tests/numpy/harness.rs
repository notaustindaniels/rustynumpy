//! What `test!` returns, and how results are compared.

use np::ma::{MaskOptions, MaskedArray};
use np::{Array, ArrayView, DType, ErrMode, ErrState, Error, Kind, complex128};
use rustynumpy as np;
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Debug;
use std::ops::Range;
use std::panic::Location;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// The results of the Python code in a test: `test!(name)`, with the name of the function.
macro_rules! test {
    ($name:ident) => {
        crate::harness::Test::new(module_path!(), stringify!($name))
    };
}

/// Collects what differs from NumPy, and fails at the end of the test.
pub struct Test {
    module: &'static str,
    results: Map<String, Value>,
    differences: RefCell<Vec<String>>,
}

type Module = Arc<Map<String, Value>>;

fn expected(module: &'static str) -> Module {
    static MODULES: Mutex<Option<HashMap<&'static str, Module>>> = Mutex::new(None);
    let mut modules = MODULES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let modules = modules.get_or_insert_with(HashMap::new);
    let results = modules.entry(module).or_insert_with(|| {
        let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/numpy/expected");
        let text = std::fs::read_to_string(folder.join(format!("{module}.json")));
        let text = text.unwrap_or_else(|_| "{}".to_owned());
        Arc::new(serde_json::from_str(&text).expect("valid JSON"))
    });
    results.clone()
}

impl Test {
    pub fn new(path: &'static str, name: &str) -> Test {
        let module = path.rsplit("::").next().unwrap();
        let results = match expected(module).get(name) {
            Some(Value::Object(results)) => results.clone(),
            _ => Map::new(),
        };
        Test {
            module,
            results,
            differences: RefCell::default(),
        }
    }

    #[track_caller]
    fn result(&self, code: &str) -> &Value {
        self.results.get(code).unwrap_or_else(|| {
            panic!(
                "no result of NumPy for `{code}`: run tools/expected_values.py {}",
                self.module
            )
        })
    }

    #[track_caller]
    fn report(&self, code: &str, difference: Option<String>) {
        if let Some(difference) = difference {
            let location = Location::caller();
            let text = format!("{code}\n    at {location}\n    {difference}");
            self.differences.borrow_mut().push(text);
        }
    }

    /// The array that a statement like `a = np.arange(6)` assigns to a variable. The variable
    /// exists in the following Python code.
    #[track_caller]
    pub fn given(&self, code: &str) -> Array {
        array_from(self.result(code)).unwrap_or_else(|error| panic!("`{code}`: {error:?}"))
    }

    /// The same for a masked array.
    #[track_caller]
    pub fn given_masked(&self, code: &str) -> MaskedArray {
        let expected = self.result(code);
        let make = || {
            let options = match &expected["fill_value"] {
                Value::Null => MaskOptions::new(),
                fill_value => MaskOptions::new().fill_value(array_from(fill_value)?),
            };
            let options = match &expected["mask"] {
                Value::Null => options,
                mask => options.mask(array_from(mask)?),
            };
            np::ma::masked_array(array_from(&expected["masked"])?, options)
        };
        make().unwrap_or_else(|error: Error| panic!("`{code}`: {error:?}"))
    }

    /// Shape, dtype and elements must be the same as those of NumPy. Floats may have an error in
    /// the last digits, compared with the largest element.
    #[track_caller]
    pub fn check(&self, code: &str, result: impl Actual) {
        self.report(code, result.difference(self.result(code), 32.0));
    }

    /// The same with more tolerance, for algorithms that accumulate rounding errors.
    #[track_caller]
    pub fn check_close(&self, code: &str, result: impl Actual) {
        self.report(code, result.difference(self.result(code), 4e6));
    }

    /// Both must fail, with the same class of exception and the same message.
    #[track_caller]
    pub fn fails<T: Debug>(&self, code: &str, result: np::Result<T>) {
        let expected = self.result(code);
        let class = expected["error"].as_str().expect("an error");
        // The subclasses for ufuncs are private in NumPy.
        let class = match class.starts_with("_UFunc") {
            true => "UFuncTypeError",
            false => class,
        };
        let message = expected["message"].as_str().expect("a message");
        self.compare_error(code, result, &format!("{class}: {message}"));
    }

    /// Both must fail, but the message is another one, since the one of NumPy would not fit to
    /// Rust: `error` is `"TypeError: what it says"`.
    #[track_caller]
    pub fn fails_with<T: Debug>(&self, code: &str, result: np::Result<T>, error: &str) {
        self.result(code)["error"].as_str().expect("an error");
        self.compare_error(code, result, error);
    }

    /// NumPy must fail with an `AssertionError`, and the function panic with the same message.
    #[track_caller]
    pub fn panics(&self, code: &str, function: impl FnOnce()) {
        let expected = self.result(code);
        assert_eq!(expected["error"], "AssertionError", "{code}");
        let expected = expected["message"].as_str().expect("a message").trim();
        let function = std::panic::AssertUnwindSafe(function);
        let difference = match std::panic::catch_unwind(function) {
            Ok(()) => Some(format!("no panic\n    instead of {expected}")),
            Err(message) => {
                let message = message.downcast_ref::<String>().expect("a message").trim();
                (message != expected).then(|| format!("{message}\n    instead of\n{expected}"))
            }
        };
        self.report(code, difference);
    }

    /// Both must report the same warnings, also about floating point errors. The results are not
    /// compared: this needs a call of `check` with code that is written in another way.
    #[track_caller]
    pub fn warns<T: Debug>(&self, code: &str, function: impl FnOnce() -> np::Result<T>) {
        let (result, warnings) =
            np::warnings::catch(|| np::errstate(ErrState::all(ErrMode::Warn), function));
        let actual: Vec<String> = warnings.iter().map(ToString::to_string).collect();
        let expected = &self.result(code)["warnings"];
        let difference = match result {
            Err(error) => Some(format!("{error:?}")),
            Ok(_) if Value::from(actual.clone()) == *expected => None,
            Ok(_) => Some(format!("warnings {actual:?}\n    instead of {expected}")),
        };
        self.report(code, difference);
    }

    #[track_caller]
    fn compare_error<T: Debug>(&self, code: &str, result: np::Result<T>, expected: &str) {
        let difference = match result {
            Ok(result) => Some(format!("{result:?}\n    instead of {expected}")),
            Err(error) => {
                let actual = format!("{}: {}", error.kind().name(), error.message());
                (actual.trim_end() != expected.trim_end())
                    .then(|| format!("{actual}\n    instead of {expected}"))
            }
        };
        self.report(code, difference);
    }
}

impl Drop for Test {
    fn drop(&mut self) {
        let differences = self.differences.borrow();
        if !differences.is_empty() && !std::thread::panicking() {
            let (n, text) = (differences.len(), differences.join("\n\n"));
            panic!("{n} results differ from those of NumPy:\n\n{text}\n");
        }
    }
}

/// What the Python program in the comment of an example prints.
pub fn printed(example: &str) -> String {
    let examples = expected("examples");
    let programs = examples.get(example).and_then(Value::as_object);
    let lines = programs
        .and_then(|programs| programs.values().next())
        .and_then(|output| output["prints"].as_array())
        .unwrap_or_else(|| {
            panic!("no output of NumPy for {example}.rs: run tools/expected_values.py examples")
        });
    let lines = lines.iter().filter_map(Value::as_str);
    lines.flat_map(|line| [line, "\n"]).collect()
}

/// What can be compared with a result of NumPy.
pub trait Actual {
    /// Describes a difference. `tolerance` is a multiple of the distance between two numbers of
    /// the dtype.
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String>;
}

impl<T: Actual> Actual for np::Result<T> {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        match self {
            Ok(result) => result.difference(expected, tolerance),
            Err(error) => Some(format!("{error:?}")),
        }
    }
}

impl<T: Actual> Actual for &T {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        (**self).difference(expected, tolerance)
    }
}

impl Actual for Array {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        (**self).difference(expected, tolerance)
    }
}

impl Actual for ArrayView<'_> {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        let Some(shape) = expected.get("shape") else {
            // Python functions that return a Python number.
            return match (self.ndim(), number_of(expected)) {
                (0, Some(number)) => compare_floats(self, &[json(number)], tolerance),
                (0, None) if expected.get("complex").is_some() => {
                    let data = [expected["complex"].clone()];
                    compare(self, &data, tolerance)
                        .unwrap_or_else(|error| Some(format!("{error:?}")))
                }
                _ => Some(format!("{self:?}\n    instead of {expected}")),
            };
        };
        if Value::from(self.shape()) != *shape {
            return Some(format!("shape {:?} instead of {shape}", self.shape()));
        }
        if !same_dtype(&self.dtype(), &expected["dtype"]) {
            let dtype = &expected["dtype"];
            return Some(format!("dtype {} instead of {dtype}", self.dtype()));
        }
        let data = expected["data"].as_array().expect("a list");
        compare(self, data, tolerance).unwrap_or_else(|error| Some(format!("{error:?}")))
    }
}

/// The data below the mask are not defined, and not compared. A result without dimensions can
/// also be a number in Python, or `np.ma.masked`.
impl Actual for MaskedArray {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        let mask = match np::ma::getmaskarray(self) {
            Ok(mask) => mask,
            Err(error) => return Some(format!("{error:?}")),
        };
        let is_masked = matches!(mask.any(()).and_then(|any| any.truth()), Ok(true));
        let (is_same, difference) = match expected.get("masked") {
            None => (!is_masked, self.data().difference(expected, tolerance)),
            Some(Value::Null) => (is_masked && self.ndim() == 0, None),
            Some(data) => {
                let elements = np::zeros((), self.dtype()).and_then(|zero| self.filled(zero));
                let difference = elements
                    .difference(data, tolerance)
                    .or_else(|| mask.difference(&expected["mask"], tolerance))
                    .or_else(|| fill_value_difference(self, &expected["fill_value"], tolerance));
                (true, difference)
            }
        };
        let is_same = is_same && difference.is_none();
        (!is_same).then(|| {
            let difference = difference.unwrap_or_else(|| format!("instead of {expected}"));
            format!("{self:?}\n    {difference}")
        })
    }
}

/// NumPy converts the default to the dtype of the array as soon as somebody has looked at it, which
/// also some functions do. Both are fine for an array that nobody has given a fill value.
fn fill_value_difference(array: &MaskedArray, expected: &Value, tolerance: f64) -> Option<String> {
    let fill_value = array.fill_value();
    let difference = fill_value.difference(expected, tolerance)?;
    let default = np::ma::default_fill_value(array.dtype()).ok()?;
    let bytes = |value: &Array| value.tobytes(()).ok();
    let is_default = default.dtype() == fill_value.dtype() && bytes(&default) == bytes(&fill_value);
    let converted = default.astype(array.dtype());
    match converted {
        Ok(value) if is_default && value.difference(expected, tolerance).is_none() => None,
        _ => Some(difference),
    }
}

impl Actual for Range<usize> {
    fn difference(&self, expected: &Value, _: f64) -> Option<String> {
        let slice = Value::from(vec![self.start, self.end]);
        (expected["slice"] != slice).then(|| format!("{self:?} instead of {expected}"))
    }
}

fn number_of(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(value) => Some(f64::from(u8::from(*value))),
        Value::Number(value) => value.as_f64(),
        Value::Object(value) => value.get("float").map(float),
        _ => None,
    }
}

/// Numbers and strings that are no arrays in Rust: they are Python objects, or elements.
macro_rules! numbers {
    ($($t:ty)*) => {$(
        impl Actual for $t {
            fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
                match expected.get("shape") {
                    Some(_) => np::array(*self).difference(&expected["data"][0], tolerance),
                    None => np::array(*self).difference(expected, tolerance),
                }
            }
        }
    )*};
}

numbers! { bool usize i64 f64 }

impl Actual for i32 {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        i64::from(*self).difference(expected, tolerance)
    }
}

impl Actual for isize {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        (*self as i64).difference(expected, tolerance)
    }
}

impl Actual for str {
    fn difference(&self, expected: &Value, _: f64) -> Option<String> {
        let expected = match expected.get("shape") {
            Some(_) => &expected["data"][0],
            None => expected,
        };
        (expected.as_str() != Some(self)).then(|| format!("{self:?} instead of {expected}"))
    }
}

impl Actual for &str {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        (**self).difference(expected, tolerance)
    }
}

impl Actual for String {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        (**self).difference(expected, tolerance)
    }
}

impl Actual for DType {
    fn difference(&self, expected: &Value, _: f64) -> Option<String> {
        (!same_dtype(self, &expected["type"])).then(|| format!("{self} instead of {expected}"))
    }
}

/// `None`
impl Actual for () {
    fn difference(&self, expected: &Value, _: f64) -> Option<String> {
        (!expected.is_null()).then(|| format!("nothing instead of {expected}"))
    }
}

impl<T: Actual> Actual for Option<T> {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        match self {
            None if expected.is_null() => None,
            None => Some(format!("None instead of {expected}")),
            Some(_) if expected.is_null() => Some("something instead of None".to_owned()),
            Some(value) => value.difference(expected, tolerance),
        }
    }
}

fn items(expected: &Value, len: usize) -> Result<&[Value], String> {
    match expected.get("tuple") {
        Some(Value::Array(items)) if items.len() == len => Ok(items),
        Some(Value::Array(items)) => Err(format!("{len} results instead of {}", items.len())),
        _ => Err(format!("{len} results instead of {expected}")),
    }
}

impl<T: Actual> Actual for [T] {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        let items = match items(expected, self.len()) {
            Ok(items) => items,
            Err(difference) => return Some(difference),
        };
        self.iter()
            .zip(items)
            .enumerate()
            .find_map(|(i, (actual, item))| {
                let difference = actual.difference(item, tolerance)?;
                Some(format!("result {i}: {difference}"))
            })
    }
}

/// The contents of a file.
impl Actual for Vec<u8> {
    fn difference(&self, expected: &Value, _: f64) -> Option<String> {
        let hex: String = self.iter().map(|byte| format!("{byte:02x}")).collect();
        let expected = expected["bytes"].as_str().expect("bytes");
        let text = |hex: &str| -> String {
            let bytes = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16));
            let bytes: Vec<u8> = bytes.map(|byte| byte.expect("hexadecimal")).collect();
            bytes.escape_ascii().to_string()
        };
        (hex != expected).then(|| format!("{}\n    instead of {}", text(&hex), text(expected)))
    }
}

impl<T: Actual> Actual for Vec<T> {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        self[..].difference(expected, tolerance)
    }
}

impl<T: Actual, const N: usize> Actual for [T; N] {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        self[..].difference(expected, tolerance)
    }
}

impl<A: Actual> Actual for np::Arrays<A> {
    fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
        self[..].difference(expected, tolerance)
    }
}

macro_rules! tuples {
    ($($n:literal: $($T:ident $i:tt)*;)*) => {$(
        impl<$($T: Actual),*> Actual for ($($T,)*) {
            fn difference(&self, expected: &Value, tolerance: f64) -> Option<String> {
                let items = match items(expected, $n) {
                    Ok(items) => items,
                    Err(difference) => return Some(difference),
                };
                $(if let Some(difference) = self.$i.difference(&items[$i], tolerance) {
                    return Some(format!("result {}: {difference}", $i));
                })*
                None
            }
        }
    )*};
}

tuples! {
    1: A 0;
    2: A 0 B 1;
    3: A 0 B 1 C 2;
    4: A 0 B 1 C 2 D 3;
}

// ---- The elements

type Difference = np::Result<Option<String>>;

/// Compares the elements in C order.
fn compare(a: &ArrayView<'_>, data: &[Value], tolerance: f64) -> Difference {
    let dtype = a.dtype();
    Ok(match dtype.kind() {
        Kind::Bool => list(a, &a.to_vec::<bool>()?, data, |x, y| {
            y.as_bool() == Some(*x)
        }),
        Kind::SignedInteger => list(a, &a.to_vec::<i64>()?, data, |x, y| y.as_i64() == Some(*x)),
        Kind::UnsignedInteger => list(a, &a.to_vec::<u64>()?, data, |x, y| y.as_u64() == Some(*x)),
        Kind::Datetime | Kind::Timedelta => {
            let ticks = a.astype(np::int64)?.to_vec::<i64>()?;
            list(a, &ticks, data, |x, y| y.as_i64() == Some(*x))
        }
        Kind::Float => compare_floats(a, data, tolerance),
        Kind::Complex => compare_complex(a, data, tolerance)?,
        Kind::Str => list(a, &a.to_vec::<String>()?, data, |x, y| {
            y.as_str() == Some(x)
        }),
        Kind::String => {
            let texts = (0..a.size()).map(|i| a.ravel()?.at::<String>(i).map(Some).or(Ok(None)));
            let texts = texts.collect::<np::Result<Vec<_>>>()?;
            list(a, &texts, data, |x, y| y.as_str() == x.as_deref())
        }
        Kind::Bytes => list(a, &bytes_of(a)?, data, |x, y| {
            let end = x.iter().rposition(|&byte| byte != 0).map_or(0, |i| i + 1);
            let text: String = x[..end].iter().map(|&byte| char::from(byte)).collect();
            y.as_str() == Some(&text)
        }),
        Kind::Void if dtype.fields().is_empty() => list(a, &bytes_of(a)?, data, |x, y| {
            let hex: String = x.iter().map(|byte| format!("{byte:02x}")).collect();
            y.as_str() == Some(&hex) || x.is_empty() && *y == Value::Array(Vec::new())
        }),
        Kind::Void => {
            for (i, field) in dtype.fields().iter().enumerate() {
                let part = a.field(&field.name)?;
                // The field can be a subarray, which is a list of lists.
                let levels = part.ndim() - a.ndim();
                let mut column = Vec::new();
                data.iter()
                    .for_each(|item| flatten(&item[i], levels, &mut column));
                if let Some(difference) = compare(&part, &column, tolerance)? {
                    return Ok(Some(format!("field {}: {difference}", field.name)));
                }
            }
            None
        }
        kind => panic!("cannot compare elements of the kind {kind:?}"),
    })
}

fn flatten(value: &Value, levels: usize, list: &mut Vec<Value>) {
    match value {
        Value::Array(items) if levels > 0 => items
            .iter()
            .for_each(|item| flatten(item, levels - 1, list)),
        _ => list.push(value.clone()),
    }
}

/// The bytes of each element.
fn bytes_of(a: &ArrayView<'_>) -> np::Result<Vec<Vec<u8>>> {
    if a.itemsize() == 0 {
        return Ok(vec![Vec::new(); a.size()]);
    }
    let bytes = a.flatten()?.view_as(np::uint8)?.to_vec::<u8>()?;
    Ok(bytes.chunks(a.itemsize()).map(<[u8]>::to_vec).collect())
}

/// Describes the first pair that is not equal.
fn list<T: Debug>(
    a: &ArrayView<'_>,
    actual: &[T],
    expected: &[Value],
    equal: impl Fn(&T, &Value) -> bool,
) -> Option<String> {
    let pairs = || actual.iter().zip(expected).enumerate();
    let count = pairs().filter(|(_, (x, y))| !equal(x, y)).count();
    let (i, (x, y)) = pairs().find(|(_, (x, y))| !equal(x, y))?;
    let mut index = Vec::new();
    let mut rest = i;
    for &dim in a.shape().iter().rev() {
        index.insert(0, rest % dim);
        rest /= dim;
    }
    Some(format!(
        "element {index:?}: {x:?} instead of {y} ({count} of {} are different)",
        a.size()
    ))
}

fn float(value: &Value) -> f64 {
    match value {
        Value::String(text) => match text.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            _ => panic!("{text:?} is no number"),
        },
        _ => value.as_f64().expect("a number"),
    }
}

/// The opposite of [`float`].
fn json(x: f64) -> Value {
    match x {
        _ if x.is_nan() => "nan".into(),
        f64::INFINITY => "inf".into(),
        f64::NEG_INFINITY => "-inf".into(),
        _ => x.into(),
    }
}

fn epsilon(a: &ArrayView<'_>) -> f64 {
    match (a.itemsize(), a.dtype().kind()) {
        (2, Kind::Float) => f64::powi(2.0, -10),
        (4, Kind::Float) | (8, Kind::Complex) => f64::from(f32::EPSILON),
        _ => f64::EPSILON,
    }
}

fn is_close(x: f64, y: f64, limit: f64) -> bool {
    x == y || x.is_nan() && y.is_nan() || (x - y).abs() <= limit
}

fn largest(numbers: impl Iterator<Item = f64>) -> f64 {
    let finite = numbers.filter(|x| x.is_finite());
    finite.fold(0.0, |largest, x| f64::max(largest, x.abs()))
}

fn compare_floats(a: &ArrayView<'_>, data: &[Value], tolerance: f64) -> Option<String> {
    let actual = match a.astype(np::float64).and_then(|a| a.to_vec::<f64>()) {
        Ok(actual) => actual,
        Err(error) => return Some(format!("{error:?}")),
    };
    let limit = tolerance * epsilon(a) * largest(data.iter().map(float));
    list(a, &actual, data, |x, y| is_close(*x, float(y), limit))
}

fn compare_complex(a: &ArrayView<'_>, data: &[Value], tolerance: f64) -> Difference {
    let parts = data
        .iter()
        .flat_map(|item| [float(&item[0]), float(&item[1])]);
    let limit = tolerance * epsilon(a) * largest(parts);
    Ok(list(a, &a.to_vec::<complex128>()?, data, |x, y| {
        is_close(x.re, float(&y[0]), limit) && is_close(x.im, float(&y[1]), limit)
    }))
}

// ---- Dtypes and arrays from JSON

fn same_dtype(dtype: &DType, expected: &Value) -> bool {
    match expected {
        Value::String(text) => np::dtype(text).is_ok_and(|expected| *dtype == expected),
        Value::Array(items) => {
            // Fields without a name are the gaps between the others.
            let mut offset = 0;
            let mut fields = dtype.fields().into_iter();
            let all = items.iter().all(|item| {
                let expected = field_dtype(item).expect("a valid dtype");
                let begin = offset;
                offset += expected.itemsize();
                // A name can be a pair of the title and the name.
                let (title, name) = match &item[0] {
                    Value::Array(pair) => (pair[0].as_str(), &pair[1]),
                    name => (None, name),
                };
                name == ""
                    || fields.next().is_some_and(|field| {
                        *name == field.name.as_str()
                            && title == field.title.as_deref()
                            && field.offset == begin
                            && field.dtype == expected
                    })
            });
            all && fields.next().is_none() && offset == dtype.itemsize()
        }
        _ => false,
    }
}

/// The dtype of an item of a list like `[["x", "<f8"], ["y", "<i4", [2]]]`.
fn field_dtype(item: &Value) -> np::Result<DType> {
    let base = dtype_from(&item[1])?;
    match item.get(2) {
        None => Ok(base),
        Some(shape) => {
            let shape = shape.as_array().expect("a shape");
            let shape: Vec<i64> = shape.iter().filter_map(Value::as_i64).collect();
            DType::subarray(base, shape)
        }
    }
}

fn dtype_from(expected: &Value) -> np::Result<DType> {
    match expected {
        Value::Array(_) => np::lib::format::descr_to_dtype(&literal(expected)),
        _ => np::dtype(expected.as_str().expect("a dtype")),
    }
}

/// The list of fields of a dtype as a literal of Python.
fn literal(value: &Value) -> String {
    let item = |item: &Value| {
        let name = match &item[0] {
            Value::Array(pair) => format!("({}, {})", pair[0], pair[1]),
            name => name.to_string(),
        };
        let dtype = literal(&item[1]);
        match item.get(2).and_then(Value::as_array) {
            None => format!("({name}, {dtype}), "),
            Some(shape) => {
                let shape: String = shape.iter().map(|n| format!("{n}, ")).collect();
                format!("({name}, {dtype}, ({shape})), ")
            }
        }
    };
    match value {
        Value::Array(items) => format!("[{}]", items.iter().map(item).collect::<String>()),
        _ => value.to_string(),
    }
}

fn array_from(expected: &Value) -> np::Result<Array> {
    let Some(shape) = expected.get("shape").and_then(Value::as_array) else {
        let number = number_of(expected).expect("an array or a number");
        return match expected {
            Value::Object(_) => Ok(np::array(number)),
            Value::Bool(value) => np::full((), *value, ()),
            _ => Ok(np::array(number as i64)),
        };
    };
    let shape: Vec<i64> = shape.iter().filter_map(Value::as_i64).collect();
    let data = expected["data"].as_array().expect("a list");
    let elements = elements_from(data, &dtype_from(&expected["dtype"])?)?;
    Ok(elements.reshape(shape)?.into_owned())
}

/// An array with one dimension.
fn elements_from(data: &[Value], dtype: &DType) -> np::Result<Array> {
    fn collect<T>(data: &[Value], f: impl Fn(&Value) -> Option<T>) -> Vec<T> {
        let items = data
            .iter()
            .map(|x| f(x).unwrap_or_else(|| panic!("a wrong element: {x}")));
        items.collect()
    }
    let text = |x: &Value| x.as_str().map(str::to_owned);
    match dtype.kind() {
        Kind::Bool => np::array(collect(data, Value::as_bool)).astype(dtype),
        Kind::UnsignedInteger => np::array(collect(data, Value::as_u64)).astype(dtype),
        Kind::SignedInteger | Kind::Datetime | Kind::Timedelta => {
            np::array(collect(data, Value::as_i64)).astype(dtype)
        }
        Kind::Float => np::array(collect(data, |x| Some(float(x)))).astype(dtype),
        Kind::Complex => {
            let number = |x: &Value| Some(complex128::new(float(&x[0]), float(&x[1])));
            np::array(collect(data, number)).astype(dtype)
        }
        Kind::Str | Kind::String => np::array(collect(data, text)).astype(dtype),
        Kind::Bytes | Kind::Void if dtype.fields().is_empty() => {
            let mut bytes = Vec::new();
            for item in collect(data, text) {
                let start = bytes.len();
                match dtype.kind() {
                    Kind::Bytes => bytes.extend(item.chars().map(|char| char as u8)),
                    _ => bytes.extend((0..item.len() / 2).map(|i| {
                        u8::from_str_radix(&item[2 * i..2 * i + 2], 16).expect("hexadecimal")
                    })),
                }
                bytes.resize(start + dtype.itemsize(), 0);
            }
            match dtype.itemsize() {
                0 => np::zeros(data.len(), dtype),
                _ => Ok(np::array(bytes).view_as(dtype)?.into_owned()),
            }
        }
        Kind::Void => {
            let mut a = np::zeros(data.len(), dtype)?;
            for (i, field) in dtype.fields().iter().enumerate() {
                let mut part = a.field_mut(&field.name)?;
                let (shape, base) = (part.shape().to_vec(), part.dtype());
                let mut column: Vec<Value> = data.iter().map(|item| item[i].clone()).collect();
                if shape.len() > 1 {
                    let nested = std::mem::take(&mut column);
                    let levels = shape.len() - 1;
                    nested
                        .iter()
                        .for_each(|item| flatten(item, levels, &mut column));
                }
                part.assign(elements_from(&column, &base)?.reshape(shape)?)?;
            }
            Ok(a)
        }
        kind => panic!("cannot make elements of the kind {kind:?}"),
    }
}

/// The harness itself: what it calls equal, and what not.
#[test]
fn differences_are_found() {
    let array = |dtype: &str, shape: &[usize], data: Value| serde_json::json!({ "dtype": dtype, "shape": shape, "data": data });
    let a = np::array([[1.5, 2.5]]);
    let equal = array("<f8", &[1, 2], serde_json::json!([1.5, 2.5]));
    assert_eq!(a.difference(&equal, 1.0), None);
    for (dtype, shape, data) in [
        ("<f4", &[1, 2][..], serde_json::json!([1.5, 2.5])),
        ("<f8", &[2], serde_json::json!([1.5, 2.5])),
        ("<f8", &[1, 2], serde_json::json!([1.5, 2.50001])),
        ("<f8", &[1, 2], serde_json::json!(["nan", 2.5])),
    ] {
        assert!(
            a.difference(&array(dtype, shape, data), 1.0).is_some(),
            "{dtype} {shape:?}"
        );
    }
    let error: np::Result<Array> = Err(Error::new(np::ErrorKind::Value, "message"));
    assert!(error.difference(&equal, 1.0).is_some());
    assert!((a.copy(), a.copy()).difference(&equal, 1.0).is_some());
}
