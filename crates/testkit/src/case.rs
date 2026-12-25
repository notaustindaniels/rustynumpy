//! One recorded call and typed access to its arguments.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::str::FromStr;

use num_bigint::BigInt;
use rustynumpy_core::{Axis, Casting, DType, NdArray, Order, c128};
use serde_json::Value as Json;

use crate::adapt;
use crate::compare::show;
use crate::decode::Memory;
use crate::value::Value;

/// A recorded call: name, arguments and (not visible here) the outcome.
///
/// Arguments that share memory in NumPy share it here too, however often they are
/// decoded. Every argument has to be looked at by the test; one that is not is
/// reported, because the port may be ignoring it.
pub struct Case {
    pub(crate) topic: String,
    pub(crate) index: usize,
    pub(crate) record: Json,
    pub(crate) memory: Memory,
    used: RefCell<BTreeSet<String>>,
}

/// An argument on its way to a typed value. All getters panic with a description of the
/// argument if it is something else; the panic makes the case fail, not the whole test.
#[derive(Clone)]
pub struct Arg<'a> {
    case: &'a Case,
    path: String,
    json: &'a Json,
}

/// An operand as ufuncs see it: Python numbers are "weak" and do not force their dtype
/// on arrays.
#[derive(Clone, Debug)]
pub enum Operand {
    Array(NdArray),
    Bool(bool),
    Int(BigInt),
    Float(f64),
    Complex(c128),
}

/// One entry of an index expression `a[...]`.
#[derive(Clone, Debug)]
pub enum IndexItem {
    Int(isize),
    Slice {
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    },
    Ellipsis,
    NewAxis,
    Bool(bool),
    /// Integer or boolean array; index lists are converted to arrays.
    Array(NdArray),
    /// Field name.
    Field(String),
    /// Several field names.
    Fields(Vec<String>),
}

impl Case {
    pub(crate) fn new(topic: &str, index: usize, record: Json) -> Case {
        let blocks = record.get("bufs").and_then(Json::as_array).map_or(&[][..], |v| &v[..]);
        let memory = Memory::new(blocks);
        Case { topic: topic.to_owned(), index, memory, used: RefCell::default(), record }
    }

    /// The same case with its arguments untouched.
    pub(crate) fn fresh(&self) -> Case {
        Case::new(&self.topic, self.index, self.record.clone())
    }

    /// Name of the operation.
    pub fn op(&self) -> &str {
        self.record["op"].as_str().expect("a record has an op")
    }

    /// Position in the golden file, for `GOLDEN_CASE=<number>`.
    pub fn index(&self) -> usize {
        self.index
    }

    pub(crate) fn args_json(&self) -> &[Json] {
        self.record["args"].as_array().expect("a record has args")
    }

    pub(crate) fn kwargs_json(&self) -> impl Iterator<Item = (&String, &Json)> {
        self.record.get("kw").and_then(Json::as_object).into_iter().flatten()
    }

    /// Number of positional arguments.
    pub fn num_args(&self) -> usize {
        self.args_json().len()
    }

    /// Positional argument `i`.
    pub fn arg(&self, i: usize) -> Arg<'_> {
        self.opt_arg(i).unwrap_or_else(|| {
            panic!("the test asks for argument {i}, but only {} were recorded", self.num_args())
        })
    }

    /// Positional argument `i`, if there are that many.
    pub fn opt_arg(&self, i: usize) -> Option<Arg<'_>> {
        let json = self.args_json().get(i)?;
        self.used.borrow_mut().insert(i.to_string());
        Some(Arg { case: self, path: i.to_string(), json })
    }

    /// All positional arguments.
    pub fn args(&self) -> Vec<Arg<'_>> {
        (0..self.num_args()).map(|i| self.arg(i)).collect()
    }

    /// Keyword argument `name`, if it was given.
    pub fn opt_kwarg(&self, name: &str) -> Option<Arg<'_>> {
        let json = self.record.get("kw")?.get(name)?;
        self.used.borrow_mut().insert(name.to_owned());
        Some(Arg { case: self, path: name.to_owned(), json })
    }

    /// Keyword argument `name`; panics if it was not given.
    pub fn kwarg(&self, name: &str) -> Arg<'_> {
        self.opt_kwarg(name)
            .unwrap_or_else(|| panic!("the test needs the keyword argument {name:?}"))
    }

    /// Keyword argument `name` read with `get`, or `default` if it was not given:
    /// `case.kwarg_or("axis", Axis::None, Arg::axis)`.
    pub fn kwarg_or<'a, T>(&'a self, name: &str, default: T, get: impl FnOnce(Arg<'a>) -> T) -> T {
        self.opt_kwarg(name).map_or(default, get)
    }

    /// Positional argument `i` read with `get`, or `default` if there are fewer.
    pub fn arg_or<'a, T>(&'a self, i: usize, default: T, get: impl FnOnce(Arg<'a>) -> T) -> T {
        self.opt_arg(i).map_or(default, get)
    }

    /// Was keyword argument `name` given?
    pub fn has_kwarg(&self, name: &str) -> bool {
        self.opt_kwarg(name).is_some()
    }

    /// Names of the keyword arguments. This does not count as looking at them.
    pub fn kwarg_names(&self) -> Vec<&str> {
        self.kwargs_json().map(|(k, _)| k.as_str()).collect()
    }

    /// Declare that the test does not pass on argument `name` (a keyword or a position),
    /// and why that is right.
    pub fn ignore_arg(&self, name: &str, reason: &str) {
        assert!(!reason.trim().is_empty(), "ignoring argument {name} needs a reason");
        self.used.borrow_mut().insert(name.to_owned());
    }

    /// Arguments the test never looked at.
    pub(crate) fn unused(&self) -> Vec<String> {
        let used = self.used.borrow();
        let positions = (0..self.num_args()).map(|i| i.to_string());
        let names = self.kwargs_json().map(|(k, _)| k.clone());
        positions.chain(names).filter(|n| !used.contains(n)).collect()
    }
}

impl<'a> Arg<'a> {
    #[track_caller]
    fn fail(&self, expected: &str) -> ! {
        let found = match self.case.fresh().memory.value(self.json) {
            Ok(v) => show(&v, 6),
            Err(e) => e,
        };
        panic!("argument {}: expected {expected}, found {found}", self.path)
    }

    #[track_caller]
    fn need<T>(&self, value: Option<T>, expected: &str) -> T {
        value.unwrap_or_else(|| self.fail(expected))
    }

    /// The argument as it is.
    #[track_caller]
    pub fn value(&self) -> Value {
        self.case.memory.value(self.json).unwrap_or_else(|e| panic!("argument {}: {e}", self.path))
    }

    /// Python name of the argument's type, `"array"` for arrays.
    pub fn type_name(&self) -> &'static str {
        self.value().type_name()
    }

    pub fn is_none(&self) -> bool {
        self.json.is_null()
    }
    /// Is it NumPy's "not given" marker?
    pub fn is_no_value(&self) -> bool {
        self.json.get("k").is_some_and(|k| k == "novalue")
    }
    pub fn is_array(&self) -> bool {
        self.json.get("a").is_some_and(|a| a.get("scalar").is_none())
    }
    /// Is it a NumPy scalar such as `np.float32(1)`?
    pub fn is_numpy_scalar(&self) -> bool {
        self.json.get("a").is_some_and(|a| a.get("scalar").is_some())
    }

    /// `None` for `None`, else what `get` makes of it: `arg.opt(Arg::isize)`.
    pub fn opt<T>(self, get: impl FnOnce(Arg<'a>) -> T) -> Option<T> {
        if self.is_none() { None } else { Some(get(self)) }
    }

    // Arrays -------------------------------------------------------------------

    /// Array, or NumPy scalar as a 0-d array. Shares memory with the other arguments as
    /// recorded.
    #[track_caller]
    pub fn array(self) -> NdArray {
        match self.value() {
            Value::Array(a) | Value::NpScalar(a) => a,
            _ => self.fail("an array"),
        }
    }

    /// Array or `None`, for `out=` and `where=`.
    #[track_caller]
    pub fn opt_array(self) -> Option<NdArray> {
        self.opt(Arg::array)
    }

    /// Tuple or list of arrays.
    #[track_caller]
    pub fn arrays(self) -> Vec<NdArray> {
        self.items().into_iter().map(Arg::array).collect()
    }

    /// Whatever `np.asarray` accepts among the values a golden file can hold: arrays,
    /// numbers, strings, and nested lists and tuples of numbers.
    #[track_caller]
    pub fn array_like(self) -> NdArray {
        match self.value() {
            Value::Array(a) | Value::NpScalar(a) => a,
            v @ (Value::List(_) | Value::Tuple(_)) => {
                self.need(nested_to_array(&v), "nested lists of numbers of equal length")
            }
            v => self.need(adapt::value_to_array(&v), "an array, a number or a string"),
        }
    }

    /// Array or weak scalar.
    #[track_caller]
    pub fn operand(self) -> Operand {
        match self.value() {
            Value::Array(a) | Value::NpScalar(a) => Operand::Array(a),
            Value::Bool(v) => Operand::Bool(v),
            Value::Int(v) => Operand::Int(v),
            Value::Float(v) => Operand::Float(v),
            Value::Complex(v) => Operand::Complex(v),
            _ => self.fail("an array or a number"),
        }
    }

    /// An index expression, as the list of its entries.
    #[track_caller]
    pub fn index(self) -> Vec<IndexItem> {
        match self.value() {
            Value::Tuple(items) => {
                items.iter().map(|v| self.need(index_item(v), "a valid index")).collect()
            }
            v => vec![self.need(index_item(&v), "a valid index")],
        }
    }

    // Numbers ------------------------------------------------------------------

    #[track_caller]
    pub fn bool(self) -> bool {
        match self.value() {
            Value::Bool(v) => v,
            Value::NpScalar(a) if a.dtype() == &DType::BOOL => a.get(&[]).unwrap(),
            _ => self.fail("a bool"),
        }
    }

    /// Integer of any size. Bools count as 0 and 1, NumPy integers as their value.
    #[track_caller]
    pub fn bigint(self) -> BigInt {
        let value = self.value();
        self.need(to_int(&value), "an int")
    }

    #[track_caller]
    fn int<T: TryFrom<BigInt>>(self, expected: &str) -> T {
        let value = to_int(&self.value()).and_then(|v| T::try_from(v).ok());
        self.need(value, expected)
    }
    #[track_caller]
    pub fn isize(self) -> isize {
        self.int("an int that fits in isize")
    }
    #[track_caller]
    pub fn usize(self) -> usize {
        self.int("a non-negative int")
    }
    #[track_caller]
    pub fn i64(self) -> i64 {
        self.int("an int that fits in i64")
    }
    #[track_caller]
    pub fn u64(self) -> u64 {
        self.int("an int that fits in u64")
    }
    #[track_caller]
    pub fn i32(self) -> i32 {
        self.int("an int that fits in i32")
    }
    /// Int or `None`.
    #[track_caller]
    pub fn opt_isize(self) -> Option<isize> {
        self.opt(Arg::isize)
    }
    /// Non-negative int or `None`.
    #[track_caller]
    pub fn opt_usize(self) -> Option<usize> {
        self.opt(Arg::usize)
    }

    /// Real number: float, int, bool or a real NumPy scalar.
    #[track_caller]
    pub fn f64(self) -> f64 {
        let value = match self.value() {
            Value::Float(v) => Some(v),
            Value::NpScalar(a) if a.dtype().num().is_float() => a.get(&[]).ok(),
            // Rust's conversion from decimal text rounds correctly, like `float(int)`.
            v => to_int(&v).and_then(|v| v.to_string().parse().ok()),
        };
        self.need(value, "a real number")
    }
    /// Real number or `None`.
    #[track_caller]
    pub fn opt_f64(self) -> Option<f64> {
        self.opt(Arg::f64)
    }

    /// Any number.
    #[track_caller]
    pub fn c128(self) -> c128 {
        match self.value() {
            Value::Complex(v) => v,
            Value::NpScalar(a) if a.dtype().num().is_complex() => a.get(&[]).unwrap(),
            _ => c128::new(self.f64(), 0.0),
        }
    }

    // Text ---------------------------------------------------------------------

    /// String; panics if it contains surrogates.
    #[track_caller]
    pub fn str(self) -> String {
        let text = match self.value() {
            Value::Str(s) => s.iter().map(|&c| char::from_u32(c)).collect(),
            _ => None,
        };
        self.need(text, "a string of valid Unicode")
    }
    /// String or `None`.
    #[track_caller]
    pub fn opt_str(self) -> Option<String> {
        self.opt(Arg::str)
    }
    /// Any string, as code points.
    #[track_caller]
    pub fn code_points(self) -> Vec<u32> {
        match self.value() {
            Value::Str(s) => s,
            _ => self.fail("a string"),
        }
    }
    #[track_caller]
    pub fn bytes(self) -> Vec<u8> {
        match self.value() {
            Value::Bytes(b) => b,
            _ => self.fail("bytes"),
        }
    }

    // Containers ---------------------------------------------------------------

    /// Entries of a tuple, list or namedtuple.
    #[track_caller]
    pub fn items(self) -> Vec<Arg<'a>> {
        let items = self.json.as_array().or_else(|| self.json.get("t")?.as_array());
        let items = self.need(items, "a tuple or a list");
        let arg = |(i, json)| Arg { case: self.case, path: format!("{}[{i}]", self.path), json };
        items.iter().enumerate().map(arg).collect()
    }

    /// Entries of a dict with string keys, in order.
    #[track_caller]
    pub fn entries(self) -> Vec<(String, Arg<'a>)> {
        let items = self.json.get("m").and_then(Json::as_array);
        let items = self.need(items, "a dict");
        let entry = |kv: &'a Json| {
            let key = self.need(kv[0].as_str(), "a dict with string keys").to_owned();
            let path = format!("{}[{key:?}]", self.path);
            (key, Arg { case: self.case, path, json: &kv[1] })
        };
        items.iter().map(entry).collect()
    }

    /// `(start, stop, step)` of a slice.
    #[track_caller]
    pub fn slice(self) -> (Option<isize>, Option<isize>, Option<isize>) {
        let value = self.value();
        match index_item(&value) {
            Some(IndexItem::Slice { start, stop, step }) => (start, stop, step),
            _ => self.fail("a slice"),
        }
    }

    // NumPy's argument types ---------------------------------------------------

    /// A shape: int or sequence of ints.
    #[track_caller]
    pub fn shape(self) -> Vec<usize> {
        if self.is_sequence() {
            return self.items().into_iter().map(Arg::usize).collect();
        }
        vec![self.usize()]
    }

    /// Int or sequence of ints that may be negative, for `reshape`, `repeats`, `kth`...
    #[track_caller]
    pub fn isizes(self) -> Vec<isize> {
        if self.is_sequence() {
            return self.items().into_iter().map(Arg::isize).collect();
        }
        vec![self.isize()]
    }

    fn is_sequence(&self) -> bool {
        self.json.is_array() || self.json.get("t").is_some()
    }

    /// `axis=`: `None`, an int or a tuple of ints.
    #[track_caller]
    pub fn axis(self) -> Axis {
        if self.is_none() {
            Axis::None
        } else if self.is_sequence() {
            Axis::from(self.isizes())
        } else {
            Axis::One(self.isize())
        }
    }

    /// A dtype, given as dtype, scalar type (`np.float32`, `float`) or simple string
    /// (`"f8"`, `">i2"`, `"int64"`).
    #[track_caller]
    pub fn dtype(self) -> DType {
        let dtype = match self.value() {
            Value::DType(d) => Some(d),
            Value::Type { char: Some(c), .. } => {
                rustynumpy_core::TypeNum::from_char(c).map(DType::builtin)
            }
            Value::Str(_) => adapt::dtype_from_text(&self.clone().str()),
            _ => None,
        };
        self.need(dtype, "a dtype (pass np.dtype(...) in the generator)")
    }
    /// A dtype or `None`.
    #[track_caller]
    pub fn opt_dtype(self) -> Option<DType> {
        self.opt(Arg::dtype)
    }

    /// `casting=`
    #[track_caller]
    pub fn casting(self) -> Casting {
        let value = Casting::from_str(&self.clone().str()).ok();
        self.need(value, "a casting rule")
    }
    /// `order=`
    #[track_caller]
    pub fn order(self) -> Order {
        let value = Order::from_str(&self.clone().str()).ok();
        self.need(value, "a memory order")
    }
    /// `order=` or `None`.
    #[track_caller]
    pub fn opt_order(self) -> Option<Order> {
        self.opt(Arg::order)
    }
}

fn to_int(value: &Value) -> Option<BigInt> {
    match value {
        Value::Int(v) => Some(v.clone()),
        Value::Bool(v) => Some((*v as i64).into()),
        Value::NpScalar(a) => {
            let num = a.dtype().num();
            if num.is_unsigned() {
                a.get::<u64>(&[]).ok().map(BigInt::from)
            } else if num.is_signed() || num.is_bool() {
                a.get::<i64>(&[]).ok().map(BigInt::from)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn index_item(value: &Value) -> Option<IndexItem> {
    let bound = |v: &Value| match v {
        Value::None => Some(None),
        v => to_int(v).and_then(|v| isize::try_from(v).ok()).map(Some),
    };
    Some(match value {
        Value::None => IndexItem::NewAxis,
        Value::Ellipsis => IndexItem::Ellipsis,
        Value::Bool(b) => IndexItem::Bool(*b),
        Value::Int(v) => IndexItem::Int(isize::try_from(v).ok()?),
        Value::Slice(s) => {
            IndexItem::Slice { start: bound(&s[0])?, stop: bound(&s[1])?, step: bound(&s[2])? }
        }
        Value::Array(a) | Value::NpScalar(a) => IndexItem::Array(a.clone()),
        Value::Str(_) => IndexItem::Field(to_text(value)?),
        Value::List(items) if !items.is_empty() && items.iter().all(|v| to_text(v).is_some()) => {
            IndexItem::Fields(items.iter().filter_map(to_text).collect())
        }
        Value::List(items) => IndexItem::Array(if items.is_empty() {
            // NumPy treats an empty index list as integers, not as floats.
            NdArray::zeros(0, DType::INTP).ok()?
        } else {
            nested_to_array(value)?
        }),
        _ => return None,
    })
}

fn to_text(value: &Value) -> Option<String> {
    match value {
        Value::Str(s) => s.iter().map(|&c| char::from_u32(c)).collect(),
        _ => None,
    }
}

/// `np.asarray` for nested sequences of Python numbers.
fn nested_to_array(value: &Value) -> Option<NdArray> {
    fn walk<'v>(
        value: &'v Value,
        depth: usize,
        shape: &mut Vec<usize>,
        out: &mut Vec<&'v Value>,
    ) -> Option<()> {
        let (Value::List(items) | Value::Tuple(items)) = value else {
            // A number is only allowed below the innermost sequence.
            out.push(value);
            return (depth == shape.len()).then_some(());
        };
        if depth == shape.len() {
            if !out.is_empty() {
                return None;
            }
            shape.push(items.len());
        }
        if shape[depth] != items.len() {
            return None;
        }
        items.iter().try_for_each(|v| walk(v, depth + 1, shape, out))
    }
    let (mut shape, mut flat) = (Vec::new(), Vec::new());
    walk(value, 0, &mut shape, &mut flat)?;
    let all = |test: fn(&Value) -> bool| flat.iter().all(|v| test(v));
    let array = if flat.is_empty() {
        NdArray::zeros(shape, DType::F64)
    } else if all(|v| matches!(v, Value::Bool(_))) {
        let v = flat.iter().map(|v| matches!(v, Value::Bool(true))).collect();
        NdArray::from_shape_vec(shape, v)
    } else if all(|v| matches!(v, Value::Bool(_) | Value::Int(_))) {
        let v: Vec<BigInt> = flat.iter().map(|v| to_int(v)).collect::<Option<_>>()?;
        match v.iter().map(i64::try_from).collect::<Result<Vec<_>, _>>() {
            Ok(v) => NdArray::from_shape_vec(shape, v),
            Err(_) => {
                let v = v.iter().map(u64::try_from).collect::<Result<Vec<_>, _>>().ok()?;
                NdArray::from_shape_vec(shape, v)
            }
        }
    } else {
        let number = |v: &&Value| match v {
            Value::Float(v) => Some(c128::new(*v, 0.0)),
            Value::Complex(v) => Some(*v),
            v => to_int(v)?.to_string().parse().ok().map(|re| c128::new(re, 0.0)),
        };
        let v: Vec<c128> = flat.iter().map(number).collect::<Option<_>>()?;
        if all(|v| !matches!(v, Value::Complex(_))) {
            NdArray::from_shape_vec(shape, v.iter().map(|v| v.re).collect::<Vec<f64>>())
        } else {
            NdArray::from_shape_vec(shape, v)
        }
    };
    array.ok()
}
