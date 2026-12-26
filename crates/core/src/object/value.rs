//! Objects for programs without Python: small dynamically typed values that follow
//! CPython 3.13 (`Objects/longobject.c`, `floatobject.c`, `complexobject.c`, `object.c`, ...).
//!
//! What they cannot do: there are no dictionaries, sets, slices or classes, and therefore no
//! formats like `%(name)s`; texts and bytes have only the methods `split`, `rsplit` and `join`.
//! Values have no identity: Python takes a NaN in two tuples for equal if it is one object.

mod arrays;
mod compare;
mod convert;
mod methods;
mod number;
mod ops;
mod text;
mod times;

use std::borrow::Cow;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, runtime};
use crate::array::NdArray;
use crate::create::Nested;
use crate::datetime::calendar::{DateTimeFields, TimeDeltaFields};
use crate::dtype::{DType, DTypeClass, Metadata};
use crate::element::c128;
use crate::error::Result;
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::scalar::Scalar;
use crate::strings::vstring;

/// The objects of the default runtime. They follow the semantics of the Python types of the
/// same name.
///
/// Values are immutable, except that an [`Array`](Value::Array) shares its memory.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Value {
    None,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Complex(c128),
    Str(String),
    /// A `str` with lone surrogates, as code points. [`Value::text`] chooses between this
    /// and [`Str`](Value::Str).
    WideStr(Vec<u32>),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    /// A `datetime.date`; the time is not used.
    Date(DateTimeFields),
    /// A `datetime.datetime` without time zone.
    DateTime(DateTimeFields),
    /// A `datetime.timedelta`.
    TimeDelta(TimeDeltaFields),
    /// A NumPy scalar, for example a `longdouble` or a `datetime64` in nanoseconds.
    Scalar(Scalar),
    /// A `numpy.dtype`.
    DType(DType),
    /// An `ndarray`. Clones share the elements, like references to one Python array.
    Array(NdArray),
}

/// Equal like Python objects with `==`, but NaN is equal to itself, and arrays are equal if
/// they are the same array. Values that cannot be compared are different.
impl PartialEq for Value {
    fn eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Float(x), Value::Float(y)) => x == y || (x.is_nan() && y.is_nan()),
            (Value::Array(x), Value::Array(y)) => arrays::is_same(x, y),
            (Value::Tuple(x), Value::Tuple(y)) | (Value::List(x), Value::List(y)) => x == y,
            _ => compare::equal(self, other).unwrap_or(false),
        }
    }
}

impl Value {
    /// The value behind an object of the default runtime.
    ///
    /// # Safety
    /// `o` must have been created by [`ValueRuntime`].
    pub unsafe fn from_ref(o: &ObjectRef) -> &Value {
        if o.as_raw().is_null() { &Value::None } else { unsafe { &*(o.as_raw() as *const Value) } }
    }

    /// A `str` from code points.
    pub fn text(code_points: &[u32]) -> Value {
        match code_points.iter().map(|&c| char::from_u32(c)).collect() {
            Some(text) => Value::Str(text),
            None => Value::WideStr(code_points.to_vec()),
        }
    }

    /// `type(value).__name__`, with the module for types outside of Python's `builtins`, as
    /// error messages show it.
    pub fn type_name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Complex(_) => "complex",
            Value::Str(_) | Value::WideStr(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
            Value::Date(_) => "datetime.date",
            Value::DateTime(_) => "datetime.datetime",
            Value::TimeDelta(_) => "datetime.timedelta",
            Value::Scalar(v) => arrays::scalar_type_name(v),
            Value::DType(v) => match v.class() {
                DTypeClass::Concrete(num) => {
                    return format!("numpy.dtypes.{}", num.class_name()).into();
                }
                DTypeClass::User(class) => return class.get().class_name().to_owned().into(),
                _ => "numpy.dtype",
            },
            Value::Array(_) => "numpy.ndarray",
        })
    }

    /// The value of a Python number; a `bool` is an `int`.
    fn number(&self) -> Option<WeakScalar> {
        Some(match self {
            Value::Bool(v) => WeakScalar::Int((*v as i64).into()),
            Value::Int(v) => WeakScalar::Int(v.clone()),
            Value::Float(v) => WeakScalar::Float(*v),
            Value::Complex(v) => WeakScalar::Complex(*v),
            _ => return None,
        })
    }

    /// Is this a number that is not complex?
    fn is_real(&self) -> bool {
        matches!(self, Value::Bool(_) | Value::Int(_) | Value::Float(_))
    }

    /// The code points of a `str`.
    fn code_points(&self) -> Option<Vec<u32>> {
        match self {
            Value::Str(v) => Some(v.chars().map(u32::from).collect()),
            Value::WideStr(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// The elements of a list or tuple.
    fn items(&self) -> Option<&[Value]> {
        match self {
            Value::Tuple(v) | Value::List(v) => Some(v),
            _ => None,
        }
    }

    fn is_dtype(&self) -> bool {
        matches!(self, Value::DType(_))
    }

    /// `str` or `bytes`
    fn is_text(&self) -> bool {
        matches!(self, Value::Str(_) | Value::WideStr(_) | Value::Bytes(_))
    }

    /// `np.str_` and `np.bytes_` have the operators of the Python types they are derived from.
    fn without_text_type(&self) -> Cow<'_, Value> {
        match self {
            Value::Scalar(Scalar::Str(v)) => Cow::Owned(Value::text(v)),
            Value::Scalar(Scalar::Bytes(v)) => Cow::Owned(Value::Bytes(v.clone())),
            v => Cow::Borrowed(v),
        }
    }

    /// Is this an array or a scalar of NumPy?
    fn is_numpy(&self) -> bool {
        matches!(self, Value::Scalar(_) | Value::Array(_))
    }
}

impl From<WeakScalar> for Value {
    fn from(v: WeakScalar) -> Value {
        match v {
            WeakScalar::Int(v) => Value::Int(v),
            WeakScalar::Float(v) => Value::Float(v),
            WeakScalar::Complex(v) => Value::Complex(v),
        }
    }
}

impl From<Value> for ObjectRef {
    /// Box a value.
    ///
    /// # Panics
    /// If the objects of the active runtime are [not values](ObjectRuntime::has_values).
    fn from(v: Value) -> ObjectRef {
        check_runtime();
        match v {
            Value::None => ObjectRef::NONE,
            // A value may hold arrays, which stay in one thread like the reference.
            #[allow(clippy::arc_with_non_send_sync)]
            v => unsafe { ObjectRef::from_owned(Arc::into_raw(Arc::new(v)) as RawObject) },
        }
    }
}

/// A value that dtypes can hold, which are shared between threads: the missing-value object of
/// a `StringDType` in programs without Python.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub enum Constant {
    None,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Complex(c128),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Constant>),
}

impl From<Constant> for Value {
    fn from(v: Constant) -> Value {
        match v {
            Constant::None => Value::None,
            Constant::Bool(v) => Value::Bool(v),
            Constant::Int(v) => Value::Int(v),
            Constant::Float(v) => Value::Float(v),
            Constant::Complex(v) => Value::Complex(v),
            Constant::Str(v) => Value::Str(v),
            Constant::Bytes(v) => Value::Bytes(v),
            Constant::Tuple(v) => Value::Tuple(v.into_iter().map(Value::from).collect()),
        }
    }
}

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Python's default limit is 1000 calls.
const MAX_DEPTH: usize = 500;

/// Run `f`, which goes one level deeper into a value and takes `weight` times as much stack
/// as a small function. An array can contain itself, which would otherwise end in a stack
/// overflow; `doing` completes Python's message.
fn nested<R>(doing: &str, weight: usize, f: impl FnOnce() -> Result<R>) -> Result<R> {
    struct Leave(usize);
    impl Drop for Leave {
        fn drop(&mut self) {
            DEPTH.set(DEPTH.get() - self.0);
        }
    }
    if DEPTH.get() + weight > MAX_DEPTH {
        crate::bail!(Recursion, "maximum recursion depth exceeded{doing}");
    }
    DEPTH.set(DEPTH.get() + weight);
    let _leave = Leave(weight);
    f()
}

/// The right operand `b` for an operator of `a`. Python's `complex`, if it `has` the operator,
/// takes a `np.float64` for the `float` it is derived from.
fn for_operator<'a>(has: bool, a: &Value, b: &'a Value) -> Cow<'a, Value> {
    match (a, b) {
        (Value::Complex(_), Value::Scalar(Scalar::F64(v))) if has => Cow::Owned(Value::Float(*v)),
        _ => b.without_text_type(),
    }
}

/// The default [`ObjectRuntime`]; its objects are [`Value`]s.
pub struct ValueRuntime;

/// Panics unless all objects are values. The runtime never changes, so once is enough.
#[inline]
fn check_runtime() {
    static CHECKED: AtomicBool = AtomicBool::new(false);
    #[cold]
    fn check() {
        assert!(runtime().has_values(), "the active object runtime has objects of its own");
        CHECKED.store(true, Ordering::Relaxed);
    }
    if !CHECKED.load(Ordering::Relaxed) {
        check();
    }
}

/// The value of an operand.
fn get(o: &ObjectRef) -> &Value {
    check_runtime();
    // SAFETY: this holds for all objects of the active runtime.
    unsafe { Value::from_ref(o) }
}

unsafe impl ObjectRuntime for ValueRuntime {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { Arc::increment_strong_count(o as *const Value) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { Arc::decrement_strong_count(o as *const Value) }
    }
    fn has_values(&self) -> bool {
        true
    }
    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        ops::binary(op, get(a), get(b)).map(ObjectRef::from)
    }
    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef> {
        ops::unary(op, get(a)).map(ObjectRef::from)
    }
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        let same = a.as_raw() == b.as_raw();
        compare::compare(op, get(a), get(b), same).map(ObjectRef::from)
    }
    fn call_method(&self, a: &ObjectRef, name: &str, args: &[&ObjectRef]) -> Result<MethodCall> {
        let args: Vec<&Value> = args.iter().map(|&v| get(v)).collect();
        ops::call_method(a, get(a), name, &args)
    }
    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef> {
        let args: Vec<&Value> = args.iter().map(|&v| get(v)).collect();
        ops::math(f, &args).map(ObjectRef::from)
    }
    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>> {
        Ok(ops::get_attr(get(a), name)?.map(ObjectRef::from))
    }
    fn type_name(&self, a: &ObjectRef) -> String {
        get(a).type_name().into_owned()
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        compare::is_true(get(a))
    }
    fn hash(&self, a: &ObjectRef) -> Result<i64> {
        compare::hash(get(a))
    }
    fn repr(&self, a: &ObjectRef) -> Result<String> {
        get(a).repr()
    }
    fn str(&self, a: &ObjectRef) -> Result<String> {
        get(a).str()
    }
    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        // Without another round trip through the allocator.
        if let Scalar::Object(o) = value {
            return Ok(o.clone());
        }
        convert::from_scalar(value).map(ObjectRef::from)
    }
    fn from_numpy_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        Ok(match value {
            Scalar::Object(o) => o.clone(),
            // `StringDType` has no scalar type: its elements are Python strings.
            Scalar::VString(_) => return self.from_scalar(value),
            value => Value::Scalar(value.clone()).into(),
        })
    }
    fn from_array(&self, array: &NdArray) -> Result<ObjectRef> {
        Ok(Value::Array(array.clone()).into())
    }
    fn as_array(&self, a: &ObjectRef) -> Option<NdArray> {
        match get(a) {
            Value::Array(array) => Some(array.clone()),
            _ => None,
        }
    }
    fn sequence(&self, items: Vec<ObjectRef>, is_tuple: bool) -> Result<ObjectRef> {
        let items = items.iter().map(|v| get(v).clone()).collect();
        Ok(if is_tuple { Value::Tuple(items) } else { Value::List(items) }.into())
    }
    fn items(&self, a: &ObjectRef) -> Result<Option<Vec<ObjectRef>>> {
        let boxed = |v: &Value| ObjectRef::from(v.clone());
        Ok(get(a).items().map(|items| items.iter().map(boxed).collect()))
    }
    fn nested(&self, a: &ObjectRef) -> Result<Nested> {
        convert::object_to_nested(a)
    }
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        // SAFETY: guaranteed by the caller.
        unsafe { convert::load(dtype, src) }.map(ObjectRef::from)
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe { convert::store(a, dtype, dst) }
    }
    fn discover_dtype(&self, a: &ObjectRef, to: DTypeClass) -> Result<DType> {
        convert::discover_dtype(get(a), to)
    }

    fn same_metadata(&self, a: &Metadata, b: &Metadata) -> bool {
        match (a.downcast_ref::<Constant>(), b.downcast_ref::<Constant>()) {
            // NumPy takes all NaNs for the same missing value.
            (Some(Constant::Float(x)), Some(Constant::Float(y))) => {
                x == y || (x.is_nan() && y.is_nan())
            }
            (Some(x), Some(y)) => x == y,
            _ => Arc::ptr_eq(a, b),
        }
    }
    fn equals_metadata(&self, a: &Metadata, value: &Scalar) -> bool {
        a.downcast_ref::<Value>().is_some_and(|a| vstring::value::equals(a, value))
    }
    fn metadata_repr(&self, a: &Metadata) -> String {
        let value = a.downcast_ref::<Constant>().cloned().map(Value::from);
        value.and_then(|v| v.repr().ok()).unwrap_or_else(|| "<object>".to_owned())
    }
}
