//! What Python code passes to the checks: numbers, strings, containers and arrays.

use std::collections::{BTreeMap, HashMap};

use rustynumpy_core::create::{IntoArray, Nested, asarray};
use rustynumpy_core::datetime::calendar::{
    DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item,
};
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::object::{CmpOp, ObjectRef, runtime};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::printing::{array_repr, scalar_repr, scalar_str};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::pytext::{FormatArg, format_spec, repr_bytes, repr_complex, repr_f64};
use rustynumpy_core::{DType, NdArray, Operand, Result, Scalar, TypeNum, bail, c64, c128, f16};

use super::text::quoted;
use crate::statistics::scalars::{python_operand, type_name};

/// An operand of [`check_equal`](super::check_equal) and its relatives: a Python object.
///
/// As everywhere in this library `i32`, `i64`, `isize`, `usize`, `f64`, `c128` and `bool` stand
/// for Python's own numbers, and the other number types for NumPy's scalars. Vectors, slices and
/// Rust arrays become lists, and tuples stay tuples. `None` and `()` are Python's `None`.
///
/// ```
/// use rustynumpy_lib::testing::{Item, assert_equal};
///
/// // Lists with elements of different types
/// let list: Vec<Item> = vec![1.into(), "a".into(), vec![0.5, f64::NAN].into()];
/// assert_equal(&list, (1, "a", [0.5, f64::NAN]));
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Item {
    None,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Complex(c128),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Item>),
    Tuple(Vec<Item>),
    /// Keys and values in the order of insertion.
    Dict(Vec<(Item, Item)>),
    /// A NumPy scalar.
    Scalar(Scalar),
    Array(NdArray),
    DType(DType),
    /// Another object, which the active object runtime knows about.
    Object(ObjectRef),
}

macro_rules! from {
    ($($t:ty => |$v:pat_param| $item:expr;)*) => {$(
        impl From<$t> for Item {
            fn from($v: $t) -> Item { $item }
        }
    )*};
}
from! {
    () => |()| Item::None;
    bool => |v| Item::Bool(v);
    i32 => |v| Item::Int(v.into());
    i64 => |v| Item::Int(v.into());
    isize => |v| Item::Int(v.into());
    usize => |v| Item::Int(v.into());
    PyInt => |v| Item::Int(v);
    f64 => |v| Item::Float(v);
    c128 => |v| Item::Complex(v);
    i8 => |v| Item::Scalar(v.into());
    u8 => |v| Item::Scalar(v.into());
    i16 => |v| Item::Scalar(v.into());
    u16 => |v| Item::Scalar(v.into());
    u32 => |v| Item::Scalar(v.into());
    u64 => |v| Item::Scalar(v.into());
    f16 => |v| Item::Scalar(v.into());
    f32 => |v| Item::Scalar(v.into());
    c64 => |v| Item::Scalar(v.into());
    &str => |v| Item::Str(v.to_owned());
    String => |v| Item::Str(v);
    &String => |v| Item::Str(v.clone());
    char => |v| Item::Str(v.to_string());
    NdArray => |v| Item::Array(v);
    &NdArray => |v| Item::Array(v.clone());
    DType => |v| Item::DType(v);
    &DType => |v| Item::DType(v.clone());
    ObjectRef => |v| Item::Object(v);
    &Item => |v| v.clone();
    &Scalar => |v| v.clone().into();
}

/// Strings that are Python's own if they come out of an array, and objects, are not NumPy
/// scalars.
impl From<Scalar> for Item {
    fn from(v: Scalar) -> Item {
        match v {
            Scalar::Object(v) => Item::Object(v),
            Scalar::VString(Some(v)) => Item::Str(v),
            Scalar::VString(None) => Item::None,
            v => Item::Scalar(v),
        }
    }
}
impl From<WeakScalar> for Item {
    fn from(v: WeakScalar) -> Item {
        match v {
            WeakScalar::Int(v) => Item::Int(v),
            WeakScalar::Float(v) => Item::Float(v),
            WeakScalar::Complex(v) => Item::Complex(v),
        }
    }
}
impl From<Operand> for Item {
    fn from(v: Operand) -> Item {
        match v {
            Operand::Array(v) => Item::Array(v),
            Operand::Weak(v) => v.into(),
        }
    }
}
impl<T: Into<Item>> From<Option<T>> for Item {
    fn from(v: Option<T>) -> Item {
        v.map_or(Item::None, T::into)
    }
}
impl<T: Into<Item>> From<Vec<T>> for Item {
    fn from(v: Vec<T>) -> Item {
        Item::List(v.into_iter().map(T::into).collect())
    }
}
impl<T: Clone + Into<Item>> From<&Vec<T>> for Item {
    fn from(v: &Vec<T>) -> Item {
        v.as_slice().into()
    }
}
impl<T: Clone + Into<Item>> From<&[T]> for Item {
    fn from(v: &[T]) -> Item {
        v.to_vec().into()
    }
}
impl<T: Into<Item>, const N: usize> From<[T; N]> for Item {
    fn from(v: [T; N]) -> Item {
        Item::List(v.into_iter().map(T::into).collect())
    }
}
impl<T: Clone + Into<Item>, const N: usize> From<&[T; N]> for Item {
    fn from(v: &[T; N]) -> Item {
        v.as_slice().into()
    }
}
impl<K: Into<Item>, V: Into<Item>> From<BTreeMap<K, V>> for Item {
    fn from(v: BTreeMap<K, V>) -> Item {
        Item::dict(v)
    }
}
impl<K: Into<Item>, V: Into<Item>, S> From<HashMap<K, V, S>> for Item {
    fn from(v: HashMap<K, V, S>) -> Item {
        Item::dict(v)
    }
}
macro_rules! tuples {
    ($(($($T:ident),+))*) => {$(
        impl<$($T: Into<Item>),+> From<($($T,)+)> for Item {
            #[allow(non_snake_case)]
            fn from(v: ($($T,)+)) -> Item {
                let ($($T,)+) = v;
                Item::Tuple(vec![$($T.into()),+])
            }
        }
    )*};
}
tuples! { (A) (A, B) (A, B, C) (A, B, C, D) (A, B, C, D, E) (A, B, C, D, E, F) }

impl Item {
    /// A `dict` with these keys and values.
    ///
    /// ```
    /// use rustynumpy_lib::testing::{Item, assert_equal};
    /// assert_equal(Item::dict([("a", 1), ("b", 2)]), Item::dict([("b", 2), ("a", 1)]));
    /// ```
    pub fn dict<K: Into<Item>, V: Into<Item>>(items: impl IntoIterator<Item = (K, V)>) -> Item {
        Item::Dict(items.into_iter().map(|(k, v)| (k.into(), v.into())).collect())
    }

    /// Objects that are Python's numbers and strings, as such.
    pub(super) fn unboxed(self) -> Result<Item> {
        let Item::Object(o) = &self else { return Ok(self) };
        let rt = runtime();
        Ok(match rt.type_name(o).as_str() {
            "NoneType" => Item::None,
            "bool" => Item::Bool(rt.is_true(o)?),
            "int" | "float" | "complex" => {
                python_operand(NdArray::from_scalar(&Scalar::Object(o.clone())))?.into()
            }
            "str" => Item::Str(rt.str(o)?),
            _ => self,
        })
    }

    /// `repr(self)`
    pub(super) fn repr(&self) -> Result<String> {
        Ok(match self {
            Item::None => "None".to_owned(),
            Item::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
            Item::Int(v) => v.to_string(),
            Item::Float(v) => repr_f64(*v),
            Item::Complex(v) => repr_complex(v.re, v.im),
            Item::Str(v) => quoted(v),
            Item::Bytes(v) => repr_bytes(v),
            Item::List(v) => format!("[{}]", joined(v)?),
            Item::Tuple(v) if v.len() == 1 => format!("({},)", v[0].repr()?),
            Item::Tuple(v) => format!("({})", joined(v)?),
            Item::Dict(v) => {
                let entry = |(k, v): &(Item, Item)| Ok(format!("{}: {}", k.repr()?, v.repr()?));
                let entries: Result<Vec<_>> = v.iter().map(entry).collect();
                format!("{{{}}}", entries?.join(", "))
            }
            Item::Scalar(v) => scalar_repr(v)?,
            Item::Array(v) => array_repr(v)?,
            Item::DType(v) => format!("{v:?}"),
            Item::Object(v) => runtime().repr(v)?,
        })
    }

    /// Name of the type with that of its module, unless it is one of Python's built-in types.
    pub(super) fn type_name(&self) -> String {
        match self {
            Item::None => "NoneType".to_owned(),
            Item::Bool(_) => "bool".to_owned(),
            Item::Int(_) => "int".to_owned(),
            Item::Float(_) => "float".to_owned(),
            Item::Complex(_) => "complex".to_owned(),
            Item::Str(_) => "str".to_owned(),
            Item::Bytes(_) => "bytes".to_owned(),
            Item::List(_) => "list".to_owned(),
            Item::Tuple(_) => "tuple".to_owned(),
            Item::Dict(_) => "dict".to_owned(),
            Item::Array(_) => "numpy.ndarray".to_owned(),
            Item::Object(v) => runtime().type_name(v),
            Item::DType(v) => {
                let class = v.class().to_string();
                class.trim_start_matches("<class '").trim_end_matches("'>").to_owned()
            }
            Item::Scalar(v) => match (v.num(), v.dtype().class()) {
                (_, DTypeClass::User(u)) => u.get().class_name().to_owned(),
                (TypeNum::String, _) => "numpy.bytes_".to_owned(),
                (TypeNum::Unicode, _) => "numpy.str_".to_owned(),
                (num, _) => format!("numpy.{}", num.name()),
            },
        }
    }

    /// Is it a dict or dtype, which no array of this library can hold?
    pub(super) fn is_opaque(&self) -> bool {
        matches!(self, Item::Dict(_) | Item::DType(_))
    }

    /// `str(self)`
    pub(super) fn text(&self) -> Result<String> {
        match self {
            Item::Str(v) => Ok(v.clone()),
            Item::DType(v) => Ok(v.to_string()),
            Item::Scalar(v) => scalar_str(v),
            item => item.repr(),
        }
    }

    /// `repr(type(self))`
    pub(super) fn type_repr(&self) -> String {
        format!("<class '{}'>", self.type_name())
    }

    /// Is it a `np.str_` or `np.bytes_`?
    pub(super) fn is_numpy_text(&self) -> bool {
        matches!(self, Item::Scalar(Scalar::Str(_) | Scalar::Bytes(_)))
    }

    /// `np.isscalar(self)`
    pub(super) fn is_scalar(&self) -> bool {
        use Item::*;
        matches!(self, Bool(_) | Int(_) | Float(_) | Complex(_) | Str(_) | Bytes(_) | Scalar(_))
    }

    /// Is it a list or a tuple, and which are its items?
    pub(super) fn sequence(&self) -> Option<&[Item]> {
        match self {
            Item::List(v) | Item::Tuple(v) => Some(v),
            _ => None,
        }
    }

    /// `np.asanyarray(self)`
    pub(super) fn to_array(&self) -> Result<NdArray> {
        match self {
            Item::Array(a) => Ok(a.clone()),
            item => asarray(item.nested(None)?),
        }
    }

    /// [`Item::to_array`] for `==`, where dicts and dtypes only have to be different from
    /// everything in arrays, as `None` is.
    fn to_comparable(&self) -> Result<NdArray> {
        match self {
            Item::Array(a) => Ok(a.clone()),
            item => asarray(item.nested(Some(ObjectRef::NONE))?),
        }
    }

    /// The items as elements of arrays, with `other` for those that cannot be elements.
    fn nested(&self, other: Option<ObjectRef>) -> Result<Nested> {
        let all = |v: &[Item]| v.iter().map(|v| v.nested(other.clone())).collect::<Result<_>>();
        Ok(match self {
            Item::None => ObjectRef::NONE.into_nested(),
            Item::Bool(v) => v.into_nested(),
            Item::Int(v) => v.clone().into_nested(),
            Item::Float(v) => v.into_nested(),
            Item::Complex(v) => v.into_nested(),
            Item::Str(v) => v.into_nested(),
            Item::Bytes(v) => Nested::Values(match Operand::from(Scalar::Bytes(v.clone())) {
                Operand::Array(a) => a,
                Operand::Weak(_) => unreachable!("strings are arrays"),
            }),
            Item::List(v) => Nested::List(all(v)?),
            Item::Tuple(v) => Nested::Tuple(all(v)?),
            Item::Scalar(v) => v.into_nested(),
            Item::Array(v) => v.into_nested(),
            Item::Object(v) => v.clone().into_nested(),
            Item::Dict(_) | Item::DType(_) => {
                if let Some(other) = other {
                    return Ok(other.into_nested());
                }
                bail!(NotImplemented, "a {} cannot be an element of an array", self.type_name())
            }
        })
    }

    /// `np.iscomplexobj(self)`
    pub(super) fn is_complex(&self) -> Result<bool> {
        Ok(match self {
            Item::Complex(_) => true,
            Item::Scalar(v) => v.num().is_complex(),
            Item::Array(a) => a.dtype().num().is_complex(),
            Item::List(_) | Item::Tuple(_) => self.to_array()?.dtype().num().is_complex(),
            _ => false,
        })
    }

    /// `np.real(self)` and `np.imag(self)` for complex numbers; of others, `self` and 0.
    pub(super) fn parts(&self) -> Result<(Item, Item)> {
        Ok(match self {
            Item::Complex(v) => (v.re.into(), v.im.into()),
            Item::Scalar(Scalar::C64(v)) => (v.re.into(), v.im.into()),
            Item::Scalar(Scalar::C128(v)) => {
                (Item::Scalar(Scalar::F64(v.re)), Item::Scalar(Scalar::F64(v.im)))
            }
            Item::Scalar(Scalar::CLongDouble(v)) => {
                (Item::Scalar(Scalar::LongDouble(v.re)), Item::Scalar(Scalar::LongDouble(v.im)))
            }
            item if item.is_complex()? => {
                let a = item.to_array()?;
                (a.real()?.into(), a.imag()?.into())
            }
            item => (item.clone(), 0.into()),
        })
    }

    /// The number as Python's `int`, `float` or `complex`; `None` if it is not a number. A
    /// boolean is an integer.
    pub(super) fn number(&self) -> Option<WeakScalar> {
        let int = |v: PyInt| Some(WeakScalar::Int(v));
        let float = |v| Some(WeakScalar::Float(v));
        match self {
            Item::Bool(v) => int(i64::from(*v).into()),
            Item::Int(v) => int(v.clone()),
            Item::Float(v) => float(*v),
            Item::Complex(v) => Some(WeakScalar::Complex(*v)),
            Item::Scalar(v) => match v {
                Scalar::Bool(v) => int(i64::from(*v).into()),
                Scalar::I8(v) => int(i64::from(*v).into()),
                Scalar::U8(v) => int(i64::from(*v).into()),
                Scalar::I16(v) => int(i64::from(*v).into()),
                Scalar::U16(v) => int(i64::from(*v).into()),
                Scalar::I32(v) => int(i64::from(*v).into()),
                Scalar::U32(v) => int(i64::from(*v).into()),
                Scalar::I64(v) | Scalar::LongLong(v) => int((*v).into()),
                Scalar::U64(v) | Scalar::ULongLong(v) => int((*v).into()),
                Scalar::F16(v) => float(v.to_f64()),
                Scalar::F32(v) => float((*v).into()),
                Scalar::F64(v) | Scalar::LongDouble(v) => float(*v),
                Scalar::C64(v) => Some(WeakScalar::Complex(c128::new(v.re.into(), v.im.into()))),
                Scalar::C128(v) | Scalar::CLongDouble(v) => Some(WeakScalar::Complex(*v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Ticks of a NumPy time.
    fn ticks(&self) -> Option<i64> {
        match self {
            Item::Scalar(Scalar::DateTime(v, _) | Scalar::TimeDelta(v, _)) => Some(*v),
            _ => None,
        }
    }

    /// `np.isnat(self)`; `None` if that is a `TypeError`.
    pub(super) fn is_nat(&self) -> Option<bool> {
        self.ticks().map(|v| v == i64::MIN)
    }

    /// `np.isnan(self)`; `None` if that is a `TypeError`.
    pub(super) fn is_nan(&self) -> Option<bool> {
        match self.number() {
            // Larger integers are objects for NumPy.
            Some(WeakScalar::Int(v)) => {
                (v.as_i64().is_some() || v.as_u64().is_some()).then_some(false)
            }
            Some(WeakScalar::Float(v)) => Some(v.is_nan()),
            Some(WeakScalar::Complex(v)) => Some(v.re.is_nan() || v.im.is_nan()),
            None => self.is_nat(),
        }
    }

    /// `np.isfinite(self)`; `None` if that is a `TypeError`.
    pub(super) fn is_finite(&self) -> Option<bool> {
        match self.number() {
            Some(WeakScalar::Float(v)) => Some(v.is_finite()),
            Some(WeakScalar::Complex(v)) => Some(v.re.is_finite() && v.im.is_finite()),
            _ => self.is_nan().map(|v| !v),
        }
    }

    /// The operand of an operator between NumPy scalars and other numbers or strings.
    pub(super) fn operand(&self) -> Option<Operand> {
        Some(match self {
            Item::Bool(v) => (*v).into(),
            Item::Str(v) => v.as_str().into(),
            Item::Bytes(v) => Scalar::Bytes(v.clone()).into(),
            Item::Scalar(v) => v.into(),
            Item::Array(v) => v.into(),
            Item::Object(v) => Scalar::Object(v.clone()).into(),
            item => item.number()?.into(),
        })
    }

    /// `bool(self == other)`. It cannot know that a NaN in a list is the same object as that in
    /// the other list, so these are unequal.
    pub(super) fn equals(&self, other: &Item) -> Result<bool> {
        use Item::*;
        match (self, other) {
            (Array(_), _) | (_, Array(_)) => arrays_equal(self, other),
            (Scalar(_), _) | (_, Scalar(_)) => scalars_equal(self, other),
            (None, None) => Ok(true),
            (Str(a), Str(b)) => Ok(a == b),
            (Bytes(a), Bytes(b)) => Ok(a == b),
            (List(a), List(b)) | (Tuple(a), Tuple(b)) => {
                // Python looks at the lengths of lists first, and at those of tuples last.
                if a.len() != b.len() && matches!(self, List(_)) {
                    return Ok(false);
                }
                for (a, b) in a.iter().zip(b) {
                    if !a.equals(b)? {
                        return Ok(false);
                    }
                }
                Ok(a.len() == b.len())
            }
            (Dict(a), Dict(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for (key, value) in a {
                    match lookup(b, key)? {
                        Some(other) if value.equals(other)? => {}
                        _ => return Ok(false),
                    }
                }
                Ok(true)
            }
            (DType(a), DType(b)) => Ok(a == b),
            // `np.dtype(None)`
            (DType(a), None) | (None, DType(a)) => Ok(*a == rustynumpy_core::DType::F64),
            (DType(a), Str(b)) | (Str(b), DType(a)) => {
                Ok(b.parse::<rustynumpy_core::DType>().is_ok_and(|b| *a == b))
            }
            (Object(_), Dict(_) | DType(_)) | (Dict(_) | DType(_), Object(_)) => Ok(false),
            (Object(_), _) | (_, Object(_)) => objects_equal(self, other),
            _ => match (self.number(), other.number()) {
                (Some(a), Some(b)) => Ok(numbers_equal(&a, &b)),
                _ => Ok(false),
            },
        }
    }
}

fn joined(items: &[Item]) -> Result<String> {
    let items: Result<Vec<_>> = items.iter().map(Item::repr).collect();
    Ok(items?.join(", "))
}

/// `a == b` where at least one is an array
fn arrays_equal(a: &Item, b: &Item) -> Result<bool> {
    // Python asks the other operand if the first one does not know arrays.
    let (a, b) = if matches!(a, Item::Array(_) | Item::Scalar(_)) { (a, b) } else { (b, a) };
    let b = match b.operand() {
        Some(b) => b,
        None => b.to_comparable()?.into(),
    };
    truth_value(&a.to_array()?.rich_compare(&b, CmpOp::Eq)?)
}

/// `a == b` where at least one is a NumPy scalar
fn scalars_equal(a: &Item, b: &Item) -> Result<bool> {
    let is_container = |v: &Item| v.sequence().is_some() || matches!(v, Item::Dict(_));
    // These are strings of Python, too, and do not convert the other one.
    if a.is_numpy_text() && is_container(b) || b.is_numpy_text() && is_container(a) {
        return Ok(false);
    }
    if let (Item::Scalar(v), dtype @ Item::DType(_)) | (dtype @ Item::DType(_), Item::Scalar(v)) =
        (a, b)
    {
        return match v {
            Scalar::Str(_) => Item::Str(scalar_str(v)?).equals(dtype),
            // The comparison of the scalar makes it an object: `None` is the default dtype.
            _ if v.num().is_datetime() && python_type_name(a) == "NoneType" => {
                Item::None.equals(dtype)
            }
            _ => Ok(false),
        };
    }
    let (a, b) = if matches!(a, Item::Scalar(_)) { (a, b) } else { (b, a) };
    let (x, y) = match (a.operand(), b.operand()) {
        (Some(x), Some(y)) => (x, y),
        // A list is an array for NumPy, and everything else an object that is not equal.
        _ if a.sequence().is_some() || b.sequence().is_some() => {
            (a.to_comparable()?.into(), b.to_comparable()?.into())
        }
        _ => return Ok(false),
    };
    let result = match (x, y) {
        (Operand::Array(x), y) => x.rich_compare(&y, CmpOp::Eq)?,
        (x, Operand::Array(y)) => y.rich_compare(&x, CmpOp::Eq)?,
        (Operand::Weak(_), Operand::Weak(_)) => unreachable!("one of them is a NumPy scalar"),
    };
    truth_value(&result)
}

/// `a == b` where at least one belongs to the object runtime
fn objects_equal(a: &Item, b: &Item) -> Result<bool> {
    let object = |v: &Item| {
        let a = v.to_comparable()?;
        if a.ndim() != 0 || a.dtype().num() == TypeNum::Object {
            return Ok(a);
        }
        a.astype(DType::OBJECT)
    };
    truth_value(&object(a)?.rich_compare(&object(b)?.into(), CmpOp::Eq)?)
}

/// `a == b` of Python's numbers, which compares the exact values.
pub(super) fn numbers_equal(a: &WeakScalar, b: &WeakScalar) -> bool {
    use WeakScalar::*;
    let int_float = |a: &PyInt, b: f64| match a.as_i64() {
        Some(a) => a as f64 == b && b as i128 == i128::from(a),
        // The digits of the exact value
        None => {
            b.is_finite()
                && format_spec(&FormatArg::Float(b), ".0f").is_ok_and(|b| b == a.to_string())
        }
    };
    match (a, b) {
        (Int(a), Int(b)) => a == b,
        (Float(a), Float(b)) => a == b,
        (Int(a), Float(b)) | (Float(b), Int(a)) => int_float(a, *b),
        (Complex(a), Complex(b)) => a == b,
        (Complex(a), Float(b)) | (Float(b), Complex(a)) => a.im == 0.0 && a.re == *b,
        (Complex(a), Int(b)) | (Int(b), Complex(a)) => a.im == 0.0 && int_float(b, a.re),
    }
}

/// `dict.get(key)`. Numbers and strings are the same key whatever their type is.
pub(super) fn lookup<'a>(dict: &'a [(Item, Item)], key: &Item) -> Result<Option<&'a Item>> {
    for (k, v) in dict {
        let same = match (k.number(), key.number()) {
            (Some(a), Some(b)) => numbers_equal(&a, &b),
            _ => k.equals(key)?,
        };
        if same {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

/// Name of the type of the Python object that NumPy makes of a scalar next to other objects.
pub(super) fn python_type_name(item: &Item) -> String {
    let name = match item {
        Item::Scalar(Scalar::DateTime(v, meta)) => match datetime_item(*v, *meta) {
            Ok(DateTimeItem::None) => "NoneType",
            Ok(DateTimeItem::Date(_)) => "datetime.date",
            Ok(DateTimeItem::DateTime(_)) => "datetime.datetime",
            _ => "int",
        },
        Item::Scalar(Scalar::TimeDelta(v, meta)) => match timedelta_item(*v, *meta) {
            Ok(TimeDeltaItem::None) => "NoneType",
            Ok(TimeDeltaItem::Delta(_)) => "datetime.timedelta",
            _ => "int",
        },
        Item::Scalar(Scalar::Void(v)) if v.dtype().fields().is_some() => "tuple",
        Item::Scalar(Scalar::Void(_)) => "bytes",
        Item::Scalar(Scalar::Bool(_)) => "bool",
        Item::Scalar(_) if !item.is_numpy_text() => match item.number() {
            Some(WeakScalar::Int(_)) => "int",
            Some(WeakScalar::Float(_)) => "float",
            Some(WeakScalar::Complex(_)) => "complex",
            None => return item.type_name(),
        },
        _ => return item.type_name(),
    };
    name.to_owned()
}

/// `type(a[()]).__name__` of an array of objects without dimensions
pub(super) fn object_type_name(a: &NdArray) -> Result<String> {
    type_name(a)
}
