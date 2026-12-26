//! Operators, methods and attributes of values (`Objects/abstract.c` of CPython 3.13).

use super::number::{self, bit_count, memory_error, rounded};
use super::{Value, arrays, methods, nested, times};
use crate::dtype::{DType, TupleArg};
use crate::error::{Error, Result};
use crate::object::{BinOp, MathFn, MethodCall, ObjectRef, UnOp};
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::pytext::{self, FormatArg};
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use crate::{bail, err};

impl BinOp {
    /// The operator as Python's messages show it.
    fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::TrueDiv => "/",
            BinOp::FloorDiv => "//",
            BinOp::Mod => "%",
            BinOp::DivMod => "divmod()",
            BinOp::Pow => "** or pow()",
            BinOp::LShift => "<<",
            BinOp::RShift => ">>",
            BinOp::And => "&",
            BinOp::Or => "|",
            BinOp::Xor => "^",
            BinOp::MatMul => "@",
        }
    }
}

/// `a op b`
pub(super) fn binary(op: BinOp, a: &Value, b: &Value) -> Result<Value> {
    let types = (a, b);
    let (a, b) = (&*a.without_text_type(), &*super::for_operator(number::has_complex(op), a, b));
    if let (Value::Bool(x), Value::Bool(y)) = (a, b) {
        match op {
            BinOp::And => return Ok(Value::Bool(x & y)),
            BinOp::Or => return Ok(Value::Bool(x | y)),
            BinOp::Xor => return Ok(Value::Bool(x ^ y)),
            _ => {}
        }
    }
    if let (Some(x), Some(y)) = (a.number(), b.number())
        && let Some(result) = number::binary(op, &x, &y)?
    {
        return Ok(result);
    }
    if op == BinOp::Mod && a.is_text() {
        return percent(types.0, a, types.1);
    }
    if op == BinOp::Mul {
        // An array takes part in the multiplication as such, a scalar counts, unless both are
        // scalars.
        let (x, y) = types;
        let repeats = |v: &Value| is_sequence(v) || v.is_dtype();
        let is_count = |v: &Value, sequence: &Value| match v {
            Value::Array(_) => false,
            Value::Scalar(_) => !matches!(sequence, Value::Scalar(_)),
            _ => true,
        };
        if repeats(a) && (is_count(b, x) || repeats(b)) {
            return repeat(a, b, y);
        }
        if repeats(b) && is_count(a, y) {
            return repeat(b, a, x);
        }
    }
    if op == BinOp::Add && a.is_text() && matches!(b, Value::Scalar(_)) {
        return concatenate(a, b, types);
    }
    if a.is_numpy() || b.is_numpy() {
        return nested("", 10, || arrays::binary(op, types.0, types.1));
    }
    if let Some(result) = times::binary(op, a, b)? {
        return Ok(result);
    }
    match (op, a) {
        (BinOp::Add, a) if is_sequence(a) => concatenate(a, b, types),
        _ => Err(unsupported(op, types.0, types.1)),
    }
}

#[cold]
pub(super) fn unsupported(op: BinOp, a: &Value, b: &Value) -> Error {
    err!(
        Type,
        "unsupported operand type(s) for {}: '{}' and '{}'",
        op.symbol(),
        a.type_name(),
        b.type_name()
    )
}

/// `op a`
pub(super) fn unary(op: UnOp, a: &Value) -> Result<Value> {
    let is_text = matches!(a, Value::Scalar(Scalar::Str(_) | Scalar::Bytes(_)));
    if a.is_numpy() && !is_text {
        return nested("", 10, || arrays::unary(op, a));
    }
    if op == UnOp::Invert && matches!(a, Value::Bool(_)) {
        warnings::warn(
            Category::Deprecation,
            "Bitwise inversion '~' on bool is deprecated and will be removed in Python 3.16. \
             This returns the bitwise inversion of the underlying int object and is usually not \
             what you expect from negating a bool. Use the 'not' operator for boolean negation \
             or ~int(x) if you really want the bitwise inversion of the underlying int.",
        )?;
    }
    let result = match a.number() {
        Some(v) => number::unary(op, &v)?,
        None => times::unary(op, a)?,
    };
    result.ok_or_else(|| {
        let what = match op {
            UnOp::Neg => "unary -",
            UnOp::Pos => "unary +",
            UnOp::Abs => "abs()",
            UnOp::Invert => "unary ~",
        };
        err!(Type, "bad operand type for {what}: '{}'", a.type_name())
    })
}

// ------------------------------------------------------------------------- //
// Sequences

fn is_sequence(v: &Value) -> bool {
    matches!(
        v,
        Value::Str(_) | Value::WideStr(_) | Value::Bytes(_) | Value::Tuple(_) | Value::List(_)
    )
}

/// `types` are the operands before their conversion to Python's types.
fn concatenate(a: &Value, b: &Value, types: (&Value, &Value)) -> Result<Value> {
    fn joined<T: Clone>(a: &[T], b: &[T]) -> Result<Vec<T>> {
        let mut out = Vec::new();
        out.try_reserve_exact(a.len() + b.len()).map_err(|_| memory_error())?;
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        Ok(out)
    }
    Ok(match (a, b) {
        (Value::Str(a), Value::Str(b)) => Value::Str(format!("{a}{b}")),
        (Value::Bytes(a), Value::Bytes(b)) => Value::Bytes(joined(a, b)?),
        (Value::Tuple(a), Value::Tuple(b)) => Value::Tuple(joined(a, b)?),
        (Value::List(a), Value::List(b)) => Value::List(joined(a, b)?),
        _ => {
            if let (Some(a), Some(b)) = (a.code_points(), b.code_points()) {
                return Ok(Value::text(&joined(&a, &b)?));
            }
            let other = types.1.type_name();
            if let Value::Bytes(a) = a {
                return match arrays::buffer(types.1)? {
                    Some(b) => Ok(Value::Bytes(joined(a, &b)?)),
                    None => bail!(Type, "can't concat {other} to {}", types.0.type_name()),
                };
            }
            let a = a.type_name();
            bail!(Type, "can only concatenate {a} (not \"{other}\") to {a}")
        }
    })
}

/// `sequence * count`; `original` is the count before its conversion to one of Python's types.
fn repeat(sequence: &Value, count: &Value, original: &Value) -> Result<Value> {
    let Some(count) = index(count)? else {
        bail!(Type, "can't multiply sequence by non-int of type '{}'", original.type_name());
    };
    let Some(count) = count.as_i64() else {
        bail!(Overflow, "cannot fit '{}' into an index-sized integer", original.type_name());
    };
    if let Value::DType(dtype) = sequence {
        // `descr_repeat`: a subarray, or the size of a dtype that has none.
        if count < 0 {
            bail!(Value, "Array length must be >= 0, not {count}");
        }
        return DType::from_tuple(dtype.clone(), TupleArg::Int(&count.into())).map(Value::DType);
    }
    let count = count.max(0) as usize;
    fn repeated<T: Clone>(v: &[T], n: usize, too_long: &str) -> Result<Vec<T>> {
        let mut out = Vec::new();
        if v.is_empty() || n == 0 {
            return Ok(out);
        }
        let length = v.len().checked_mul(n).filter(|&n| isize::try_from(n).is_ok());
        let length = match length {
            Some(length) => length,
            None if too_long.is_empty() => return Err(memory_error()),
            None => bail!(Overflow, "{too_long}"),
        };
        out.try_reserve_exact(length).map_err(|_| memory_error())?;
        for _ in 0..n {
            out.extend_from_slice(v);
        }
        Ok(out)
    }
    Ok(match sequence {
        Value::Str(v) => {
            let text = repeated(v.as_bytes(), count, "repeated string is too long")?;
            Value::Str(String::from_utf8(text).expect("copies of valid text"))
        }
        Value::WideStr(v) => Value::text(&repeated(v, count, "repeated string is too long")?),
        Value::Bytes(v) => Value::Bytes(repeated(v, count, "repeated bytes are too long")?),
        Value::Tuple(v) => Value::Tuple(repeated(v, count, "")?),
        Value::List(v) => Value::List(repeated(v, count, "")?),
        _ => unreachable!("not a sequence"),
    })
}

/// `operator.index(v)`, or `None` if the value is no integer.
pub(super) fn index(v: &Value) -> Result<Option<PyInt>> {
    Ok(match v {
        Value::Bool(v) => Some((*v as i64).into()),
        Value::Int(v) => Some(v.clone()),
        Value::Scalar(v) if v.num().is_integer() => match super::convert::from_scalar(v)? {
            Value::Int(v) => Some(v),
            _ => None,
        },
        Value::Array(v) if v.ndim() == 0 && v.dtype().num().is_integer() => {
            index(&Value::Scalar(v.to_scalar()?))?
        }
        _ => None,
    })
}

/// `format % args`; `original` is the format before its conversion to one of Python's types.
fn percent(original: &Value, format: &Value, args: &Value) -> Result<Value> {
    let items = match args {
        Value::Tuple(items) => &items[..],
        other => std::slice::from_ref(other),
    };
    let text;
    let bytes = match format {
        Value::Bytes(v) => Some(v),
        _ => None,
    };
    let format = match bytes {
        Some(_) => &[][..],
        None => {
            text = format.code_points().expect("a text");
            &text[..]
        }
    };
    let formatted = |args: &[FormatArg]| -> Result<Value> {
        Ok(match bytes {
            Some(v) => Value::Bytes(pytext::percent_format_bytes(v, args)?),
            None if !args.is_empty() || format.contains(&u32::from(b'%')) => {
                Value::text(&pytext::percent_format_u32(format, args)?)
            }
            None if format.is_empty() => Value::Str(String::new()),
            // Python returns the format itself.
            None => original.clone(),
        })
    };
    // Objects that can be indexed could be a mapping with more items than the format names.
    let is_mapping = match args {
        Value::Scalar(Scalar::Str(_)) => false,
        Value::Bytes(_) | Value::Scalar(Scalar::Bytes(_)) => bytes.is_none(),
        Value::List(_) | Value::DType(_) => true,
        other => other.is_numpy(),
    };
    match formatted(&items.iter().map(format_arg).collect::<Vec<_>>()) {
        Err(e) if is_mapping && e.message().starts_with("not all arguments converted") => {
            formatted(&[])
        }
        result => result,
    }
}

fn format_arg(v: &Value) -> FormatArg<'_> {
    match v {
        Value::Bool(v) => FormatArg::Bool(*v),
        Value::Bytes(v) => FormatArg::Bytes(v),
        v => match v.number() {
            Some(v) => number_arg(v),
            None => FormatArg::Object(v),
        },
    }
}

fn number_arg(v: WeakScalar) -> FormatArg<'static> {
    match v {
        WeakScalar::Int(v) => FormatArg::Int(v.to_bigint()),
        WeakScalar::Float(v) => FormatArg::Float(v),
        WeakScalar::Complex(v) => FormatArg::Complex(v),
    }
}

// ------------------------------------------------------------------------- //
// Functions, methods and attributes

/// `math.floor(a)`, ...
pub(super) fn math(f: MathFn, args: &[&Value]) -> Result<Value> {
    let a = args[0];
    let (name, round): (_, fn(f64) -> f64) = match f {
        MathFn::Gcd => return gcd(a, args[1]),
        MathFn::Floor => ("floor", f64::floor),
        MathFn::Ceil => ("ceil", f64::ceil),
        MathFn::Trunc => ("trunc", f64::trunc),
    };
    // NumPy passes a tuple as the list of arguments.
    let a = match a {
        Value::Tuple(items) => match &items[..] {
            [item] => item,
            items => {
                bail!(Type, "math.{name}() takes exactly one argument ({} given)", items.len())
            }
        },
        a => a,
    };
    if let Some(WeakScalar::Int(v)) = a.number() {
        return Ok(Value::Int(v));
    }
    let is_float = matches!(a, Value::Float(_) | Value::Scalar(Scalar::F64(_)));
    if f == MathFn::Trunc && !is_float {
        bail!(Type, "type {} doesn't define __trunc__ method", a.type_name());
    }
    Ok(Value::Int(rounded(arrays::to_float(a)?, round)?))
}

/// `math.gcd`, or Euclid's algorithm for operands that are no integers (`npy_ObjectGCD`).
fn gcd(a: &Value, b: &Value) -> Result<Value> {
    if let (Some(a), Some(b)) = (index(a)?, index(b)?) {
        return Ok(Value::Int(number::gcd(&a, &b)));
    }
    if !arrays::to_float(a)?.is_finite() || !arrays::to_float(b)?.is_finite() {
        bail!(
            Value,
            "Can only find greatest common divisor of finite arguments, found \"{}\" and \"{}\"",
            format(a, &[])?.str()?,
            format(b, &[])?.str()?
        );
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    while super::compare::is_true(&b)? {
        let rest = binary(BinOp::Mod, &a, &b)?;
        // NumPy would go on forever.
        if !super::compare::equal(&rest, &rest)? {
            bail!(Value, "Can only find greatest common divisor of finite arguments");
        }
        a = std::mem::replace(&mut b, rest);
    }
    unary(UnOp::Abs, &a)
}

/// `a.name(*args)`; `object` is the reference to `a`.
pub(super) fn call_method(
    object: &ObjectRef,
    a: &Value,
    name: &str,
    args: &[&Value],
) -> Result<MethodCall> {
    let returned = |v: Value| Ok(MethodCall::Returned(v.into()));
    let takes = |n: usize| match args.len() == n {
        true => Ok(()),
        false => Err(wrong_count(a, name, n, args.len())),
    };
    match name {
        "conjugate" if a.is_numpy() || a.number().is_some() => {
            takes(0)?;
            match a {
                Value::Complex(v) => returned(Value::Complex(v.conj())),
                Value::Bool(v) => returned(Value::Int((*v as i64).into())),
                a if a.is_numpy() => returned(arrays::conjugate(a)?),
                _ => Ok(MethodCall::Returned(object.clone())),
            }
        }
        "bit_count" if !matches!(a, Value::Array(_)) => match index(a)? {
            Some(v) => {
                takes(0)?;
                returned(Value::Int(bit_count(&v).into()))
            }
            None => missing(a, name),
        },
        "is_integer" if matches!(a, Value::Float(_) | Value::Int(_) | Value::Bool(_)) => {
            takes(0)?;
            let whole = !matches!(a, Value::Float(v) if !v.is_finite() || v.trunc() != *v);
            returned(Value::Bool(whole))
        }
        "total_seconds" if matches!(a, Value::TimeDelta(_)) => {
            takes(0)?;
            let second = Value::TimeDelta(crate::datetime::calendar::TimeDeltaFields {
                sec: 1,
                ..Default::default()
            });
            returned(binary(BinOp::TrueDiv, a, &second)?)
        }
        "__format__" => {
            takes(1)?;
            let Some(spec) = args[0].code_points() else {
                bail!(Type, "__format__() argument must be str, not {}", args[0].type_name());
            };
            returned(format(a, &spec)?)
        }
        "split" | "rsplit" | "join" => match methods::call(a, name, args)? {
            Some(v) => returned(v),
            None => missing(a, name),
        },
        _ => match get_attr(a, name)? {
            Some(v) => Ok(MethodCall::NotCallable(v.type_name().into_owned())),
            None => missing(a, name),
        },
    }
}

fn wrong_count(a: &Value, name: &str, expected: usize, given: usize) -> Error {
    let takes = match expected {
        0 => "takes no arguments",
        _ => "takes exactly one argument",
    };
    err!(Type, "{}.{name}() {takes} ({given} given)", a.type_name())
}

fn missing(a: &Value, name: &str) -> Result<MethodCall> {
    let error = err!(Attribute, "'{}' object has no attribute '{name}'", a.type_name());
    Ok(MethodCall::NoAttribute(error))
}

/// `format(a, spec)`
fn format(a: &Value, spec: &[u32]) -> Result<Value> {
    let text;
    let arg = match (a, a.number()) {
        (Value::Bool(v), _) => FormatArg::Bool(*v),
        (_, Some(v)) => number_arg(v),
        (Value::Scalar(v), _) => {
            let spec: Option<String> = spec.iter().map(|&c| char::from_u32(c)).collect();
            return crate::printing::scalar_format(v, &spec.unwrap_or_default()).map(Value::Str);
        }
        (Value::Array(v), _) if v.ndim() == 0 => return format(&arrays::item(v)?, spec),
        (Value::Str(_) | Value::WideStr(_), _) => {
            text = a.str_code_points()?;
            FormatArg::Str(&text)
        }
        _ if spec.is_empty() => return Ok(Value::text(&a.str_code_points()?)),
        _ => {
            bail!(Type, "unsupported format string passed to {}.__format__", a.type_name())
        }
    };
    Ok(Value::text(&pytext::format_spec_u32(&arg, spec)?))
}

/// `a.name`, if there is an attribute of that name that is no method.
pub(super) fn get_attr(a: &Value, name: &str) -> Result<Option<Value>> {
    if a.is_numpy() {
        return arrays::get_attr(a, name);
    }
    if let Some(v) = times::get_attr(a, name) {
        return Ok(Some(v));
    }
    Ok(match (name, a.number()) {
        ("real", Some(WeakScalar::Complex(v))) => Some(Value::Float(v.re)),
        ("imag", Some(WeakScalar::Complex(v))) => Some(Value::Float(v.im)),
        ("real" | "numerator", Some(v @ WeakScalar::Int(_))) => Some(v.into()),
        ("real", Some(v)) => Some(v.into()),
        ("imag", Some(WeakScalar::Int(_))) => Some(Value::Int(0.into())),
        ("imag", Some(WeakScalar::Float(_))) => Some(Value::Float(0.0)),
        ("denominator", Some(WeakScalar::Int(_))) => Some(Value::Int(1.into())),
        _ => None,
    })
}
