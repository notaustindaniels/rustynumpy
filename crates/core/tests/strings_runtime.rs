//! Functions of `numpy.char` that make or take objects: arrays of lists, and elements whose
//! methods the object runtime calls.

use rustynumpy_core::dtype::{DType, Metadata};
use rustynumpy_core::object::value::{Value as Object, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::{Result, Scalar, bail};
use rustynumpy_testkit::golden;

#[path = "strings/calls.rs"]
mod calls;

/// The default runtime with the few operations of Python that strings need.
struct Runtime;

/// The value of an object.
fn value(o: &ObjectRef) -> &Object {
    // SAFETY: all objects here are values of the default runtime.
    unsafe { Object::from_ref(o) }
}

fn text(s: &[u32]) -> Object {
    Object::Str(s.iter().map(|&c| char::from_u32(c).unwrap()).collect())
}

fn integer(o: &ObjectRef) -> i128 {
    match value(o) {
        Object::Int(i) => i.to_string().parse().unwrap(),
        other => panic!("{other:?} is no integer"),
    }
}

/// The objects of plain scalars.
fn value_of(scalar: &Scalar) -> Result<Object> {
    Ok(match scalar {
        Scalar::Str(s) => text(s),
        Scalar::Bytes(b) => Object::Bytes(b.clone()),
        Scalar::Bool(b) => Object::Bool(*b),
        Scalar::I64(i) => Object::Int((*i).into()),
        Scalar::U64(i) => Object::Int((*i).into()),
        Scalar::F64(x) => Object::Float(*x),
        Scalar::C128(z) => Object::Complex(*z),
        other => bail!(NotImplemented, "objects from {other:?}"),
    })
}

/// `format % value` for formats like `%s`.
fn format(format: &Object, arg: &ObjectRef) -> Result<Object> {
    let is_text = matches!(format, Object::Str(_));
    let bytes = match format {
        Object::Str(s) => s.as_bytes(),
        Object::Bytes(b) => b,
        _ => bail!(Type, "not a format"),
    };
    let mut args = match value(arg) {
        Object::Tuple(items) => items.clone(),
        other => vec![other.clone()],
    }
    .into_iter();
    let mut out = Vec::new();
    let mut rest = bytes.iter();
    while let Some(&c) = rest.next() {
        if c != b'%' {
            out.push(c);
            continue;
        }
        let kind = rest.next().unwrap();
        let Some(arg) = args.next() else {
            bail!(Type, "not enough arguments for format string");
        };
        let arg = ObjectRef::from(arg);
        match (kind, value(&arg)) {
            (b's', Object::Bytes(b)) if !is_text => out.extend_from_slice(b),
            (b's', _) if is_text => out.extend(ValueRuntime.str(&arg)?.bytes()),
            (b's', _) => bail!(
                Type,
                "%b requires a bytes-like object, or an object that implements __bytes__, not '{}'",
                ValueRuntime.type_name(&arg)
            ),
            (b'r', _) if is_text => out.extend(ValueRuntime.repr(&arg)?.bytes()),
            _ => out.extend(ascii(&ValueRuntime.repr(&arg)?).bytes()),
        }
    }
    if args.next().is_some() {
        let what = if is_text { "string" } else { "bytes" };
        bail!(Type, "not all arguments converted during {what} formatting");
    }
    Ok(if is_text { Object::Str(String::from_utf8(out).unwrap()) } else { Object::Bytes(out) })
}

fn ascii(text: &str) -> String {
    text.replace('\u{e9}', "\\xe9")
}

/// `text.split(*args)`, ...
fn split(text: &Object, name: &str, args: &[&ObjectRef]) -> Result<ObjectRef> {
    let is_text = matches!(text, Object::Str(_));
    let bytes = |o: &Object| match o {
        Object::Str(s) => s.as_bytes().to_vec(),
        Object::Bytes(b) => b.clone(),
        _ => Vec::new(),
    };
    let sep = match value(args[0]) {
        Object::None => None,
        sep if matches!(sep, Object::Str(_)) == is_text && !matches!(sep, Object::Int(_)) => {
            Some(bytes(sep))
        }
        _ if is_text => {
            bail!(Type, "must be str or None, not {}", ValueRuntime.type_name(args[0]))
        }
        _ => {
            let found = ValueRuntime.type_name(args[0]);
            bail!(Type, "a bytes-like object is required, not '{found}'")
        }
    };
    let max = match args.get(1).map(|max| value(max)) {
        None => usize::MAX,
        Some(Object::Int(i)) => match i.as_i64() {
            Some(i) => usize::try_from(i).unwrap_or(usize::MAX),
            None => bail!(Overflow, "Python int too large to convert to C ssize_t"),
        },
        Some(_) => {
            let found = ValueRuntime.type_name(args[1]);
            bail!(Type, "'{found}' object cannot be interpreted as an integer")
        }
    };
    let text = String::from_utf8(bytes(text)).unwrap();
    let sep = String::from_utf8(sep.unwrap_or(b" ".into())).unwrap();
    let mut parts: Vec<&str> = match name {
        "split" => text.splitn(max.saturating_add(1), &sep).collect(),
        _ => text.rsplitn(max.saturating_add(1), &sep).collect(),
    };
    if name == "rsplit" {
        parts.reverse();
    }
    let part = |s: &str| match is_text {
        true => Object::Str(s.to_owned()),
        false => Object::Bytes(s.as_bytes().to_vec()),
    };
    Ok(Object::List(parts.into_iter().map(part).collect()).into())
}

/// Only the errors, as NumPy cannot use the results.
fn join(sep: &Object, seq: &ObjectRef) -> Result<ObjectRef> {
    let is_text = matches!(sep, Object::Str(_));
    let items = match value(seq) {
        Object::List(items) => items.clone(),
        Object::Str(s) if is_text => return Ok(Object::Str(s.clone()).into()),
        Object::Bytes(b) => b.iter().map(|&c| Object::Int(c.into())).collect(),
        _ => bail!(Type, "can only join an iterable"),
    };
    for (i, item) in items.into_iter().enumerate() {
        let (fits, expected) = match is_text {
            true => (matches!(item, Object::Str(_)), "str instance"),
            false => (matches!(item, Object::Bytes(_)), "a bytes-like object"),
        };
        if !fits {
            let found = ValueRuntime.type_name(&item.into());
            bail!(Type, "sequence item {i}: expected {expected}, {found} found");
        }
    }
    Ok(sep.clone().into())
}

// SAFETY: the objects are those of the default runtime, which counts their references.
unsafe impl ObjectRuntime for Runtime {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { ValueRuntime.incref(o) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { ValueRuntime.decref(o) }
    }
    fn has_values(&self) -> bool {
        true
    }
    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        match op {
            BinOp::Mod => format(value(a), b).map(ObjectRef::from),
            // What large integers are put together with.
            BinOp::Mul => Ok(Object::Int((integer(a) * integer(b)).into()).into()),
            BinOp::Add => Ok(Object::Int((integer(a) + integer(b)).into()).into()),
            BinOp::Sub => Ok(Object::Int((integer(a) - integer(b)).into()).into()),
            _ => ValueRuntime.binary(op, a, b),
        }
    }
    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.unary(op, a)
    }
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.compare(op, a, b)
    }
    fn call_method(&self, a: &ObjectRef, name: &str, args: &[&ObjectRef]) -> Result<MethodCall> {
        match name {
            "split" | "rsplit" => split(value(a), name, args).map(MethodCall::Returned),
            "join" => join(value(a), args[0]).map(MethodCall::Returned),
            _ => ValueRuntime.call_method(a, name, args),
        }
    }
    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef> {
        ValueRuntime.math(f, args)
    }
    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>> {
        ValueRuntime.get_attr(a, name)
    }
    fn type_name(&self, a: &ObjectRef) -> String {
        ValueRuntime.type_name(a)
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        Ok(!matches!(value(a), Object::None))
    }
    fn hash(&self, a: &ObjectRef) -> Result<i64> {
        ValueRuntime.hash(a)
    }
    fn repr(&self, a: &ObjectRef) -> Result<String> {
        ValueRuntime.repr(a)
    }
    fn str(&self, a: &ObjectRef) -> Result<String> {
        ValueRuntime.str(a)
    }
    fn from_scalar(&self, scalar: &Scalar) -> Result<ObjectRef> {
        value_of(scalar).map(ObjectRef::from)
    }
    fn sequence(&self, items: Vec<ObjectRef>, is_tuple: bool) -> Result<ObjectRef> {
        ValueRuntime.sequence(items, is_tuple)
    }
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        // SAFETY: as for this method.
        unsafe { ValueRuntime.load(dtype, src) }
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        // SAFETY: as for this method.
        unsafe { ValueRuntime.store(a, dtype, dst) }
    }
    fn same_metadata(&self, a: &Metadata, b: &Metadata) -> bool {
        ValueRuntime.same_metadata(a, b)
    }
}

#[test]
fn lists() {
    set_runtime(&Runtime);
    golden!("strings_lists").layout().run(calls::chars);
}

#[test]
fn formatted_objects() {
    set_runtime(&Runtime);
    golden!("strings_objects").layout().run(calls::strings);
}
