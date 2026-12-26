//! `_rustynumpy`: the runtime made callable from Python, for the tests in `crates/python/tests`.
//! No part of NumPy.

use std::ffi::{c_int, c_long, c_ulong};
use std::mem::offset_of;
use std::sync::Mutex;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple, PyType};
use rustynumpy_core::dtype::{ByteOrder, DType, TypeNum};
use rustynumpy_core::dtype_ops::dtype_ops;
use rustynumpy_core::error::{Error, ErrorKind};
use rustynumpy_core::errstate as core_errstate;
use rustynumpy_core::object::{self, BinOp, CmpOp, MathFn, MethodCall, ObjectRef, UnOp};
use rustynumpy_core::warnings::{self as core_warnings, Category};
use rustynumpy_math::fpe::FpFlags;

use super::selftest_dtypes;
use super::table::{Entry, Module, class, function};
use crate::runtime::args::{
    any, boolean, index_or, int, int_from_index, long_long, not_no_value, number, optional,
    optional_boolean, required, sized_text, text as text_unit, text_or_none, truth, typed, unicode,
    with,
};
use crate::runtime::errors::to_python;
use crate::runtime::types::{Instance, Visit, data_unchecked, new_instance, vectorcall_call};
use crate::runtime::{
    Args, Member, Method, Object, OrCore, OrRaise, Payload, Property, StaticType, TypeBuilder,
    errstate, hooks, imports, objects, pyint, slot, text,
};
use crate::{parse_args, parse_tuple};

/// The module.
pub static MODULE: Module = Module::new(c"_rustynumpy", &[ENTRIES]);

static ENTRIES: &[Entry] = &[
    function(Method::fastcall_keywords(c"argmax", argmax)),
    function(Method::fastcall_keywords(c"converters", converters)),
    function(Method::varargs_keywords(c"frompyfunc", frompyfunc)),
    function(Method::varargs_keywords(c"tofile", tofile)),
    function(Method::varargs_keywords(c"format_longfloat", format_longfloat)),
    function(Method::varargs(c"typed_and_none", typed_and_none)),
    function(Method::varargs(c"other_units", other_units)),
    function(Method::varargs(c"nested", nested)),
    function(Method::varargs(c"raise_core", raise_core)),
    function(Method::varargs(c"raise_axis", raise_axis)),
    function(Method::one_arg(c"encode_ascii", encode_ascii)),
    function(Method::one_arg(c"round_trip", round_trip)),
    function(Method::varargs(c"raise_from", raise_from)),
    function(Method::varargs(c"warn", warn)),
    function(Method::varargs(c"report", report)),
    function(Method::no_args(c"errstate", current_errstate)),
    function(Method::fastcall(c"binary", binary)),
    function(Method::fastcall(c"compare", compare)),
    function(Method::fastcall(c"unary", unary)),
    function(Method::fastcall(c"math", math)),
    function(Method::fastcall(c"call_method", call_method)),
    function(Method::one_arg(c"object_argmax", object_argmax)),
    function(Method::one_arg(c"describe", describe)),
    function(Method::fastcall(c"load", load)),
    function(Method::fastcall(c"store", store)),
    function(Method::one_arg(c"pyint", round_pyint)),
    function(Method::one_arg(c"code_points", code_points)),
    function(Method::fastcall(c"short_repr", short_repr)),
    function(Method::one_arg(c"entry_point", entry_point)),
    function(Method::no_args(c"not_none", |module| imports::NO_VALUE.get(module.py()).cloned())),
    function(Method::no_args(c"panic", |_| panic!("no reason"))),
    function(Method::one_arg(c"derive_node", derive_node)),
    function(Method::one_arg(c"use_fakes", use_fakes)),
    function(Method::fastcall(c"set_base", set_base)),
    function(Method::fastcall(c"set_writeback_base", set_writeback_base)),
    function(Method::one_arg(c"resolve_writeback", resolve_writeback)),
    function(Method::one_arg(c"discard_writeback", discard_writeback)),
    function(Method::one_arg(c"register_fraction", selftest_dtypes::register_fraction)),
    function(Method::no_args(c"scaled_dtype", selftest_dtypes::scaled_dtype)),
    class(c"Node", &NODE),
];

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

// ---------------------------------------------------------------------------------------------
// arguments

/// The arguments of `ndarray.argmax`.
fn argmax<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = args.py();
    parse_args!(args, "argmax", axis: "|axis" ? any, out: "|out" ? any, keepdims: "$keepdims" ? any);
    Ok((axis, out, keepdims).into_pyobject(py)?.into_any())
}

/// One argument for each converter, all optional.
fn converters<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = args.py();
    parse_args!(args, "converters",
        a: "|boolean" ? boolean,
        b: "|optional_boolean" ? optional_boolean,
        c: "|int" ? int,
        d: "|int_from_index" ? int_from_index,
        e: "$index_or" ? |o| index_or(o, "an index please"),
        f: "$not_no_value" ? not_no_value,
        g: "$default" => int; 7,
    );
    Ok((a, b.flatten(), c, d, e, f.flatten().cloned(), g).into_pyobject(py)?.into_any())
}

fn frompyfunc<'py>(
    _: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"Oii|$O:frompyfunc",
        [c"", c"nin", c"nout", c"identity"],
        func: required(), nin: number(0 as c_int), nout: number(0 as c_int), identity: optional());
    Ok((func, nin, nout, identity).into_pyobject(args.py())?.into_any())
}

fn tofile<'py>(
    _: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = args.py();
    parse_tuple!(args, kwargs, c"O|ss:tofile", [c"file", c"sep", c"format"],
        file: required(), sep: text_unit(), format: text_unit());
    let text = |t: Option<&std::ffi::CStr>| t.map(|t| t.to_string_lossy().into_owned());
    Ok((file, text(sep), text(format)).into_pyobject(py)?.into_any())
}

fn format_longfloat<'py>(
    _: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OI:format_longfloat", [c"x", c"precision"],
        x: required(), precision: number(0u32));
    Ok((x, precision).into_pyobject(args.py())?.into_any())
}

fn typed_and_none<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let node = NODE.get(args.py())?;
    parse_tuple!(args, c"O!|zOO&:typed_and_none", node: typed(&node), text: text_or_none(),
        rest: optional(), length: with(|o| o.len()));
    let text = text.map(|t| t.to_string_lossy().into_owned());
    Ok((node, text, rest, length).into_pyobject(args.py())?.into_any())
}

fn other_units<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"(kL)s#U|pfl:other_units", a: number(0 as c_ulong), b: long_long(0),
        text: sized_text(), string: unicode(), flag: truth(true), float: number(0.5f32),
        long: number(-1 as c_long));
    Ok((a, b, text, string, flag, float, long).into_pyobject(args.py())?.into_any())
}

/// `nested((object, text), number)`, with borrowed variables that are read after the parser returns.
fn nested<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"(Os)|i:nested", object: required(), text: text_unit(), number: number(0 as c_int));
    let text = text.map(|t| t.to_string_lossy().into_owned());
    Ok((object, text, number).into_pyobject(args.py())?.into_any())
}

// ---------------------------------------------------------------------------------------------
// errors, warnings, error states

const KINDS: &[ErrorKind] = {
    use ErrorKind::*;
    &[
        Value,
        Type,
        Index,
        Key,
        Attribute,
        Name,
        Axis,
        ZeroDivision,
        Overflow,
        FloatingPoint,
        Memory,
        NotImplemented,
        Runtime,
        Recursion,
        Buffer,
        Os,
        FileNotFound,
        Eof,
        Lookup,
        Syntax,
        System,
        StopIteration,
        UnicodeEncode,
        UnicodeDecode,
        Assertion,
        BadZipFile,
        Zlib,
        LinAlg,
        Mask,
        MaskedArray,
        PolyDomain,
        Converter,
        ConverterLock,
        TooHard,
        DTypePromotion,
        UFuncNoLoop,
        UFuncBinaryResolution,
        UFuncInputCasting,
        UFuncOutputCasting,
        Warning,
    ]
};

/// `raise_core(name, message)`: raise the error of the core crate that has this name in Python.
fn raise_core<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let (name, message): (String, String) = args.extract()?;
    let kind = KINDS.iter().find(|k| k.python_name() == name);
    let kind = kind.ok_or_else(|| PyKeyError::new_err(name))?;
    Err(Error::new(*kind, message)).or_raise()
}

fn raise_axis<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let (axis, ndim, prefix): (isize, usize, Option<String>) = args.extract()?;
    Err(Error::axis(axis, ndim, prefix.as_deref())).or_raise()
}

fn encode_ascii<'py>(_: &Object<'py>, object: &Object<'py>) -> PyResult<Object<'py>> {
    let points: Vec<u32> = object.extract()?;
    Err(Error::unicode_encode("ascii", &points, 1, 2, "ordinal not in range(128)")).or_raise()
}

/// Carry an exception through the core crates.
fn round_trip<'py>(_: &Object<'py>, exception: &Object<'py>) -> PyResult<Object<'py>> {
    Err(PyErr::from_value(exception.clone())).or_core().or_raise()
}

/// `raise_from(message, cause)`: a `TypeError` with a cause, made in the core crates.
fn raise_from<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let (message, cause): (String, Object<'py>) = args.extract()?;
    let cause = Error::foreign(PyErr::from_value(cause));
    Err(Error::type_(message).with_cause(Error::value("between").with_cause(cause))).or_raise()
}

/// `warn(category, message)` as the core crates do it.
fn warn<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let (name, message): (String, String) = args.extract()?;
    let categories = [
        Category::Runtime,
        Category::Deprecation,
        Category::PendingDeprecation,
        Category::Future,
        Category::User,
        Category::Import,
        Category::Complex,
        Category::VisibleDeprecation,
        Category::Rank,
        Category::Conversion,
    ];
    let category = categories.into_iter().find(|c| c.python_name() == name);
    core_warnings::warn(category.ok_or_else(|| PyKeyError::new_err(name))?, &message).or_raise()?;
    none(args.py())
}

/// `report(name, flags)`: what a ufunc does with floating point errors.
fn report<'py>(_: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let (name, flags): (String, u8) = args.extract()?;
    core_errstate::report(&name, FpFlags::from_bits_truncate(flags)).or_raise()?;
    none(args.py())
}

/// The error state as the core crates see it: `(divide, over, under, invalid, bufsize)`
fn current_errstate<'py>(module: &Object<'py>) -> PyResult<Object<'py>> {
    let py = module.py();
    let state = core_errstate::current().or_raise()?;
    let modes = [state.divide, state.over, state.under, state.invalid].map(|m| m.as_str());
    Ok((modes, errstate::bufsize(py)?).into_pyobject(py)?.into_any())
}

// ---------------------------------------------------------------------------------------------
// objects

fn arguments<'a, 'py, const N: usize>(args: &'a [Object<'py>]) -> PyResult<&'a [Object<'py>; N]> {
    args.try_into().map_err(|_| PyTypeError::new_err(format!("{N} arguments expected")))
}

fn element(object: &Object<'_>) -> ObjectRef {
    objects::to_element(object.clone())
}

fn binary<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [name, a, b] = arguments(args)?;
    let name: String = name.extract()?;
    let op = match name.as_str() {
        "add" => BinOp::Add,
        "sub" => BinOp::Sub,
        "mul" => BinOp::Mul,
        "truediv" => BinOp::TrueDiv,
        "floordiv" => BinOp::FloorDiv,
        "mod" => BinOp::Mod,
        "divmod" => BinOp::DivMod,
        "pow" => BinOp::Pow,
        "lshift" => BinOp::LShift,
        "rshift" => BinOp::RShift,
        "and_" => BinOp::And,
        "or_" => BinOp::Or,
        "xor" => BinOp::Xor,
        "matmul" => BinOp::MatMul,
        _ => return Err(PyKeyError::new_err(name)),
    };
    let result = object::runtime().binary(op, &element(a), &element(b)).or_raise()?;
    Ok(objects::from_element(module.py(), result))
}

fn compare<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [name, a, b] = arguments(args)?;
    let name: String = name.extract()?;
    let op = match name.as_str() {
        "lt" => CmpOp::Lt,
        "le" => CmpOp::Le,
        "eq" => CmpOp::Eq,
        "ne" => CmpOp::Ne,
        "gt" => CmpOp::Gt,
        "ge" => CmpOp::Ge,
        _ => return Err(PyKeyError::new_err(name)),
    };
    let result = object::runtime().compare(op, &element(a), &element(b)).or_raise()?;
    Ok(objects::from_element(module.py(), result))
}

fn unary<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [name, a] = arguments(args)?;
    let name: String = name.extract()?;
    let op = match name.as_str() {
        "neg" => UnOp::Neg,
        "pos" => UnOp::Pos,
        "abs" => UnOp::Abs,
        "invert" => UnOp::Invert,
        _ => return Err(PyKeyError::new_err(name)),
    };
    let result = object::runtime().unary(op, &element(a)).or_raise()?;
    Ok(objects::from_element(module.py(), result))
}

fn math<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [name, args @ ..] = args else {
        return Err(PyTypeError::new_err("a name expected"));
    };
    let name: String = name.extract()?;
    let (f, count) = match name.as_str() {
        "floor" => (MathFn::Floor, 1),
        "ceil" => (MathFn::Ceil, 1),
        "trunc" => (MathFn::Trunc, 1),
        "gcd" => (MathFn::Gcd, 2),
        _ => return Err(PyKeyError::new_err(name)),
    };
    if args.len() != count {
        return Err(PyTypeError::new_err(format!("{count} arguments expected")));
    }
    let args: Vec<ObjectRef> = args.iter().map(element).collect();
    let args: Vec<&ObjectRef> = args.iter().collect();
    let result = object::runtime().math(f, &args).or_raise()?;
    Ok(objects::from_element(module.py(), result))
}

/// `call_method(object, name, *args)`: the result in a tuple, the exception of a missing attribute, or
/// the name of the type if it is no function.
fn call_method<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let py = module.py();
    let [object, name, args @ ..] = args else {
        return Err(PyTypeError::new_err("an object and a name expected"));
    };
    let args: Vec<ObjectRef> = args.iter().map(element).collect();
    let args: Vec<&ObjectRef> = args.iter().collect();
    let name: String = name.extract()?;
    let runtime = object::runtime();
    match runtime.call_method(&element(object), &name, &args).or_raise()? {
        MethodCall::Returned(result) => {
            Ok((objects::from_element(py, result),).into_pyobject(py)?.into_any())
        }
        MethodCall::NoAttribute(error) => {
            Ok(to_python(py, error).into_value(py).into_bound(py).into_any())
        }
        MethodCall::NotCallable(name) => Ok(PyString::new(py, &name).into_any()),
    }
}

/// `argmax` of an array of objects. An ellipsis stands for memory that never got an object.
fn object_argmax<'py>(_: &Object<'py>, objects: &Object<'py>) -> PyResult<Object<'py>> {
    let py = objects.py();
    let objects: Vec<Object<'py>> = objects.extract()?;
    let is_missing = |o: &Object<'py>| o.is(py.Ellipsis());
    let elements = objects.iter().map(|o| if is_missing(o) { ObjectRef::NONE } else { element(o) });
    let elements: Vec<ObjectRef> = elements.collect();
    let argmax = dtype_ops(&DType::OBJECT).argmax.expect("objects have an order");
    // SAFETY: an `ObjectRef` has the layout of an element.
    let index = unsafe {
        argmax(
            &DType::OBJECT,
            elements.as_ptr().cast(),
            size_of::<ObjectRef>() as isize,
            elements.len(),
        )
    };
    Ok(index.or_raise()?.into_pyobject(py)?.into_any())
}

/// `(type name, truth, hash, repr, str)`
fn describe<'py>(_: &Object<'py>, object: &Object<'py>) -> PyResult<Object<'py>> {
    let element = element(object);
    let runtime = object::runtime();
    Ok((
        runtime.type_name(&element),
        runtime.is_true(&element).or_raise()?,
        runtime.hash(&element).or_raise()?,
        runtime.repr(&element).or_raise()?,
        runtime.str(&element).or_raise()?,
    )
        .into_pyobject(object.py())?
        .into_any())
}

/// The dtype for a type character, after `>` in the other byte order.
fn dtype(name: &Object<'_>) -> PyResult<DType> {
    let name: String = name.extract()?;
    let (swapped, char) = match name.strip_prefix('>') {
        Some(char) => (true, char),
        None => (false, name.as_str()),
    };
    let num = (0..24).filter_map(TypeNum::from_num).find(|n| char == n.char().to_string());
    let dtype = DType::builtin(num.ok_or_else(|| PyKeyError::new_err(name.clone()))?);
    Ok(if swapped { dtype.with_byteorder(ByteOrder::Swapped) } else { dtype })
}

/// `load(char, bytes)`: the object for an element.
fn load<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [name, bytes] = arguments(args)?;
    let dtype = dtype(name)?;
    let bytes: Vec<u8> = bytes.extract()?;
    if bytes.len() != dtype.itemsize() || dtype.num() == TypeNum::Object {
        return Err(PyValueError::new_err("wrong size"));
    }
    // SAFETY: any bytes are a number.
    let result = unsafe { object::runtime().load(&dtype, bytes.as_ptr()) }.or_raise()?;
    Ok(objects::from_element(module.py(), result))
}

/// `store(char, object)`: the bytes of the element.
fn store<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [name, object] = arguments(args)?;
    let dtype = dtype(name)?;
    if dtype.num() == TypeNum::Object {
        return Err(PyValueError::new_err("not for objects"));
    }
    let mut bytes = vec![0u8; dtype.itemsize()];
    // SAFETY: there is room for one element.
    unsafe { object::runtime().store(&element(object), &dtype, bytes.as_mut_ptr()) }.or_raise()?;
    Ok(PyBytes::new(module.py(), &bytes).into_any())
}

fn round_pyint<'py>(_: &Object<'py>, value: &Object<'py>) -> PyResult<Object<'py>> {
    pyint::to_python(value.py(), &pyint::from_index(value)?)
}

/// A string from its code points, which can be surrogates.
fn code_points<'py>(_: &Object<'py>, points: &Object<'py>) -> PyResult<Object<'py>> {
    text::from_code_points(points.py(), &points.extract::<Vec<u32>>()?)
}

fn short_repr<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [object, limit] = arguments(args)?;
    let text = text::short_repr(object, limit.extract()?)?;
    Ok(text.into_pyobject(module.py())?.into_any())
}

fn entry_point<'py>(_: &Object<'py>, name: &Object<'py>) -> PyResult<Object<'py>> {
    imports::entry_point(name.py(), &name.extract::<String>()?)
}

/// Derive a type with the payload of `Node` from `object`, a type.
fn derive_node<'py>(_: &Object<'py>, base: &Object<'py>) -> PyResult<Object<'py>> {
    let ty = TypeBuilder::new(c"_rustynumpy.Derived").base(base.cast::<PyType>()?);
    Ok(ty.instances_of::<Node>().build(base.py())?.into_any())
}

/// The namespace that [`use_fakes`] got.
static FAKES: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn is_fake(object: &Object<'_>, class: &str) -> bool {
    let py = object.py();
    let class = FAKES.get(py).and_then(|fakes| fakes.bind(py).getattr(class).ok());
    class.is_some_and(|class| object.is_instance(&class).unwrap_or(false))
}

/// `use_fakes(namespace)`: until the end of the process its `Array` and `Bool` stand in for `ndarray`
/// and `numpy.bool`. An `Array` has the attributes `ndim` and `scalar`.
fn use_fakes<'py>(_: &Object<'py>, namespace: &Object<'py>) -> PyResult<Object<'py>> {
    let _ = FAKES.set(namespace.py(), namespace.clone().unbind());
    hooks::ARRAY_NDIM.set(|o| {
        if !is_fake(o, "Array") {
            return None;
        }
        o.getattr("ndim").ok()?.extract().ok()
    });
    hooks::ARRAY_SCALAR.set(|o| o.getattr("scalar"));
    hooks::IS_BOOL_SCALAR.set(|o| is_fake(o, "Bool"));
    none(namespace.py())
}

// ---------------------------------------------------------------------------------------------
// the base objects of arrays

fn set_base<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [array, base] = arguments(args)?;
    crate::array::set_base(array, base.clone())?;
    none(module.py())
}

fn set_writeback_base<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [copy, original] = arguments(args)?;
    crate::array::set_writeback_base(copy, original)?;
    none(module.py())
}

fn resolve_writeback<'py>(_: &Object<'py>, copy: &Object<'py>) -> PyResult<Object<'py>> {
    let done = crate::array::resolve_writeback(copy)?;
    Ok(done.into_pyobject(copy.py())?.to_owned().into_any())
}

fn discard_writeback<'py>(_: &Object<'py>, copy: &Object<'py>) -> PyResult<Object<'py>> {
    crate::array::discard_writeback(copy);
    none(copy.py())
}

// ---------------------------------------------------------------------------------------------
// a type with everything

struct Node {
    weakrefs: *mut ffi::PyObject,
    dict: *mut ffi::PyObject,
    vectorcall: Option<ffi::vectorcallfunc>,
    number: c_int,
    children: Mutex<Vec<Py<PyAny>>>,
    bytes: Box<[u8]>,
}

// SAFETY: `NODE` is built with `instances_of::<Node>()`, and the offsets are those of the fields.
unsafe impl Payload for Node {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &NODE;
    const WEAKREFS: Option<usize> = Some(offset_of!(Node, weakrefs));
    const DICT: Option<usize> = Some(offset_of!(Node, dict));
    const VECTORCALL: Option<usize> = Some(offset_of!(Node, vectorcall));
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        // The collector only runs while no other code does, so nobody holds the lock.
        if let Ok(children) = self.children.try_lock() {
            for child in children.iter() {
                visit.object(child);
            }
        }
    }
    fn clear(&self) {
        let children = std::mem::take(&mut *self.children.lock().unwrap());
        drop(children);
    }
}

static NODE: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"_rustynumpy.Node")
        .instances_of::<Node>()
        .subclassable()
        .slots(&[
            slot::tp_new(node_new),
            vectorcall_call(),
            slot::tp_repr(|slf| {
                let node = node(slf);
                let text =
                    format!("Node({}, {})", node.number, node.children.lock().unwrap().len());
                Ok(PyString::new(slf.py(), &text).into_any())
            }),
            slot::nb_add(|a, b| {
                if !NODE.is_instance(a) || !NODE.is_instance(b) {
                    return Ok(a.py().NotImplemented().into_bound(a.py()));
                }
                make_node(a.py(), None, node(a).number + node(b).number)
            }),
            slot::nb_power(|a, b, modulus| {
                PyTuple::new(a.py(), [a, b, modulus]).map(Bound::into_any)
            }),
            slot::nb_bool(|slf| Ok(node(slf).number != 0)),
            slot::nb_int(|slf| Ok(node(slf).number.into_pyobject(slf.py())?.into_any())),
            slot::tp_hash(|slf| Ok(node(slf).number as isize)),
            slot::tp_richcompare(|a, b, op| {
                let py = a.py();
                if !NODE.is_instance(b) || (op != ffi::Py_EQ && op != ffi::Py_NE) {
                    return Ok(py.NotImplemented().into_bound(py));
                }
                let equal = node(a).number == node(b).number;
                Ok((equal == (op == ffi::Py_EQ)).into_pyobject(py)?.to_owned().into_any())
            }),
            slot::mp_length(|slf| Ok(node(slf).children.lock().unwrap().len() as isize)),
            slot::sq_item(|slf, i| {
                let children = node(slf).children.lock().unwrap();
                match usize::try_from(i).ok().and_then(|i| children.get(i)) {
                    Some(child) => Ok(child.bind(slf.py()).clone()),
                    None => Err(pyo3::exceptions::PyIndexError::new_err("no such child")),
                }
            }),
            slot::mp_subscript(|slf, key| Ok((slf, key).into_pyobject(slf.py())?.into_any())),
            slot::mp_ass_subscript(|slf, key, value| match value {
                Some(value) => slf.setattr(key.cast::<PyString>()?, value),
                None => slf.delattr(key.cast::<PyString>()?),
            }),
            slot::sq_contains(|slf, key| {
                let children = node(slf).children.lock().unwrap();
                Ok(children.iter().any(|c| c.is(key)))
            }),
            slot::bf_getbuffer(|slf, view, flags| {
                let bytes = &node(slf).bytes;
                // SAFETY: the bytes live as long as the object, which the view keeps alive.
                let failed = unsafe {
                    ffi::PyBuffer_FillInfo(
                        view,
                        slf.as_ptr(),
                        bytes.as_ptr().cast_mut().cast(),
                        bytes.len() as isize,
                        1,
                        flags,
                    )
                };
                if failed < 0 { Err(PyErr::fetch(slf.py())) } else { Ok(()) }
            }),
        ])
        .methods(&[
            Method::fastcall_keywords(c"fastcall_keywords", |slf, args| {
                let keywords = PyDict::new(slf.py());
                for (name, value) in args.keywords() {
                    keywords.set_item(name, value)?;
                }
                let positional = PyTuple::new(slf.py(), args.positional())?;
                Ok((slf, positional, keywords).into_pyobject(slf.py())?.into_any())
            }),
            Method::fastcall(c"fastcall", |slf, args| {
                Ok((slf, PyTuple::new(slf.py(), args)?).into_pyobject(slf.py())?.into_any())
            }),
            Method::varargs_keywords(c"varargs_keywords", |slf, args, kwargs| {
                Ok((slf, args, kwargs).into_pyobject(slf.py())?.into_any())
            }),
            Method::varargs(c"varargs", |slf, args| {
                Ok((slf, args).into_pyobject(slf.py())?.into_any())
            }),
            Method::one_arg(c"add", |slf, child| {
                node(slf).children.lock().unwrap().push(child.clone().unbind());
                none(slf.py())
            })
            .doc(c"add($self, child, /)\n--\n\nAdd a child."),
            Method::no_args(c"children", |slf| {
                let children = node(slf).children.lock().unwrap();
                Ok(PyList::new(slf.py(), children.iter())?.into_any())
            }),
            Method::one_arg(c"from_number", |cls, value| {
                make_node(cls.py(), Some(cls.cast::<PyType>()?), value.extract()?)
            })
            .flags(ffi::METH_CLASS),
        ])
        .properties(&[
            Property::DICT,
            Property::read_only(c"double", |slf| {
                Ok((node(slf).number * 2).into_pyobject(slf.py())?.into_any())
            }),
            Property::new(
                c"first",
                |slf| match node(slf).children.lock().unwrap().first() {
                    Some(child) => Ok(child.bind(slf.py()).clone()),
                    None => none(slf.py()),
                },
                |slf, value| {
                    let Some(value) = value else {
                        return Err(PyTypeError::new_err("cannot delete the first child"));
                    };
                    let mut children = node(slf).children.lock().unwrap();
                    let old = if children.is_empty() { None } else { Some(children.remove(0)) };
                    children.insert(0, value.clone().unbind());
                    // The destructor can call back, so not while the lock is held.
                    drop(children);
                    drop(old);
                    Ok(())
                },
            )
            .doc(c"The first child."),
        ])
        // SAFETY: `number` is a C `int`.
        .members(&[unsafe {
            Member::read_only(
                c"number",
                ffi::Py_T_INT,
                Instance::<Node>::DATA + offset_of!(Node, number),
            )
        }])
        .build(py)
});

fn node<'a>(slf: &'a Object<'_>) -> &'a Node {
    // SAFETY: only called with instances.
    unsafe { data_unchecked::<Node>(slf) }
}

fn make_node<'py>(
    py: Python<'py>,
    cls: Option<&Bound<'py, PyType>>,
    number: c_int,
) -> PyResult<Object<'py>> {
    let data = Node {
        weakrefs: std::ptr::null_mut(),
        dict: std::ptr::null_mut(),
        vectorcall: Some(crate::runtime::call::vectorcall_of(node_call)),
        number,
        children: Mutex::default(),
        bytes: number.to_le_bytes().into(),
    };
    new_instance(py, cls, data)
}

fn node_new<'py>(
    cls: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|i:Node", [c"number"], number: number(0 as c_int));
    make_node(cls.py(), Some(cls), number)
}

fn node_call<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let names = args.keywords().map(|(name, _)| name.clone()).collect::<Vec<_>>();
    let count = args.positional().len();
    Ok((slf, count, PyList::new(slf.py(), names)?).into_pyobject(slf.py())?.into_any())
}
