//! Object elements that are Python objects: the [`ObjectRuntime`] of the extension.
//!
//! Sources: the object functions of `_core/src/umath/funcs.inc.src`, and `getitem`/`setitem` of
//! numbers in `_core/src/multiarray/arraytypes.c.src`. Elements that are not plain numbers go
//! through [`super::hooks`].
//!
//! Every method keeps its own references: Python code that runs meanwhile may replace the element
//! an operand was read from.

use pyo3::exceptions::{PyAttributeError, PyOverflowError, PyRecursionError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyFloat, PyInt as PythonInt, PyList, PyString, PyTuple,
};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, DTypeClass, Metadata, TypeNum};
use rustynumpy_core::element::{c64, c128, f16};
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::errstate;
use rustynumpy_core::object::{
    self, BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp,
};
use rustynumpy_core::scalar::Scalar;
use rustynumpy_math::fpe::FpFlags;

use super::call::Object;
use super::errors::{OrCore, OrRaise, caused_by};
use super::{hooks, imports, text};
use crate::coerce::pack;

/// Elements are `PyObject*`.
struct PythonRuntime;

/// Make object arrays hold Python objects. Can be called again.
pub(super) fn install() -> PyResult<()> {
    static RUNTIME: PythonRuntime = PythonRuntime;
    static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *INSTALLED.get_or_init(|| object::set_runtime(&RUNTIME)) {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "objects were used before the module started",
        ))
    }
}

/// An element that owns `object`.
#[inline]
pub fn to_element(object: Object<'_>) -> ObjectRef {
    // SAFETY: the reference is given to the element.
    unsafe { ObjectRef::from_owned(object.into_ptr().cast()) }
}

/// The object an element holds; `None` for null.
#[inline]
pub fn from_element<'py>(py: Python<'py>, element: ObjectRef) -> Object<'py> {
    let raw = element.into_raw();
    if raw.is_null() {
        return py.None().into_bound(py);
    }
    // SAFETY: elements hold owned references.
    unsafe { Bound::from_owned_ptr(py, raw.cast()) }
}

/// The object an element holds, without taking it out.
#[inline]
pub fn borrow_element<'a, 'py>(
    py: Python<'py>,
    element: &'a ObjectRef,
) -> Borrowed<'a, 'py, PyAny> {
    // SAFETY: elements hold live objects.
    unsafe { Borrowed::from_ptr(py, pointer(element)) }
}

#[inline]
fn pointer(element: &ObjectRef) -> *mut ffi::PyObject {
    let raw = element.as_raw();
    // SAFETY: `Py_None` returns the address of a static object.
    if raw.is_null() { unsafe { ffi::Py_None() } } else { raw.cast() }
}

/// A new reference that a C function returned, or its exception.
///
/// # Safety
/// `raw` must be what a C function returned that reports errors as null.
unsafe fn result(py: Python<'_>, raw: *mut ffi::PyObject) -> Result<ObjectRef> {
    unsafe { Bound::from_owned_ptr_or_err(py, raw) }.map(to_element).or_core()
}

/// `a <op> b`
#[inline]
fn compare<'py>(py: Python<'py>, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> PyResult<Object<'py>> {
    let op = match op {
        CmpOp::Lt => ffi::Py_LT,
        CmpOp::Le => ffi::Py_LE,
        CmpOp::Eq => ffi::Py_EQ,
        CmpOp::Ne => ffi::Py_NE,
        CmpOp::Gt => ffi::Py_GT,
        CmpOp::Ge => ffi::Py_GE,
    };
    // SAFETY: the operands are live objects, and the function returns a new reference or null.
    unsafe {
        Bound::from_owned_ptr_or_err(py, ffi::PyObject_RichCompare(pointer(a), pointer(b), op))
    }
}

/// The token of a thread that uses elements. In contrast to [`Python::attach`] it costs nothing, which
/// matters for functions that are called for every element.
///
/// # Safety
/// There must be an element, or an array of them. The extension uses these only in threads that are
/// attached to the interpreter, and never detaches while it works with them.
#[inline]
unsafe fn attached<'py>() -> Python<'py> {
    unsafe { Python::assume_attached() }
}

// SAFETY: all methods are attached to the interpreter; those that are called for every element rely
// on their callers, see `attached`.
unsafe impl ObjectRuntime for PythonRuntime {
    #[inline]
    unsafe fn incref(&self, o: RawObject) {
        unsafe { ffi::Py_INCREF(o.cast()) }
    }
    #[inline]
    unsafe fn decref(&self, o: RawObject) {
        unsafe { ffi::Py_DECREF(o.cast()) }
    }

    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        let function = match op {
            BinOp::Add => ffi::PyNumber_Add,
            BinOp::Sub => ffi::PyNumber_Subtract,
            BinOp::Mul => ffi::PyNumber_Multiply,
            BinOp::TrueDiv => ffi::PyNumber_TrueDivide,
            BinOp::FloorDiv => ffi::PyNumber_FloorDivide,
            BinOp::Mod => ffi::PyNumber_Remainder,
            BinOp::DivMod => ffi::PyNumber_Divmod,
            BinOp::LShift => ffi::PyNumber_Lshift,
            BinOp::RShift => ffi::PyNumber_Rshift,
            BinOp::And => ffi::PyNumber_And,
            BinOp::Or => ffi::PyNumber_Or,
            BinOp::Xor => ffi::PyNumber_Xor,
            BinOp::MatMul => ffi::PyNumber_MatrixMultiply,
            BinOp::Pow => {
                // SAFETY: the operands are live objects.
                return unsafe {
                    result(attached(), ffi::PyNumber_Power(pointer(a), pointer(b), ffi::Py_None()))
                };
            }
        };
        // SAFETY: the operands are live objects.
        unsafe { result(attached(), function(pointer(a), pointer(b))) }
    }

    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef> {
        let function = match op {
            UnOp::Neg => ffi::PyNumber_Negative,
            UnOp::Pos => ffi::PyNumber_Positive,
            UnOp::Abs => ffi::PyNumber_Absolute,
            UnOp::Invert => ffi::PyNumber_Invert,
        };
        // SAFETY: a live object.
        unsafe { result(attached(), function(pointer(a))) }
    }

    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        // SAFETY: the operands are elements.
        compare(unsafe { attached() }, op, a, b).map(to_element).or_core()
    }
    fn compare_to_bool(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<bool> {
        // SAFETY: as above.
        compare(unsafe { attached() }, op, a, b).and_then(|result| result.is_truthy()).or_core()
    }

    fn call_method(&self, a: &ObjectRef, name: &str, args: &[&ObjectRef]) -> Result<MethodCall> {
        Python::attach(|py| {
            let method = match borrow_element(py, a).getattr(PyString::intern(py, name)) {
                Ok(method) if !method.is_callable() => {
                    return Ok(MethodCall::NotCallable(type_name(&method)));
                }
                Ok(method) => method,
                Err(error) => return Ok(MethodCall::NoAttribute(Error::foreign(error))),
            };
            let args = args.iter().map(|&a| borrow_element(py, a).to_owned());
            let args = pyo3::types::PyTuple::new(py, args.collect::<Vec<_>>())?;
            method.call1(args).map(|value| MethodCall::Returned(to_element(value)))
        })
        .or_core()
    }

    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef> {
        Python::attach(|py| {
            let object = |i: usize| borrow_element(py, args[i]);
            let one = |function: &'static imports::Import| function.get(py)?.call1((object(0),));
            match f {
                MathFn::Floor => one(&imports::MATH_FLOOR),
                MathFn::Ceil => one(&imports::MATH_CEIL),
                MathFn::Trunc => one(&imports::MATH_TRUNC),
                MathFn::Gcd => gcd(&object(0), &object(1)),
            }
            .map(to_element)
        })
        .or_core()
    }

    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>> {
        Python::attach(|py| Ok(attribute(&borrow_element(py, a), name)?.map(to_element))).or_core()
    }

    fn type_name(&self, a: &ObjectRef) -> String {
        Python::attach(|py| type_name(&borrow_element(py, a)))
    }

    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        // SAFETY: `a` is an element.
        borrow_element(unsafe { attached() }, a).is_truthy().or_core()
    }

    fn hash(&self, a: &ObjectRef) -> Result<i64> {
        Python::attach(|py| Ok(borrow_element(py, a).hash()? as i64)).or_core()
    }

    fn repr(&self, a: &ObjectRef) -> Result<String> {
        Python::attach(|py| Ok(text::lossy(&borrow_element(py, a).repr()?))).or_core()
    }

    fn str(&self, a: &ObjectRef) -> Result<String> {
        Python::attach(|py| Ok(text::lossy(&borrow_element(py, a).str()?))).or_core()
    }

    fn is_same(&self, a: &ObjectRef, b: &ObjectRef) -> bool {
        pointer(a) == pointer(b)
    }
    fn null_is_none(&self) -> bool {
        false
    }

    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        // SAFETY: the result is an element.
        natural_object(unsafe { attached() }, value).map(to_element).or_core()
    }

    fn from_numpy_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        if let Scalar::Object(object) = value {
            return Ok(object.clone());
        }
        let array = NdArray::from_scalar(value);
        Python::attach(|py| {
            let scalar = hooks::ARRAY_SCALAR.get().ok_or_else(|| not_ported("NumPy scalars"))?;
            Ok(to_element(scalar(&array_object(py, array)?)?))
        })
        .or_core()
    }

    fn from_array(&self, array: &NdArray) -> Result<ObjectRef> {
        Python::attach(|py| array_object(py, array.clone()).map(to_element)).or_core()
    }

    fn as_array(&self, a: &ObjectRef) -> Option<NdArray> {
        let handle = hooks::ARRAY_HANDLE.get()?;
        Python::attach(|py| handle(&borrow_element(py, a)))
    }

    fn sequence(&self, items: Vec<ObjectRef>, is_tuple: bool) -> Result<ObjectRef> {
        Python::attach(|py| {
            let items: Vec<_> = items.into_iter().map(|item| from_element(py, item)).collect();
            Ok(to_element(match is_tuple {
                true => PyTuple::new(py, items)?.into_any(),
                false => PyList::new(py, items)?.into_any(),
            }))
        })
        .or_core()
    }

    fn items(&self, a: &ObjectRef) -> Result<Option<Vec<ObjectRef>>> {
        Python::attach(|py| {
            let object = borrow_element(py, a);
            Ok(if let Ok(list) = object.cast::<PyList>() {
                Some(list.iter().map(to_element).collect())
            } else if let Ok(tuple) = object.cast::<PyTuple>() {
                Some(tuple.iter().map(to_element).collect())
            } else {
                None
            })
        })
    }

    fn discover_dtype(&self, a: &ObjectRef, to: DTypeClass) -> Result<DType> {
        Python::attach(|py| {
            let object = borrow_element(py, a);
            if let Some(discover) = hooks::DISCOVER_DTYPE.get() {
                return discover(&object, to);
            }
            let length = || match object.cast::<PyBytes>() {
                Ok(bytes) => Ok(bytes.as_bytes().len()),
                Err(_) => object.str()?.len(),
            };
            Ok(match to.type_num() {
                Some(TypeNum::String) => DType::bytes(length()?),
                Some(TypeNum::Unicode) => DType::str_(length()?),
                Some(TypeNum::Void | TypeNum::DateTime | TypeNum::TimeDelta) => {
                    return Err(not_ported("the dtype for objects of this type"));
                }
                _ => to.default_dtype(),
            })
        })
        .or_core()
    }

    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        // SAFETY: the element becomes an object.
        unsafe { load(attached(), dtype, src) }.map(to_element).or_core()
    }

    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        // SAFETY: `a` is an element.
        unsafe { pack::pack(&borrow_element(attached(), a), dtype, dst) }.or_core()
    }

    fn same_metadata(&self, a: &Metadata, b: &Metadata) -> bool {
        std::sync::Arc::ptr_eq(a, b)
            || hooks::SAME_METADATA.get().is_some_and(|same| Python::attach(|py| same(py, a, b)))
    }
    fn metadata_repr(&self, a: &Metadata) -> String {
        match hooks::METADATA_REPR.get() {
            Some(repr) => Python::attach(|py| repr(py, a)),
            None => "<object>".to_owned(),
        }
    }
}

/// `Py_TYPE(object)->tp_name`, which NumPy's messages show: with the module for types that are
/// written in C.
pub fn type_name(object: &Object<'_>) -> String {
    // SAFETY: every type has a name.
    unsafe {
        let name = (*ffi::Py_TYPE(object.as_ptr())).tp_name;
        std::ffi::CStr::from_ptr(name).to_string_lossy().into_owned()
    }
}

/// `getattr(object, name, None)`, but telling a missing attribute from `None`.
fn attribute<'py>(object: &Object<'py>, name: &str) -> PyResult<Option<Object<'py>>> {
    match object.getattr(PyString::intern(object.py(), name)) {
        Ok(value) => Ok(Some(value)),
        Err(e) if e.is_instance_of::<PyAttributeError>(object.py()) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `math.gcd(a, b)`, or Euclid's algorithm in Python for objects that are not integers
/// (`npy_ObjectGCD`).
fn gcd<'py>(a: &Object<'py>, b: &Object<'py>) -> PyResult<Object<'py>> {
    let py = a.py();
    if let Ok(result) = imports::MATH_GCD.get(py)?.call1((a, b)) {
        return Ok(result);
    }
    // `_gcd` has any sign; unlike `math.gcd` the caller gets the absolute value of it.
    imports::INTERNAL_GCD.get(py)?.call1((a, b))?.abs()
}

/// A `numpy.ndarray` for a handle.
fn array_object(py: Python<'_>, array: NdArray) -> PyResult<Object<'_>> {
    let make = hooks::ARRAY_OBJECT.get().ok_or_else(|| not_ported("arrays as elements"))?;
    make(py, array)
}

/// The `int`, `float`, `str`, ... for a constant.
pub fn natural_object<'py>(py: Python<'py>, value: &Scalar) -> PyResult<Object<'py>> {
    macro_rules! python {
        ($value:expr) => {
            Ok($value.into_pyobject(py)?.into_any())
        };
    }
    match value {
        Scalar::Bool(v) => Ok(PyBool::new(py, *v).to_owned().into_any()),
        Scalar::I8(v) => python!(*v),
        Scalar::U8(v) => python!(*v),
        Scalar::I16(v) => python!(*v),
        Scalar::U16(v) => python!(*v),
        Scalar::I32(v) => python!(*v),
        Scalar::U32(v) => python!(*v),
        Scalar::I64(v) | Scalar::LongLong(v) => python!(*v),
        Scalar::U64(v) | Scalar::ULongLong(v) => python!(*v),
        Scalar::F16(v) => Ok(PyFloat::new(py, v.to_f64()).into_any()),
        Scalar::F32(v) => Ok(PyFloat::new(py, *v as f64).into_any()),
        Scalar::F64(v) => Ok(PyFloat::new(py, *v).into_any()),
        Scalar::C64(v) => Ok(PyComplex::from_doubles(py, v.re as f64, v.im as f64).into_any()),
        Scalar::C128(v) => Ok(PyComplex::from_doubles(py, v.re, v.im).into_any()),
        Scalar::Bytes(v) => Ok(PyBytes::new(py, v).into_any()),
        Scalar::Str(v) => text::from_code_points(py, v),
        Scalar::VString(Some(v)) => Ok(PyString::new(py, v).into_any()),
        Scalar::Object(o) => Ok(from_element(py, o.clone())),
        // Types that only NumPy has: long doubles, missing strings, dates, times and `void`.
        _ => match hooks::SCALAR_OBJECT.get() {
            Some(object) => object(py, value),
            None => Err(not_ported("scalars of this type")),
        },
    }
}

fn not_ported(what: &str) -> PyErr {
    pyo3::exceptions::PyNotImplementedError::new_err(format!("{what} are not ported yet"))
}

/// Reverse the bytes of a number, or of the two parts of a complex number.
fn swap(num: TypeNum, bytes: &mut [u8]) {
    let part = match num {
        TypeNum::CFloat | TypeNum::CDouble => bytes.len() / 2,
        _ => bytes.len(),
    };
    for part in bytes.chunks_exact_mut(part.max(1)) {
        part.reverse();
    }
}

/// `arr.item()` for the element at `src` (`@TYPE@_getitem`).
///
/// # Safety
/// `src` must hold an initialised element of `dtype`.
pub unsafe fn load<'py>(py: Python<'py>, dtype: &DType, src: *const u8) -> PyResult<Object<'py>> {
    let num = dtype.num();
    match num {
        TypeNum::Object => {
            // SAFETY: the element is an object.
            return Ok(from_element(py, unsafe { ObjectRef::load(src) }));
        }
        TypeNum::LongDouble | TypeNum::CLongDouble => {}
        // The most frequent ones without detours, for `tolist` and iteration.
        TypeNum::Bool => {
            // SAFETY: elements of this type are one byte.
            return Ok(PyBool::new(py, unsafe { *src } != 0).to_owned().into_any());
        }
        TypeNum::Double if dtype.is_native() => {
            // SAFETY: the type of the element.
            return Ok(PyFloat::new(py, unsafe { (src as *const f64).read_unaligned() }).into_any());
        }
        TypeNum::Long | TypeNum::LongLong if dtype.itemsize() == 8 && dtype.is_native() => {
            // SAFETY: the type of the element.
            let value = unsafe { (src as *const i64).read_unaligned() };
            return Ok(value.into_pyobject(py)?.into_any());
        }
        _ => {
            let mut copy = [0u8; 16];
            // SAFETY: numbers have at most 16 bytes.
            let number = unsafe {
                if dtype.is_native() || dtype.itemsize() > copy.len() {
                    Scalar::read_number(num, src)
                } else {
                    let size = dtype.itemsize();
                    std::ptr::copy_nonoverlapping(src, copy.as_mut_ptr(), size);
                    swap(num, &mut copy[..size]);
                    Scalar::read_number(num, copy.as_ptr())
                }
            };
            if let Some(number) = number {
                return natural_object(py, &number);
            }
        }
    }
    match hooks::LOAD.get() {
        // SAFETY: passed on.
        Some(load) => unsafe { load(py, dtype, src) },
        None => Err(not_ported("objects for elements of this type")),
    }
}

/// `arr[()] = object` for the element at `dst` (`@TYPE@_setitem`).
///
/// # Safety
/// `dst` must hold an initialised element of `dtype`. It is written after all Python code ran.
pub unsafe fn store(object: &Object<'_>, dtype: &DType, dst: *mut u8) -> PyResult<()> {
    macro_rules! write {
        ($value:expr) => {{
            let value = $value;
            // SAFETY: the types of value and element are the same, and `dst` is valid.
            unsafe { write_number(dtype, dst, value) };
            Ok(())
        }};
    }
    match dtype.num() {
        TypeNum::Bool => write!(object.is_truthy().map_err(|e| sequence_error(object, e))?),
        TypeNum::Byte => write!(to_integer::<i8>(object, dtype, Long)?),
        TypeNum::UByte => write!(to_integer::<u8>(object, dtype, Long)?),
        TypeNum::Short => write!(to_integer::<i16>(object, dtype, Long)?),
        TypeNum::UShort => write!(to_integer::<u16>(object, dtype, Long)?),
        TypeNum::Int => write!(to_integer::<i32>(object, dtype, Long)?),
        TypeNum::UInt => write!(to_integer::<u32>(object, dtype, ULong)?),
        // `Element` has one type per number for C's `long` and `long long`.
        TypeNum::Long if dtype.itemsize() == 4 => write!(to_integer::<i32>(object, dtype, Long)?),
        TypeNum::ULong if dtype.itemsize() == 4 => write!(to_integer::<u32>(object, dtype, ULong)?),
        TypeNum::Long => write!(to_integer::<i64>(object, dtype, Long)?),
        TypeNum::ULong => write!(to_integer::<u64>(object, dtype, ULong)?),
        TypeNum::LongLong => write!(to_integer::<i64>(object, dtype, LongLong)?),
        TypeNum::ULongLong => write!(to_integer::<u64>(object, dtype, ULongLong)?),
        TypeNum::Half => {
            let value = to_double(object)?;
            let half = f16::from_f64(value);
            if half.is_infinite() && !value.is_infinite() {
                errstate::report("cast", FpFlags::OVERFLOW)
                    .or_raise()
                    .map_err(|e| sequence_error(object, e))?;
            }
            write!(half)
        }
        TypeNum::Float => {
            let value = to_double(object)?;
            let single = value as f32;
            if single.is_infinite() && !value.is_infinite() {
                errstate::report("cast", FpFlags::OVERFLOW)
                    .or_raise()
                    .map_err(|e| sequence_error(object, e))?;
            }
            write!(single)
        }
        TypeNum::Double => write!(to_double(object)?),
        TypeNum::CFloat => {
            let value = to_complex(object)?;
            let single = c64::new(value.0 as f32, value.1 as f32);
            if (single.re.is_infinite() && !value.0.is_infinite())
                || (single.im.is_infinite() && !value.1.is_infinite())
            {
                errstate::report("cast", FpFlags::OVERFLOW).or_raise()?;
            }
            write!(single)
        }
        TypeNum::CDouble => {
            let (re, im) = to_complex(object)?;
            write!(c128::new(re, im))
        }
        TypeNum::Object => {
            // SAFETY: the element is an object.
            unsafe { to_element(object.clone()).store(dst) };
            Ok(())
        }
        _ => match hooks::STORE.get() {
            // SAFETY: passed on.
            Some(store) => unsafe { store(object, dtype, dst) },
            None => Err(not_ported("elements of this type from objects")),
        },
    }
}

/// # Safety
/// `dst` must hold an element of `dtype`, whose native form is a `T`.
unsafe fn write_number<T: Copy>(dtype: &DType, dst: *mut u8, value: T) {
    unsafe {
        (dst as *mut T).write_unaligned(value);
        if !dtype.is_native() {
            swap(dtype.num(), std::slice::from_raw_parts_mut(dst, size_of::<T>()));
        }
    }
}

/// Which C function reads the number. They differ in their range, and in their messages.
#[derive(Clone, Copy, PartialEq)]
enum Reader {
    Long,
    ULong,
    LongLong,
    ULongLong,
}
use Reader::*;

/// The value of an `int`, and whether it only fits the signed type of the same size instead of the
/// unsigned one asked for (`MyPyLong_As@Type@WithWrap`).
fn read_int(number: &Object<'_>, reader: Reader) -> PyResult<(i128, bool)> {
    let py = number.py();
    let raw = number.as_ptr();
    // SAFETY: a valid object; errors are looked at after each call that can fail.
    unsafe {
        let signed = |reader: Reader| -> PyResult<i128> {
            let value = if reader == LongLong || reader == ULongLong {
                ffi::PyLong_AsLongLong(raw) as i128
            } else {
                ffi::PyLong_AsLong(raw) as i128
            };
            if value == -1
                && let Some(error) = PyErr::take(py)
            {
                return Err(error);
            }
            Ok(value)
        };
        let unsigned = match reader {
            Long | LongLong => return Ok((signed(reader)?, false)),
            ULong => ffi::PyLong_AsUnsignedLong(raw) as i128,
            ULongLong => ffi::PyLong_AsUnsignedLongLong(raw) as i128,
        };
        if !ffi::PyErr_Occurred().is_null() {
            ffi::PyErr_Clear();
            return Ok((signed(reader)?, true));
        }
        Ok((unsigned, false))
    }
}

/// `int(object)` as a number of the element's type.
fn to_integer<T: TryFrom<i128> + Truncate>(
    object: &Object<'_>,
    dtype: &DType,
    reader: Reader,
) -> PyResult<T> {
    let py = object.py();
    // SAFETY: a valid object. Subclasses of `int` are asked for their `__int__` as well.
    let number = unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Long(object.as_ptr())) };
    let is_int = object.is_instance_of::<PythonInt>();
    if !is_int && is_array(object) {
        // Arrays are converted without a check: the fill value of a masked array of small integers
        // is 999999.
        return number
            .and_then(|number| read_int(&number, reader))
            .map(|(value, _)| T::truncate(value))
            .map_err(|e| sequence_error(object, e));
    }
    let number = number?;
    let (value, wrapped) = read_int(&number, reader)?;
    match T::try_from(value) {
        Ok(value) if !wrapped => Ok(value),
        _ => Err(PyOverflowError::new_err(format!(
            "Python integer {} out of bounds for {}int{}",
            text::lossy(&if is_int { object } else { &number }.repr()?),
            if dtype.num().kind() == 'u' { "u" } else { "" },
            8 * dtype.itemsize(),
        ))),
    }
}

/// A C conversion between integers.
trait Truncate {
    fn truncate(value: i128) -> Self;
}
macro_rules! truncate {
    ($($t:ty),*) => {$(impl Truncate for $t {
        fn truncate(value: i128) -> $t { value as $t }
    })*};
}
truncate!(i8, u8, i16, u16, i32, u32, i64, u64);

/// `float(object)`, or NaN for `None` (`MyPyFloat_AsDouble`).
fn to_double(object: &Object<'_>) -> PyResult<f64> {
    if object.is_none() {
        return Ok(f64::NAN);
    }
    let py = object.py();
    // SAFETY: a valid object; the result is a float.
    unsafe {
        let number = Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Float(object.as_ptr()))
            .map_err(|e| sequence_error(object, e))?;
        Ok(ffi::PyFloat_AsDouble(number.as_ptr()))
    }
}

/// `complex(object)`, or NaN twice for `None` (`CDOUBLE_setitem`).
fn to_complex(object: &Object<'_>) -> PyResult<(f64, f64)> {
    let py = object.py();
    let mut element = object.clone();
    if let (Some(ndim), Some(scalar)) = (hooks::ARRAY_NDIM.get(), hooks::ARRAY_SCALAR.get()) {
        // The element of an array of objects can be another array, even the same one.
        let mut depth = 0;
        while ndim(&element) == Some(0) {
            element = scalar(&element)?;
            depth += 1;
            if depth > 10_000 {
                return Err(PyRecursionError::new_err("arrays inside of arrays without an end"));
            }
        }
    }
    let object = &element;
    if object.is_none() {
        return Ok((f64::NAN, f64::NAN));
    }
    let number;
    let object = if object.is_instance_of::<PyBytes>() || object.is_instance_of::<PyString>() {
        // Only the constructor reads strings, and only of the type `str`.
        let source = if object.is_instance_of::<PyBytes>() {
            // SAFETY: a valid object; the encoding is UTF-8 by default.
            unsafe {
                let decoded = ffi::PyUnicode_FromEncodedObject(
                    object.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                );
                Bound::from_owned_ptr_or_err(py, decoded)?
            }
        } else {
            object.clone()
        };
        number = py.get_type::<PyComplex>().call1((source,))?;
        &number
    } else {
        object
    };
    // SAFETY: a valid object.
    let value = unsafe { ffi::PyComplex_AsCComplex(object.as_ptr()) };
    if value.real == -1.0
        && let Some(error) = PyErr::take(py)
    {
        return Err(error);
    }
    Ok((value.real, value.imag))
}

fn is_array(object: &Object<'_>) -> bool {
    hooks::ARRAY_NDIM.get().is_some_and(|ndim| ndim(object).is_some())
}

/// Sequences have a clearer error than the one their conversion raised, which becomes the cause.
#[cold]
fn sequence_error(object: &Object<'_>, error: PyErr) -> PyErr {
    let is_scalar = object.is_instance_of::<PyBytes>()
        || object.is_instance_of::<PyString>()
        || hooks::ARRAY_NDIM.get().is_some_and(|ndim| ndim(object) == Some(0));
    // SAFETY: a valid object.
    if is_scalar || unsafe { ffi::PySequence_Check(object.as_ptr()) } == 0 {
        return error;
    }
    let new = PyValueError::new_err("setting an array element with a sequence.");
    caused_by(object.py(), new, error)
}
