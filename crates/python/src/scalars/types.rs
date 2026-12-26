//! The types of NumPy's scalars (`_core/src/multiarray/scalartypes.c.src`): `numpy.generic`, the
//! abstract types below it, and one type for each builtin dtype.

use std::cell::UnsafeCell;
use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyFloat, PyString, PyType};
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_math::real;

use super::layout::{self, Bool, CDouble, CFloat, CLongDouble, Kind, Number};
use super::layout::{Byte, Double, Float, Half, Int, Long, LongDouble, LongLong, Short};
use super::layout::{UByte, UInt, ULong, ULongLong, UShort};
use super::number::{Arithmetic, Division, Fraction, Integer};
use super::{buffer, create, generic, hash, math, methods, object, quick, text, void};
use crate::runtime::{Slot, StaticType, TypeBuilder, slot};

type Builder<'py> = TypeBuilder<'static, 'py>;

/// `numpy.generic` has the attributes, methods and operators of arrays, and no instances.
fn generic_type(builder: Builder<'_>) -> Builder<'_> {
    builder
        .size(size_of::<ffi::PyObject>(), 0)
        .not_instantiable()
        .slots(&layout::PLAIN_MEMORY)
        .slots(generic::OPERATORS)
        .methods(generic::METHODS)
        .methods(generic::FORWARDED)
        .properties(generic::PROPERTIES)
}

/// Types that are there for `isinstance`. They inherit that there are no instances.
fn abstract_type(builder: Builder<'_>) -> Builder<'_> {
    builder.slots(&layout::PLAIN_MEMORY)
}

fn number_type(builder: Builder<'_>) -> Builder<'_> {
    abstract_type(builder).methods(methods::NUMBER)
}

fn integer_type(builder: Builder<'_>) -> Builder<'_> {
    abstract_type(builder).methods(methods::INTEGER).properties(methods::INTEGER_PROPERTIES)
}

fn floating_type(builder: Builder<'_>) -> Builder<'_> {
    abstract_type(builder).methods(methods::FLOATING)
}

/// The types of the builtin dtypes, ordered by type number. That they lie next to each other makes
/// it quick to find out whether a type is one of them, and which.
#[repr(align(64))]
struct Places(UnsafeCell<[MaybeUninit<ffi::PyTypeObject>; CONCRETE.len()]>);
// SAFETY: only Python uses the types, which asks for the GIL.
unsafe impl Sync for Places {}
static PLACES: Places = Places(UnsafeCell::new([const { MaybeUninit::zeroed() }; CONCRETE.len()]));

/// Put the type where [`exact`] finds it.
fn at_place(builder: Builder<'_>, num: TypeNum) -> Builder<'_> {
    // SAFETY: the memory for this type, which has the metaclass `type`.
    unsafe { builder.place(PLACES.0.get().cast::<ffi::PyTypeObject>().add(num as usize)) }
}

/// What all numbers and `numpy.bool` have. Python only inherits comparisons and the hash together,
/// so that each type needs both.
fn sized<K: Kind<Value: hash::Hash>>(builder: Builder<'_>) -> Builder<'_> {
    at_place(builder, K::NUM)
        .size(size_of::<Number<K::Value>>(), 0)
        .slots(&layout::PLAIN_MEMORY)
        .slots(&[quick::hash::<K>(), slot::bf_getbuffer(buffer::number::<K>)])
}

fn boolean(builder: Builder<'_>) -> Builder<'_> {
    sized::<Bool>(builder)
        .slots(&[slot::tp_new(create::boolean)])
        .slots(&math::BOOL)
        .slots(text::SLOTS)
        .methods(methods::GENERIC_ALIAS)
}

fn integer<K>(builder: Builder<'_>) -> Builder<'_>
where
    K: Kind<Value: hash::Hash + Integer + real::Integer + Arithmetic<Absolute = K::Value>>,
{
    sized::<K>(builder)
        .slots(&[quick::new::<K, _>(create::number::<K>)])
        .slots(&math::integer::<K>())
        .slots(text::INTEGER)
        .methods(const { &methods::integer::<K>() })
}

fn floating<K>(builder: Builder<'_>) -> Builder<'_>
where
    K: Kind<Value: hash::Hash + Division + Fraction + Arithmetic<Absolute = K::Value>>,
{
    sized::<K>(builder)
        .slots(&[quick::new::<K, _>(create::number::<K>)])
        .slots(&math::floating::<K>())
        .slots(text::SLOTS)
        .methods(const { &methods::floating::<K>() })
}

fn float64(builder: Builder<'_>) -> Builder<'_> {
    floating::<Double>(builder).slots(&[quick::new::<Double, _>(create::float64)])
}

/// `P` is the type of the parts.
fn complex<K, P>(builder: Builder<'_>) -> Builder<'_>
where
    P: Kind,
    K: Kind<Value: hash::Hash + Fraction + Arithmetic<Absolute = P::Value>>,
{
    sized::<K>(builder)
        .slots(&[slot::tp_new(create::complex::<K>)])
        .slots(&math::complex::<K, P>())
        .slots(text::SLOTS)
}

fn complex64(builder: Builder<'_>) -> Builder<'_> {
    complex::<CFloat, Float>(builder).methods(const { &methods::complex::<CFloat>() })
}

fn complex128(builder: Builder<'_>) -> Builder<'_> {
    complex::<CDouble, Double>(builder).methods(methods::NO_PARAMETERS)
}

fn clongdouble(builder: Builder<'_>) -> Builder<'_> {
    complex::<CLongDouble, LongDouble>(builder)
        .slots(&[slot::tp_new(create::number::<CLongDouble>)])
        .methods(const { &methods::complex::<CLongDouble>() })
}

/// The comparison and the hash of a Python type.
///
/// # Safety
/// `base` must be a static type of the interpreter that is ready for use.
unsafe fn like(base: *const ffi::PyTypeObject) -> [Slot; 2] {
    // SAFETY: passed on; the slots of such a type do not change.
    let (compare, hash) = unsafe { ((*base).tp_richcompare, (*base).tp_hash) };
    let compare = compare.map_or(ptr::null_mut(), |f| f as *mut c_void);
    let hash = hash.map_or(ptr::null_mut(), |f| f as *mut c_void);
    // SAFETY: the functions come from these slots of a type.
    unsafe { [Slot::raw(ffi::Py_tp_richcompare, compare), Slot::raw(ffi::Py_tp_hash, hash)] }
}

fn bytes(builder: Builder<'_>) -> Builder<'_> {
    at_place(builder, TypeNum::String)
        .size(size_of::<ffi::PyBytesObject>(), 1)
        .slots(&layout::PLAIN_MEMORY)
        .slots(&[slot::tp_new(create::bytes)])
        // SAFETY: a static type of the interpreter.
        .slots(&unsafe { like(&raw const ffi::PyBytes_Type) })
        .slots(text::BYTES)
}

fn string(builder: Builder<'_>) -> Builder<'_> {
    at_place(builder, TypeNum::Unicode)
        .size(size_of::<layout::Text>(), 0)
        .slots(&layout::TEXT_MEMORY)
        .slots(&[slot::tp_new(create::string), slot::bf_getbuffer(buffer::string)])
        // SAFETY: as above.
        .slots(&unsafe { like(&raw const ffi::PyUnicode_Type) })
        .slots(text::STR)
}

fn void_type(builder: Builder<'_>) -> Builder<'_> {
    at_place(builder, TypeNum::Void)
        .size(size_of::<layout::Void>(), 0)
        .slots(&layout::VOID_MEMORY)
        .slots(&[
            slot::tp_new(create::void),
            slot::tp_hash(hash::structured),
            slot::tp_richcompare(generic::rich_compare),
            slot::bf_getbuffer(buffer::void),
        ])
        .slots(void::SLOTS)
        .slots(text::VOID)
        .methods(void::METHODS)
        .properties(void::PROPERTIES)
}

fn object_type(builder: Builder<'_>) -> Builder<'_> {
    at_place(builder, TypeNum::Object)
        .size(size_of::<object::ObjectScalar>(), 0)
        .slots(&layout::OBJECT_MEMORY)
        .slots(&[slot::tp_new(create::object), slot::tp_richcompare(generic::rich_compare)])
        .slots(object::SLOTS)
}

fn datetime(builder: Builder<'_>, num: TypeNum) -> Builder<'_> {
    at_place(builder, num)
        .size(size_of::<layout::DateTime>(), 0)
        .slots(&layout::PLAIN_MEMORY)
        .slots(&[
            slot::tp_hash(hash::datetime),
            slot::tp_richcompare(generic::rich_compare),
            slot::bf_getbuffer(buffer::datetime),
        ])
        .slots(text::SLOTS)
}

fn datetime64(builder: Builder<'_>) -> Builder<'_> {
    datetime(builder, TypeNum::DateTime)
        .slots(&[slot::tp_new(create::datetime64)])
        .methods(methods::GENERIC_ALIAS)
}

fn timedelta64(builder: Builder<'_>) -> Builder<'_> {
    datetime(builder, TypeNum::TimeDelta)
        .slots(&[slot::tp_new(create::timedelta64)])
        .methods(methods::NO_PARAMETERS)
}

type Get<'py> = fn(Python<'py>) -> PyResult<Bound<'py, PyType>>;

/// Make a type. Its name contains that of the module.
fn build<'py>(
    py: Python<'py>,
    name: &'static CStr,
    subclassable: bool,
    bases: &[Get<'py>],
    contents: fn(Builder<'py>) -> Builder<'py>,
) -> PyResult<Bound<'py, PyType>> {
    let mut builder = contents(TypeBuilder::new(name));
    if subclassable {
        builder = builder.subclassable();
    }
    for base in bases {
        builder = builder.base(&base(py)?);
    }
    builder.build(py)
}

macro_rules! scalar_types {
    ($($name:ident = $full:literal, $subclassable:literal, [$($base:expr),*], $contents:expr;)*) => {$(
        #[doc = concat!("`", $full, "`")]
        pub static $name: StaticType = StaticType::new(|py| {
            const NAME: &CStr = match CStr::from_bytes_with_nul(concat!($full, "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("a name without zeros"),
            };
            build(py, NAME, $subclassable, &[$($base),*], $contents)
        });
    )*};
}

scalar_types! {
    GENERIC = "numpy.generic", true, [], generic_type;
    NUMBER = "numpy.number", true, [|py| GENERIC.get(py)], number_type;
    INTEGER = "numpy.integer", true, [|py| NUMBER.get(py)], integer_type;
    INEXACT = "numpy.inexact", true, [|py| NUMBER.get(py)], abstract_type;
    SIGNEDINTEGER = "numpy.signedinteger", true, [|py| INTEGER.get(py)], abstract_type;
    UNSIGNEDINTEGER = "numpy.unsignedinteger", true, [|py| INTEGER.get(py)], abstract_type;
    FLOATING = "numpy.floating", true, [|py| INEXACT.get(py)], floating_type;
    COMPLEXFLOATING = "numpy.complexfloating", true, [|py| INEXACT.get(py)], abstract_type;
    FLEXIBLE = "numpy.flexible", false, [|py| GENERIC.get(py)], abstract_type;
    CHARACTER = "numpy.character", true, [|py| FLEXIBLE.get(py)], abstract_type;

    BOOL = "numpy.bool", true, [|py| GENERIC.get(py)], boolean;
    INT8 = "numpy.int8", true, [|py| SIGNEDINTEGER.get(py)], integer::<Byte>;
    UINT8 = "numpy.uint8", true, [|py| UNSIGNEDINTEGER.get(py)], integer::<UByte>;
    INT16 = "numpy.int16", true, [|py| SIGNEDINTEGER.get(py)], integer::<Short>;
    UINT16 = "numpy.uint16", true, [|py| UNSIGNEDINTEGER.get(py)], integer::<UShort>;
    INT32 = "numpy.int32", true, [|py| SIGNEDINTEGER.get(py)], integer::<Int>;
    UINT32 = "numpy.uint32", true, [|py| UNSIGNEDINTEGER.get(py)], integer::<UInt>;
    INT64 = "numpy.int64", true, [|py| SIGNEDINTEGER.get(py)], integer::<Long>;
    UINT64 = "numpy.uint64", true, [|py| UNSIGNEDINTEGER.get(py)], integer::<ULong>;
    LONGLONG = "numpy.longlong", true, [|py| SIGNEDINTEGER.get(py)], integer::<LongLong>;
    ULONGLONG = "numpy.ulonglong", true, [|py| UNSIGNEDINTEGER.get(py)], integer::<ULongLong>;
    FLOAT16 = "numpy.float16", true, [|py| FLOATING.get(py)], floating::<Half>;
    FLOAT32 = "numpy.float32", true, [|py| FLOATING.get(py)], floating::<Float>;
    FLOAT64 = "numpy.float64", true, [
        |py| FLOATING.get(py),
        |py| Ok(py.get_type::<PyFloat>())
    ], float64;
    LONGDOUBLE = "numpy.longdouble", true, [|py| FLOATING.get(py)], floating::<LongDouble>;
    COMPLEX64 = "numpy.complex64", true, [|py| COMPLEXFLOATING.get(py)], complex64;
    COMPLEX128 = "numpy.complex128", true, [
        |py| COMPLEXFLOATING.get(py),
        |py| Ok(py.get_type::<PyComplex>())
    ], complex128;
    CLONGDOUBLE = "numpy.clongdouble", true, [|py| COMPLEXFLOATING.get(py)], clongdouble;
    OBJECT = "numpy.object_", true, [|py| GENERIC.get(py)], object_type;
    BYTES = "numpy.bytes_", true, [
        |py| Ok(py.get_type::<PyBytes>()),
        |py| CHARACTER.get(py)
    ], bytes;
    STR = "numpy.str_", true, [
        |py| Ok(py.get_type::<PyString>()),
        |py| CHARACTER.get(py)
    ], string;
    VOID = "numpy.void", true, [|py| FLEXIBLE.get(py)], void_type;
    DATETIME64 = "numpy.datetime64", true, [|py| GENERIC.get(py)], datetime64;
    TIMEDELTA64 = "numpy.timedelta64", true, [|py| SIGNEDINTEGER.get(py)], timedelta64;
}

/// The types that have dtypes of their own, with the number of that dtype.
pub const CONCRETE: [(TypeNum, &StaticType); 24] = [
    (TypeNum::Bool, &BOOL),
    (TypeNum::Byte, &INT8),
    (TypeNum::UByte, &UINT8),
    (TypeNum::Short, &INT16),
    (TypeNum::UShort, &UINT16),
    (TypeNum::Int, &INT32),
    (TypeNum::UInt, &UINT32),
    (TypeNum::Long, &INT64),
    (TypeNum::ULong, &UINT64),
    (TypeNum::LongLong, &LONGLONG),
    (TypeNum::ULongLong, &ULONGLONG),
    (TypeNum::Float, &FLOAT32),
    (TypeNum::Double, &FLOAT64),
    (TypeNum::LongDouble, &LONGDOUBLE),
    (TypeNum::CFloat, &COMPLEX64),
    (TypeNum::CDouble, &COMPLEX128),
    (TypeNum::CLongDouble, &CLONGDOUBLE),
    (TypeNum::Object, &OBJECT),
    (TypeNum::String, &BYTES),
    (TypeNum::Unicode, &STR),
    (TypeNum::Void, &VOID),
    (TypeNum::DateTime, &DATETIME64),
    (TypeNum::TimeDelta, &TIMEDELTA64),
    (TypeNum::Half, &FLOAT16),
];

// The place of each type is its number.
const _: () = {
    let mut i = 0;
    while i < CONCRETE.len() {
        assert!(CONCRETE[i].0 as usize == i);
        i += 1;
    }
};

/// The type of the elements of a builtin dtype. Elements of a `StringDType` are plain strings, and
/// user-defined dtypes know their type themselves.
pub fn of_number<'py>(py: Python<'py>, num: TypeNum) -> PyResult<Option<Bound<'py, PyType>>> {
    if num == TypeNum::VString {
        return Ok(Some(py.get_type::<PyString>()));
    }
    match CONCRETE.get(num as usize) {
        Some((_, ty)) => ty.get(py).map(Some),
        None => Ok(None),
    }
}

/// The builtin dtype whose elements have exactly this type.
pub fn number_of(ty: &Bound<'_, PyType>) -> Option<TypeNum> {
    exact(ty.as_type_ptr())
}

/// [`number_of`] for a type that is not checked or borrowed.
#[inline]
pub(super) fn exact(ty: *const ffi::PyTypeObject) -> Option<TypeNum> {
    // Types lie at addresses that are multiples of their size away from the first one.
    let distance = ty.addr().wrapping_sub(PLACES.0.get().addr());
    let i = distance / size_of::<ffi::PyTypeObject>();
    if i < CONCRETE.len() { Some(CONCRETE[i].0) } else { None }
}
