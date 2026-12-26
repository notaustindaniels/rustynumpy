//! The objects behind `_get_castingimpl` that show how one class of dtypes is cast to another
//! (`_core/src/multiarray/array_method.c`, `convert_datatype.c`).
//!
//! The casts themselves are those of `rustynumpy_core::cast`. NumPy also has a name for each, and
//! rules on which dtypes its loops take without another cast around them. Both only show here.

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::shares_memory;
use rustynumpy_core::cast::{self, CastLevel, CastOpts};
use rustynumpy_core::dtype::{DType, DTypeClass, TypeNum};

use super::{class_object, class_of, classes, object, of, user};
use crate::array;
use crate::parse_tuple;
use crate::runtime::args::typed;
use crate::runtime::{
    Method, Object, OrRaise, Payload, Property, StaticType, TypeBuilder, caused_by, slot, types,
};

/// `numpy._BoundArrayMethod`: a cast from one class to another.
pub static BOUND_ARRAY_METHOD: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._BoundArrayMethod")
        .instances_of::<CastingImpl>()
        .not_instantiable()
        .slots(&[slot::tp_repr(|slf| {
            let method = this(slf);
            let shown = format!(
                "<np._BoundArrayMethod `{}` for dtypes ({}, {})>",
                method.name, method.from, method.to
            );
            Ok(shown.into_pyobject(slf.py())?.into_any())
        })])
        .methods(&[
            Method::one_arg(c"_resolve_descriptors", resolve_descriptors)
                .doc(c"Resolve the given dtypes."),
            Method::one_arg(c"_simple_strided_call", simple_strided_call)
                .doc(c"call on 1-d inputs and pre-allocated outputs (single call)."),
        ])
        .properties(&[Property::read_only(c"_supports_unaligned", |slf| {
            Ok(PyBool::new(slf.py(), this(slf).unaligned).to_owned().into_any())
        })
        .doc(c"whether the method supports unaligned inputs/outputs.")])
        .build(py)
});

/// Which dtypes a loop takes as they are given.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Any,
    /// In native byte order. Others are cast before or after.
    Native,
    /// The method always makes a dtype of its own.
    Own,
}

struct CastingImpl {
    from: DTypeClass,
    to: DTypeClass,
    name: String,
    /// Does the loop take elements at any address?
    unaligned: bool,
    sides: (Side, Side),
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for CastingImpl {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &BOUND_ARRAY_METHOD;
}

fn this<'a>(slf: &'a Object<'_>) -> &'a CastingImpl {
    match types::data(slf) {
        Some(method) => method,
        None => unreachable!("Python checks the type of `self`"),
    }
}

/// The name of the cast from one class to another, and whether its loop takes unaligned elements.
pub fn name_of(from: DTypeClass, to: DTypeClass) -> (String, bool) {
    let method = CastingImpl::new(from, to);
    (method.name, method.unaligned)
}

/// How the casts of `StringDType` call the other type.
fn c_name(num: TypeNum) -> &'static str {
    match num {
        TypeNum::Bool => "bool",
        // Without a difference in NumPy, either.
        TypeNum::Byte | TypeNum::String => "byte",
        TypeNum::UByte => "unsigned byte",
        TypeNum::Short => "short",
        TypeNum::UShort => "unsigned short",
        TypeNum::Int => "int",
        TypeNum::UInt => "unsigned int",
        TypeNum::Long => "long",
        TypeNum::ULong => "unsigned long",
        TypeNum::LongLong => "long long",
        TypeNum::ULongLong => "unsigned long long",
        TypeNum::Half => "half",
        TypeNum::Float => "float",
        TypeNum::Double => "double",
        TypeNum::LongDouble => "long double",
        TypeNum::CFloat => "complex float",
        TypeNum::CDouble => "complex double",
        TypeNum::CLongDouble => "complex long double",
        TypeNum::Unicode => "unicode",
        TypeNum::Void => "void",
        TypeNum::DateTime => "datetime",
        TypeNum::TimeDelta => "timedelta",
        TypeNum::VString => "vstring",
        _ => "unknown",
    }
}

impl CastingImpl {
    fn new(from: DTypeClass, to: DTypeClass) -> CastingImpl {
        use Side::{Any, Native, Own};
        use TypeNum::*;
        let make = |name: &str, unaligned: bool, sides: (Side, Side)| CastingImpl {
            from,
            to,
            name: name.to_owned(),
            unaligned,
            sides,
        };
        let text = |n: TypeNum| matches!(n, String | Unicode);
        let user = match (from, to) {
            (DTypeClass::User(class), _) | (_, DTypeClass::User(class)) => Some(class),
            _ => None,
        };
        let (a, b) = (from.type_num().unwrap_or(User), to.type_num().unwrap_or(User));
        match (a, b) {
            (Object, Object) => make("object_to_object_cast", true, (Any, Any)),
            (Object, _) => make("object_to_any_cast", true, (Any, Any)),
            (_, Object) => make("any_to_object_cast", true, (Any, Any)),
            (VString, VString) => make("cast_StringDType_to_vstring", true, (Any, Any)),
            (VString, _) if user.is_none() => {
                make(&format!("cast_StringDType_to_{}", c_name(b)), false, (Any, Native))
            }
            (_, VString) if user.is_none() => {
                make(&format!("cast_{}_to_StringDType", c_name(a)), false, (Native, Any))
            }
            (Void, Void) => make("void_to_void_cast", true, (Any, Any)),
            (Void, _) => make("void_to_any_cast", true, (Any, Any)),
            (_, Void) => make("any_to_void_cast", true, (Any, Any)),
            _ if user.is_some() => {
                let (name, unaligned) = user
                    .and_then(|class| user::cast_name(class, from, to))
                    .unwrap_or(("legacy_cast", from == to));
                make(name, unaligned, (Native, Native))
            }
            (DateTime, DateTime) | (TimeDelta, TimeDelta) => {
                make("datetime_casts", true, (Any, Any))
            }
            (DateTime, TimeDelta) => make("datetime_to_timedelta_cast", false, (Native, Native)),
            (TimeDelta, DateTime) => make("timedelta_and_datetime_cast", false, (Native, Native)),
            // NumPy has a single name for these.
            (DateTime, _) if text(b) => make("datetime_to_timedelta_cast", true, (Native, Any)),
            (TimeDelta, _) if text(b) => make("datetime_to_timedelta_cast", false, (Native, Own)),
            (_, DateTime) if text(a) => make("datetime_to_timedelta_cast", true, (Any, Native)),
            _ if text(a) && a == b => make("string_to_string_cast", true, (Any, Any)),
            _ if text(b) => make("legacy_cast_to_string", false, (Native, Native)),
            _ if text(a) || a.is_datetime() || b.is_datetime() => {
                make("legacy_cast", false, (Native, Native))
            }
            _ if a.kind() == b.kind() && a.itemsize() == b.itemsize() => {
                make("numeric_copy_or_byteswap", true, (Any, Any))
            }
            _ => make("numeric_cast", true, (Native, Native)),
        }
    }

    /// `resolve_descriptors` of the method.
    fn resolve(&self, from: &DType, to: Option<&DType>) -> PyResult<Option<Resolved>> {
        if to.is_none()
            && self.from == TypeNum::Object
            && self.to.is_parametric()
            && self.to != TypeNum::VString
        {
            return Err(PyTypeError::new_err(format!(
                "casting from object to the parametric DType {} requires the specified output \
                 dtype instance. This may be a NumPy issue, since the correct instance should be \
                 discovered automatically, however.",
                self.to
            )));
        }
        // `int64` and `longlong` share their casts, which know only the class of the source.
        let own;
        let is_twin = self.from != self.to
            && matches!((self.from.type_num(), self.to.type_num()), (Some(a), Some(b))
                if a.canonical() == b.canonical());
        let wanted = match to {
            None if is_twin => {
                own = from.ensure_canonical().or_raise()?;
                Some(&own)
            }
            to => to,
        };
        let info = match wanted {
            Some(wanted) => cast::cast_info(from, wanted),
            None => cast::cast_info_to_class(from, self.to),
        };
        let Some(info) = info.or_raise()? else { return Ok(None) };
        let adapt = |dtype: &DType, side: Side| match side {
            Side::Native => dtype.ensure_canonical().or_raise(),
            _ => Ok(dtype.clone()),
        };
        let kept = |new: &DType, given: &DType, side: Side| {
            // A structured dtype in canonical form is always a new object, also as the base of a
            // subarray.
            let mut base = given;
            while let Some((inner, _)) = base.subarray_parts() {
                base = inner;
            }
            let rebuilt = side == Side::Own || (side == Side::Native && base.has_fields());
            !rebuilt && new.is_same(given)
        };
        let new_from = adapt(from, self.sides.0)?;
        let new_to = adapt(&info.to, self.sides.1)?;
        Ok(Some(Resolved {
            from_kept: kept(&new_from, from, self.sides.0),
            to_kept: to.is_some_and(|to| kept(&new_to, to, self.sides.1)),
            from: new_from,
            to: new_to,
            level: info.level,
            same_value: info.same_value,
            view_offset: info.view_offset,
        }))
    }
}

struct Resolved {
    from: DType,
    to: DType,
    /// Is it the dtype that was given?
    from_kept: bool,
    to_kept: bool,
    level: CastLevel,
    same_value: bool,
    view_offset: Option<isize>,
}

/// `NPY_CASTING` of a cast, with the flag for casts that can check values.
pub fn casting_number(level: CastLevel, same_value: bool) -> i32 {
    let level = match level {
        CastLevel::No => 0,
        CastLevel::Equiv => 1,
        CastLevel::Safe => 2,
        CastLevel::SameKind => 3,
        CastLevel::Unsafe => 4,
    };
    if same_value { level | 64 } else { level }
}

/// The two items of an argument tuple.
fn pair<'py>(
    argument: &Object<'py>,
    function: &str,
    what: &str,
) -> PyResult<(Object<'py>, Object<'py>)> {
    match argument.cast_exact::<PyTuple>() {
        Ok(tuple) if tuple.len() == 2 => Ok((tuple.get_item(0)?, tuple.get_item(1)?)),
        _ => Err(PyTypeError::new_err(format!(
            "{function}() takes exactly one tuple with as many {what} as the method takes \
             arguments (1+1)."
        ))),
    }
}

fn check_class(dtype: &Object<'_>, class: DTypeClass) -> PyResult<()> {
    if dtype.get_type().is(&class_object(dtype.py(), class)?) {
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "input dtype {} was not an exact instance of the bound DType class {class}.",
        crate::runtime::text::lossy(&dtype.str()?)
    )))
}

/// `method._resolve_descriptors((from_dtype, to_dtype))`
fn resolve_descriptors<'py>(slf: &Object<'py>, dtypes: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let method = this(slf);
    let (from, to) = pair(dtypes, "_resolve_descriptors", "elements")?;
    let not_a_dtype =
        || PyTypeError::new_err("dtype tuple can only contain dtype instances or None.");
    if from.is_none() {
        return Err(PyTypeError::new_err("only output dtypes may be omitted (set to None)."));
    }
    let given_from = of(&from).ok_or_else(not_a_dtype)?;
    check_class(&from, method.from)?;
    let given_to = match to.is_none() {
        true => None,
        false => {
            let dtype = of(&to).ok_or_else(not_a_dtype)?;
            check_class(&to, method.to)?;
            Some(dtype)
        }
    };
    let Some(cast) = method.resolve(given_from, given_to)? else {
        return Ok((-1, py.None(), py.None()).into_pyobject(py)?.into_any());
    };
    if method.from == TypeNum::VString
        && matches!(method.to.type_num(), Some(TypeNum::Bool | TypeNum::Void))
        && cast.level == CastLevel::Unsafe
    {
        // NumPy registered these casts with a level that the check here contradicts.
        return Err(PyRuntimeError::new_err(format!(
            "resolve_descriptors cast level did not match stored one. (set level is 3, got 4 for \
             method {})",
            method.name
        )));
    }
    if let (DTypeClass::User(class), true) = (method.from, method.from == method.to)
        && class.get().is_legacy()
    {
        // The check does not expect that both dtypes are the same.
        return Err(PyRuntimeError::new_err(format!(
            "resolve_descriptors cast level changed even though the cast is non-parametric where \
             the only possible change should be from equivalent to no casting. (set level is 0, got \
             64 for method {})",
            method.name
        )));
    }
    let new_from = if cast.from_kept { from.clone() } else { object(py, &cast.from)? };
    let new_to = if cast.to_kept { to.clone() } else { object(py, &cast.to)? };
    let level = casting_number(cast.level, cast.same_value);
    Ok((level, (new_from, new_to), cast.view_offset).into_pyobject(py)?.into_any())
}

/// `method._simple_strided_call((from_array, to_array))`
fn simple_strided_call<'py>(slf: &Object<'py>, arrays: &Object<'py>) -> PyResult<Object<'py>> {
    const NAME: &str = "_simple_strided_call";
    let py = slf.py();
    let method = this(slf);
    let given = pair(arrays, NAME, "arrays")?;
    let mut length = None;
    let mut aligned = true;
    for (i, (item, class)) in [(&given.0, method.from), (&given.1, method.to)].iter().enumerate() {
        if !array::is_exact(item) {
            return Err(PyTypeError::new_err("All inputs must be NumPy arrays."));
        }
        let handle = array::this(item).handle();
        if handle.dtype().class() != *class {
            check_class(&object(py, handle.dtype())?, *class)?;
        }
        if handle.ndim() != 1 {
            return Err(PyValueError::new_err("All arrays must be one dimensional."));
        }
        if *length.get_or_insert(handle.size()) != handle.size() {
            return Err(PyValueError::new_err("All arrays must have the same length."));
        }
        if i == 1 {
            array::require_writeable(item, "_simple_strided_call() output")?;
        }
        aligned &= handle.is_aligned();
    }
    if !aligned && !method.unaligned {
        return Err(PyValueError::new_err("method does not support unaligned input."));
    }
    let (from, to) = (array::this(&given.0).handle(), array::this(&given.1).handle());
    let refused = || PyTypeError::new_err("cannot perform method call with the given dtypes.");
    let cast = match method.resolve(from.dtype(), Some(to.dtype())) {
        Ok(Some(cast)) => cast,
        Ok(None) => return Err(refused()),
        Err(cause) => return Err(caused_by(py, refused(), cause)),
    };
    if !cast.from_kept || !cast.to_kept {
        return Err(PyTypeError::new_err(
            "_simple_strided_call(): requires dtypes to not require a cast (must match exactly \
             with `_resolve_descriptors()`).",
        ));
    }
    let kernel = cast::get_cast(from.dtype(), to.dtype(), CastOpts::default()).or_raise()?;
    // Kernels must not write to what they still have to read.
    let from = match shares_memory(&from, &to, Some(1)) {
        Ok(false) => from,
        _ => from.copy().or_raise()?,
    };
    // SAFETY: two arrays of one dimension with the same length and separate memory.
    unsafe {
        kernel
            .call(from.data_ptr(), from.strides()[0], to.data_ptr(), to.strides()[0], to.size())
            .or_raise()?;
    }
    Ok(py.None().into_bound(py))
}

/// `_get_castingimpl(from_class, to_class)`, which ignores keywords.
pub fn get_castingimpl<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    _: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let meta = classes::DTYPE_META.get(py)?;
    parse_tuple!(args, c"O!O!:_get_castingimpl", from: typed(&meta), to: typed(&meta));
    let concrete = |class: &Option<Object<'py>>| {
        let class = class.as_ref().and_then(class_of).filter(|c| !c.is_weak());
        // NumPy crashes.
        class.ok_or_else(|| {
            PyTypeError::new_err("_get_castingimpl() needs classes that dtypes can be instances of")
        })
    };
    let (from, to) = (concrete(&from)?, concrete(&to)?);
    let users = [from, to].iter().any(|c| matches!(c, DTypeClass::User(_)));
    if users
        && ![from, to].iter().any(|&c| c == TypeNum::Object || c == TypeNum::Void)
        && cast::cast_info_to_class(&from.default_dtype(), to).or_raise()?.is_none()
    {
        return Ok(py.None().into_bound(py));
    }
    types::new_instance(py, None, CastingImpl::new(from, to))
}

/// `_is_view_safe_cast(from_dtype, to_dtype)`: can elements be used as others as they are?
pub fn is_view_safe_cast<'py>(slf: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let [from, to] = args else {
        return Err(PyTypeError::new_err("_is_view_safe_cast() takes exactly two arguments"));
    };
    let (Some(from), Some(to)) = (of(from), of(to)) else {
        return Err(PyTypeError::new_err("_is_view_safe_cast() arguments must be dtype instances"));
    };
    // Dtypes without a cast between them are no views, either.
    let is_view = match cast::cast_info(from, to) {
        Ok(Some(cast)) => Casting::No.allows(&cast) && cast.view_offset == Some(0),
        _ => false,
    };
    Ok(PyBool::new(slf.py(), is_view).to_owned().into_any())
}
