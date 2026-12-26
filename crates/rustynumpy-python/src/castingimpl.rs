//! `_get_castingimpl`: casts as objects, which only NumPy's tests use
//! (`PyBoundArrayMethodObject` in `array_method.c`).

use crate::descr::{class_object, class_of_object, is_dtype_class};
use crate::prelude::*;
use crate::support::{Instance, StaticType, check_exact, type_name_of};
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy::dtype::{CastInfo, DTypeClass, cast_info, resolve_cast_to_class};
use rustynumpy::math::fpstatus;
use rustynumpy::transfer::{self, Request};

pub static TYPE: StaticType = StaticType::new();

/// `NPY_SAME_VALUE_CASTING_FLAG`
const SAME_VALUE_FLAG: i32 = 64;

/// The method for casts between two dtype classes.
#[derive(Clone, Copy)]
struct CastMethod {
    from: TypeNum,
    to: TypeNum,
}

impl CastMethod {
    fn classes(self) -> [TypeNum; 2] {
        [self.from, self.to]
    }

    /// The name of the method, and whether it supports arrays that are not
    /// aligned.
    fn describe(self) -> (String, bool) {
        use TypeNum::{Datetime, Object, String as Bytes, Timedelta, Unicode, VString, Void};
        let is_text = |num| matches!(num, Bytes | Unicode);
        let CastMethod { from, to } = self;
        let (name, unaligned) = match (from, to) {
            (Object, Object) => ("object_to_object_cast", true),
            (_, Object) => ("any_to_object_cast", true),
            (Object, _) => ("object_to_any_cast", true),
            (VString, Bytes) => ("cast_StringDType_to_byte", false),
            (VString, _) => return (format!("cast_StringDType_to_{}", c_name(to)), to == VString),
            (Bytes, VString) => ("cast_byte_to_StringDType", false),
            (_, VString) => return (format!("cast_{}_to_StringDType", c_name(from)), false),
            (Void, Void) => ("void_to_void_cast", true),
            (Void, _) => ("void_to_any_cast", true),
            (_, Void) => ("any_to_void_cast", true),
            (Datetime, Datetime) | (Timedelta, Timedelta) => ("datetime_casts", true),
            (Datetime, Timedelta) => ("datetime_to_timedelta_cast", false),
            (Timedelta, Datetime) => ("timedelta_and_datetime_cast", false),
            (Datetime, _) if is_text(to) => ("datetime_to_timedelta_cast", true),
            (Timedelta, _) if is_text(to) => ("datetime_to_timedelta_cast", false),
            (_, Datetime) if is_text(from) => ("datetime_to_timedelta_cast", true),
            _ if is_text(to) && from == to => ("string_to_string_cast", true),
            _ if is_text(to) => ("legacy_cast_to_string", false),
            _ if from.is_numeric() && to.is_numeric() => {
                let same =
                    from == to || from.is_integer() && to.is_integer() && is_same_integer(from, to);
                (
                    if same {
                        "numeric_copy_or_byteswap"
                    } else {
                        "numeric_cast"
                    },
                    true,
                )
            }
            _ => ("legacy_cast", false),
        };
        (name.to_owned(), unaligned)
    }

    /// Checks that an argument has the dtype class of the method.
    fn check_class(self, i: usize, descr: &Descr<'_>) -> PyResult<()> {
        let class = class_object(descr.py(), DTypeClass::Num(self.classes()[i]));
        if descr.get_type().is(&class) {
            return Ok(());
        }
        Err(PyTypeError::new_err(format!(
            "input dtype {} was not an exact instance of the bound DType class {}.",
            descr.str()?.to_string_lossy(),
            class.str()?.to_string_lossy()
        )))
    }

    /// The dtypes that the loop works with, which are the given ones unless they
    /// have to be in native byte order.  `None` if the cast is not possible.
    fn resolve<'py>(
        self,
        from: &Descr<'py>,
        to: Option<&Descr<'py>>,
    ) -> PyResult<Option<([Descr<'py>; 2], CastInfo)>> {
        use TypeNum::{Datetime, Object, String as Bytes, Timedelta, Unicode, VString, Void};
        let py = from.py();
        let canonical = |descr: &Descr<'py>| {
            if descr.dtype().is_swapped() {
                PyDescr::from_dtype(py, &descr.dtype().to_native())
            } else {
                descr.clone()
            }
        };
        let is_text = |num| matches!(num, Bytes | Unicode);
        // Which side is used as it is.
        let (keeps_from, keeps_to) = match (self.from, self.to) {
            (a, b) if a == b => (true, true),
            (Object | Void, VString) | (VString, Object | Void) => (true, true),
            (_, VString) => (false, true),
            (VString, _) => (true, false),
            (Object | Void, _) | (_, Object | Void) => (true, true),
            (Datetime, to) if is_text(to) => (false, true),
            (from, Datetime) if is_text(from) => (true, false),
            _ => (false, false),
        };
        let (to, info) = match to {
            None => {
                let (dtype, info) = resolve_cast_to_class(from.dtype(), self.to).or_raise()?;
                (PyDescr::from_dtype(py, &dtype), info)
            }
            Some(to) => {
                let Some(info) = cast_info(from.dtype(), to.dtype()) else {
                    return Ok(None);
                };
                if self.from == Timedelta && is_text(self.to) {
                    // There is no need for longer strings than those of the longest numbers.
                    let needed = if self.to == Unicode { 84 } else { 21 };
                    let dtype =
                        DType::builtin(self.to).with_itemsize(needed.min(to.dtype().itemsize()));
                    (PyDescr::from_dtype(py, &dtype), info)
                } else {
                    (if keeps_to { to.clone() } else { canonical(to) }, info)
                }
            }
        };
        let from = if keeps_from {
            from.clone()
        } else {
            canonical(from)
        };
        Ok(Some(([from, to], info)))
    }
}

/// Whether two integer types only differ in their name.
fn is_same_integer(a: TypeNum, b: TypeNum) -> bool {
    let size = |num| DType::builtin(num).itemsize();
    size(a) == size(b) && a.is_unsigned() == b.is_unsigned()
}

/// `typenum_to_cstr`
fn c_name(num: TypeNum) -> &'static str {
    match num {
        TypeNum::Bool => "bool",
        TypeNum::Byte => "byte",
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
        TypeNum::Object => "object",
        TypeNum::String => "string",
        TypeNum::Unicode => "unicode",
        TypeNum::Void => "void",
        TypeNum::Datetime => "datetime",
        TypeNum::Timedelta => "timedelta",
        TypeNum::VString => "vstring",
        TypeNum::User(_) => "unknown",
    }
}

fn method(slf: &Obj<'_>) -> CastMethod {
    // SAFETY: only called for instances of the type.
    unsafe { *Instance::<CastMethod>::value(slf) }
}

/// The two elements of the only argument.
fn pair<'py>(args: &Args<'_, 'py>, func: &str, what: &str) -> PyResult<[Obj<'py>; 2]> {
    let arg = args.one(func)?;
    if let Ok(tuple) = arg.cast_exact::<PyTuple>()
        && tuple.len() == 2
    {
        return Ok([tuple.get_item(0)?, tuple.get_item(1)?]);
    }
    Err(PyTypeError::new_err(format!(
        "{func}() takes exactly one tuple with as many {what} as the method takes arguments (1+1)."
    )))
}

/// `method._resolve_descriptors((from, to))`
fn resolve_descriptors<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let method = method(slf);
    let mut given = [None, None];
    for (i, obj) in pair(args, "_resolve_descriptors", "elements")?
        .iter()
        .enumerate()
    {
        if let Ok(descr) = obj.cast::<PyDescr>() {
            method.check_class(i, descr)?;
            given[i] = Some(descr.clone());
        } else if !obj.is_none() {
            return Err(PyTypeError::new_err(
                "dtype tuple can only contain dtype instances or None.",
            ));
        } else if i == 0 {
            return Err(PyTypeError::new_err(
                "only output dtypes may be omitted (set to None).",
            ));
        }
    }
    let [Some(from), to] = given else {
        unreachable!("checked above")
    };
    let Some((descrs, info)) = method.resolve(&from, to.as_ref())? else {
        return Ok((-1, py.None(), py.None()).into_pyobject(py)?.into_any());
    };
    let casting = info.safety.level() as i32 | if info.same_value { SAME_VALUE_FLAG } else { 0 };
    let descrs = PyTuple::new(py, descrs)?;
    Ok((casting, descrs, info.view_offset)
        .into_pyobject(py)?
        .into_any())
}

/// `method._simple_strided_call((from, to))`: copies between one-dimensional
/// arrays.
fn simple_strided_call<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let method = method(slf);
    let objects = pair(args, "_simple_strided_call", "arrays")?;
    let mut arrays: SmallVec<[&Arr<'py>; 2]> = SmallVec::new();
    for (i, obj) in objects.iter().enumerate() {
        if !check_exact(obj, &crate::array::ARRAY_TYPE) {
            return Err(PyTypeError::new_err("All inputs must be NumPy arrays."));
        }
        let array = obj.cast::<PyArray>()?;
        method.check_class(i, array.descr())?;
        if array.ndim() != 1 {
            return Err(PyValueError::new_err("All arrays must be one dimensional."));
        }
        if arrays
            .first()
            .is_some_and(|first| first.size() != array.size())
        {
            return Err(PyValueError::new_err(
                "All arrays must have the same length.",
            ));
        }
        if i == 1 {
            array.require_writeable("_simple_strided_call() output")?;
        }
        arrays.push(array);
    }
    let (src, dst) = (arrays[0], arrays[1]);
    let aligned = arrays
        .iter()
        .all(|array| array.flags().contains(ArrayFlags::ALIGNED));
    if !aligned && !method.describe().1 {
        return Err(PyValueError::new_err(
            "method does not support unaligned input.",
        ));
    }
    let resolved = method.resolve(src.descr(), Some(dst.descr()));
    let Ok(Some((descrs, _))) = resolved else {
        let err = PyTypeError::new_err("cannot perform method call with the given dtypes.");
        err.set_cause(py, resolved.err());
        return Err(err);
    };
    if !descrs[0].is(src.descr()) || !descrs[1].is(dst.descr()) {
        return Err(PyTypeError::new_err(
            "_simple_strided_call(): requires dtypes to not require a cast (must match exactly with \
             `_resolve_descriptors()`).",
        ));
    }
    let (src, dst) = (src.raw(), dst.raw());
    let is_aligned =
        |a: &RawArray| transfer::is_copy_aligned(a.data, &a.shape, &a.strides, &a.dtype);
    let request = Request {
        aligned: is_aligned(&src) && is_aligned(&dst),
        src_stride: Some(src.strides[0]),
        dst_stride: Some(dst.strides[0]),
        ..Request::new(&src.dtype, &dst.dtype)
    };
    let transfer = transfer::find(&request).or_raise()?;
    // SAFETY: both arrays have as many elements.  The flags are of no interest.
    let (result, _) = fpstatus::capture(|| unsafe {
        transfer.run(
            src.data,
            src.strides[0],
            dst.data,
            dst.strides[0],
            src.size(),
        )
    });
    result.or_raise()?;
    Ok(py.None().into_bound(py))
}

fn supports_unaligned<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyBool::new(slf.py(), method(slf).describe().1)
        .to_owned()
        .into_any())
}

fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let method = method(slf);
    let classes = PyTuple::new(
        py,
        method
            .classes()
            .map(|num| class_object(py, DTypeClass::Num(num))),
    )?;
    let (name, _) = method.describe();
    let text = format!(
        "<np._BoundArrayMethod `{name}` for dtypes {}>",
        classes.str()?.to_string_lossy()
    );
    Ok(PyString::new(py, &text).into_any())
}

/// `_get_castingimpl(from, to)`
pub fn get_castingimpl<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([from, to], []) = args.parse_c("_get_castingimpl", ["", ""], [])?;
    let class = |i: usize, obj: &Obj<'py>| match class_of_object(obj) {
        Some(DTypeClass::Num(num)) => Ok(num),
        _ if is_dtype_class(obj) => Err(PyTypeError::new_err(format!(
            "there are no casts for the abstract dtype class {}",
            obj.str()?.to_string_lossy()
        ))),
        _ => Err(PyTypeError::new_err(format!(
            "_get_castingimpl() argument {i} must be numpy._DTypeMeta, not {}",
            type_name_of(obj)
        ))),
    };
    let method = CastMethod {
        from: class(1, from)?,
        to: class(2, to)?,
    };
    // SAFETY: the layout of the type.
    unsafe { Instance::create(&TYPE.bind(py), method) }
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots agree with the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!("._BoundArrayMethod"),
            size_of::<Instance<CastMethod>>(),
            |t| {
                t.tp_flags |= ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION;
                t.tp_dealloc = Some(slot!(dealloc Instance::<CastMethod>::dealloc));
                t.tp_repr = Some(slot!(unary PyAny, repr));
                t.tp_methods = methods!(PyAny {
                    "_resolve_descriptors" => resolve_descriptors,
                    "_simple_strided_call" => simple_strided_call,
                });
                t.tp_getset = getset!(PyAny {
                    "_supports_unaligned" => supports_unaligned;
                });
            },
        )
    }
}
