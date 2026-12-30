//! The module `_multiarray_umath` (`multiarraymodule.c`).

use crate::prelude::*;
use crate::support::convert::python_int_arg;
use crate::support::docs::document_functions;
use crate::support::warn_with;
use crate::{
    array, busday, casting, castingimpl, datetime, descr, docs, einsum, finfo, format,
    function_override, index, iter, object_ops, overlap, products, scalar, strings, testing,
    textreading, ufunc,
};
use pyo3::exceptions::{PyException, PyTypeError, PyUserWarning};
use pyo3::types::PyDict;
use rustynumpy_core::dtype::{DTypeClass, LONG_IS_64};
use std::sync::atomic::{AtomicBool, Ordering};

/// Creates and fills the module.
pub fn create(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, concat!(package!(), "._core._multiarray_umath"))?;
    rustynumpy_core::package::set_name(package!());
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    rustynumpy_core::cpu::apple::use_wheel_order();
    crate::cpu_features::add_to_module(&m)?;
    array::memory::install(py)?;
    object_ops::install_hooks();
    ufunc::init(py)?;
    scalar::init(py)?;
    descr::init(py)?;
    array::init(py)?;
    iter::init(py)?;
    array::flags::init(py)?;
    busday::init(py)?;
    castingimpl::init(py)?;
    function_override::init(py)?;
    array::converter::init(py)?;
    add_constants(&m)?;
    add_types(&m)?;
    add_functions(&m)?;
    document_functions(&m, docs::FUNCTIONS)?;
    add_dtype_aliases(&m)?;
    ufunc::add_to_module(&m)?;
    crate::capi::add_to_module(&m)?;
    // Others expect that this module has imported it.
    py.import(concat!(package!(), "._core._exceptions"))?;
    Ok(m)
}

fn add_constants(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.setattr("error", py.get_type::<PyException>())?;
    m.setattr("tracemalloc_domain", array::memory::TRACE_DOMAIN)?;
    m.setattr("__version__", "3.1")?;
    m.setattr(
        "__cpu_targets_info__",
        crate::cpu_features::targets_info(py)?,
    )?;
    for (name, value) in [
        ("ALLOW_THREADS", 1),
        ("BUFSIZE", 8192),
        ("CLIP", 0),
        ("ITEM_HASOBJECT", 1),
        ("LIST_PICKLE", 2),
        ("ITEM_IS_POINTER", 4),
        ("NEEDS_INIT", 8),
        ("NEEDS_PYAPI", 16),
        ("USE_GETITEM", 32),
        ("USE_SETITEM", 64),
        ("RAISE", 2),
        ("WRAP", 1),
        ("MAXDIMS", rustynumpy_core::dims::MAXDIMS as i64),
        ("MAY_SHARE_BOUNDS", 0),
        ("MAY_SHARE_EXACT", -1),
        ("FPE_DIVIDEBYZERO", 1),
        ("FPE_OVERFLOW", 2),
        ("FPE_UNDERFLOW", 4),
        ("FPE_INVALID", 8),
        ("FLOATING_POINT_SUPPORT", 1),
        ("UFUNC_BUFSIZE_DEFAULT", 8192),
    ] {
        m.setattr(name, value)?;
    }
    for (name, value) in [
        ("PINF", f64::INFINITY),
        ("NINF", f64::NEG_INFINITY),
        ("PZERO", 0.0),
        ("NZERO", -0.0),
        ("NAN", f64::NAN),
        ("pi", std::f64::consts::PI),
        ("e", std::f64::consts::E),
        ("euler_gamma", std::f64::consts::EULER_GAMMA),
    ] {
        m.setattr(name, value)?;
    }
    m.setattr("UFUNC_PYVALS_NAME", "UFUNC_PYVALS")?;
    // An opaque marker, of interest to nobody but `numpy.f2py`'s ancestors.
    // SAFETY: a capsule around a static string without destructor.
    let units = unsafe {
        static NAMES: [&std::ffi::CStr; 14] = [
            c"Y", c"M", c"W", c"D", c"h", c"m", c"s", c"ms", c"us", c"ns", c"ps", c"fs", c"as",
            c"generic",
        ];
        Bound::from_owned_ptr_or_err(
            py,
            ffi::PyCapsule_New((&raw const NAMES).cast_mut().cast(), std::ptr::null(), None),
        )?
    };
    m.setattr("DATETIMEUNITS", units)?;
    let flags = PyDict::new(py);
    for (name, short, flag) in [
        ("OWNDATA", "O", ArrayFlags::OWNDATA),
        ("FORTRAN", "F", ArrayFlags::F_CONTIGUOUS),
        ("CONTIGUOUS", "C", ArrayFlags::C_CONTIGUOUS),
        ("ALIGNED", "A", ArrayFlags::ALIGNED),
        ("WRITEBACKIFCOPY", "X", ArrayFlags::WRITEBACKIFCOPY),
        ("WRITEABLE", "W", ArrayFlags::WRITEABLE),
    ] {
        flags.set_item(name, flag.0)?;
        flags.set_item(short, flag.0)?;
    }
    flags.set_item("C_CONTIGUOUS", ArrayFlags::C_CONTIGUOUS.0)?;
    flags.set_item("F_CONTIGUOUS", ArrayFlags::F_CONTIGUOUS.0)?;
    m.setattr("_flagdict", flags)
}

fn add_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.setattr("ndarray", array::ARRAY_TYPE.bind(py))?;
    m.setattr("dtype", descr::DESCR_TYPE.bind(py))?;
    m.setattr("flatiter", iter::flatiter::TYPE.bind(py))?;
    m.setattr("nditer", iter::nditer::type_object(py)?)?;
    m.setattr("broadcast", iter::broadcast::type_object(py)?)?;
    m.setattr("flagsobj", array::flags::type_object(py)?)?;
    m.setattr("busdaycalendar", busday::type_object(py)?)?;
    m.setattr(
        "_ArrayFunctionDispatcher",
        function_override::type_object(py)?,
    )?;
    m.setattr("_array_converter", array::converter::type_object(py)?)?;
    m.setattr(
        "StringDType",
        descr::class_object(py, DTypeClass::Num(TypeNum::VString)),
    )?;
    for ty in [
        &scalar::GENERIC,
        &scalar::NUMBER,
        &scalar::INTEGER,
        &scalar::SIGNED_INTEGER,
        &scalar::UNSIGNED_INTEGER,
        &scalar::INEXACT,
        &scalar::FLOATING,
        &scalar::COMPLEX_FLOATING,
        &scalar::FLEXIBLE,
        &scalar::CHARACTER,
    ] {
        let ty = ty.bind(py);
        m.setattr(ty.name()?, ty)?;
    }
    let info = PyDict::new(py);
    for (num, constant, c_name) in TYPES {
        let dtype = PyDescr::builtin(py, num);
        // Most integer types are named after their size.
        let name = scalar::builtin_type(num).bind(py).name()?;
        info.set_item(name, &dtype)?;
        info.set_item(c_name, &dtype)?;
        info.set_item(constant, &dtype)?;
    }
    for (name, num) in [("intp", TypeNum::INTP), ("uintp", TypeNum::UINTP)] {
        info.set_item(name, PyDescr::builtin(py, num))?;
    }
    m.setattr("typeinfo", info)
}

/// The types with their names in `numpy/ndarraytypes.h` and in Python, in the order of
/// `set_typeinfo`, which is also that of `np.sctypeDict`.
const TYPES: [(TypeNum, &str, &str); 24] = [
    (TypeNum::Bool, "NPY_BOOL", "bool"),
    (TypeNum::Half, "NPY_HALF", "float16"),
    (TypeNum::Float, "NPY_FLOAT", "float32"),
    (TypeNum::Double, "NPY_DOUBLE", "float64"),
    (TypeNum::LongDouble, "NPY_LONGDOUBLE", "longdouble"),
    (TypeNum::CFloat, "NPY_CFLOAT", "complex64"),
    (TypeNum::CDouble, "NPY_CDOUBLE", "complex128"),
    (TypeNum::CLongDouble, "NPY_CLONGDOUBLE", "clongdouble"),
    (TypeNum::String, "NPY_STRING", "bytes_"),
    (TypeNum::Unicode, "NPY_UNICODE", "str_"),
    (TypeNum::Void, "NPY_VOID", "void"),
    (TypeNum::Object, "NPY_OBJECT", "object_"),
    (TypeNum::Datetime, "NPY_DATETIME", "datetime64"),
    (TypeNum::Timedelta, "NPY_TIMEDELTA", "timedelta64"),
    (TypeNum::Byte, "NPY_BYTE", "byte"),
    (TypeNum::UByte, "NPY_UBYTE", "ubyte"),
    (TypeNum::Short, "NPY_SHORT", "short"),
    (TypeNum::UShort, "NPY_USHORT", "ushort"),
    (TypeNum::Int, "NPY_INT", "intc"),
    (TypeNum::UInt, "NPY_UINT", "uintc"),
    (TypeNum::Long, "NPY_LONG", "long"),
    (TypeNum::ULong, "NPY_ULONG", "ulong"),
    (TypeNum::LongLong, "NPY_LONGLONG", "longlong"),
    (TypeNum::ULongLong, "NPY_ULONGLONG", "ulonglong"),
];

/// Publishes the dtype classes in `numpy.dtypes`, also under their C names.
fn add_dtype_aliases(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let helper = imported!(py, ".dtypes", "_add_dtype_helper")?;
    for num in TypeNum::ALL {
        let class = descr::class_object(py, DTypeClass::Num(num));
        let alias = match num {
            TypeNum::Byte => Some("ByteDType"),
            TypeNum::UByte => Some("UByteDType"),
            TypeNum::Short => Some("ShortDType"),
            TypeNum::UShort => Some("UShortDType"),
            TypeNum::Int if LONG_IS_64 => Some("IntDType"),
            TypeNum::UInt if LONG_IS_64 => Some("UIntDType"),
            TypeNum::Long => Some("LongDType"),
            TypeNum::ULong => Some("ULongDType"),
            TypeNum::LongLong if !LONG_IS_64 => Some("LongLongDType"),
            TypeNum::ULongLong if !LONG_IS_64 => Some("ULongLongDType"),
            _ => None,
        };
        let alias = alias.map(|a| format!(concat!(package!(), ".dtypes.{}"), a));
        helper.call1((class, alias))?;
    }
    Ok(())
}

fn add_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m => {
        "_get_implementing_args" => function_override::get_implementing_args,
        "_reconstruct" => array::pickle::reconstruct,
        "set_datetimeparse_function" => datetime::set_datetimeparse_function,
        "set_typeDict" => descr::construct::set_type_dict,
        "array" => array::creation::array,
        "asarray" => array::creation::asarray,
        "asanyarray" => array::creation::asanyarray,
        "ascontiguousarray" => array::creation::ascontiguousarray,
        "asfortranarray" => array::creation::asfortranarray,
        "copyto" => array::creation::copyto,
        "nested_iters" => iter::nditer::nested_iters,
        "arange" => array::creation::arange,
        "zeros" => array::creation::zeros,
        "empty" => array::creation::empty,
        "empty_like" => array::creation::empty_like,
        "scalar" => scalar::new::scalar,
        "lexsort" => index::select::lexsort,
        "putmask" => index::select::putmask,
        "fromstring" => array::file::fromstring,
        "fromiter" => array::creation::fromiter,
        "concatenate" => array::concatenate::concatenate,
        "dot" => products::dot,
        "c_einsum" => einsum::c_einsum,
        "correlate" => products::correlate,
        "correlate2" => products::correlate2,
        "frombuffer" => array::creation::frombuffer,
        "fromfile" => array::file::fromfile,
        "can_cast" => casting::can_cast,
        "promote_types" => casting::promote_types,
        "min_scalar_type" => casting::min_scalar_type,
        "shares_memory" => overlap::shares_memory,
        "may_share_memory" => overlap::may_share_memory,
        "datetime_data" => datetime::datetime_data,
        "datetime_as_string" => datetime::datetime_as_string,
        "busday_offset" => busday::busday_offset,
        "busday_count" => busday::busday_count,
        "is_busday" => busday::is_busday,
        "format_longfloat" => format::format_longfloat,
        "dragon4_positional" => format::dragon4_positional,
        "dragon4_scientific" => format::dragon4_scientific,
        "compare_chararrays" => strings::compare_chararrays,
        "_vec_string" => strings::vec_string,
        "_place" => index::compiled::place,
        "bincount" => index::compiled::bincount,
        "_monotonicity" => index::compiled::monotonicity,
        "interp" => index::compiled::interp,
        "interp_complex" => index::compiled::interp_complex,
        "ravel_multi_index" => index::compiled::ravel_multi_index,
        "unravel_index" => index::compiled::unravel_index,
        "packbits" => index::compiled::packbits,
        "unpackbits" => index::compiled::unpackbits,
        "normalize_axis_index" => normalize_axis_index,
        "_discover_array_parameters" => array::coercion::discover_array_parameters,
        "_get_castingimpl" => castingimpl::get_castingimpl,
        "_load_from_filelike" => textreading::load_from_filelike,
        "_populate_finfo_constants" => finfo::populate_finfo_constants,
        "frompyfunc" => ufunc::frompyfunc::frompyfunc,
        "_make_extobj" => ufunc::extobj::make_extobj,
        "get_handler_name" => array::memory::get_handler_name,
        "get_handler_version" => array::memory::get_handler_version,
        "_get_sfloat_dtype" => testing::get_sfloat_dtype,
        "from_dlpack" => array::dlpack::from_dlpack,
        "_register_dlpack_dtype" => array::dlpack::register_dtype,
        "_dlpack_registry_replace" => array::dlpack::registry_replace,
        "_unique_hash" => index::unique::unique_hash,
    } positional {
        "count_nonzero" => index::select::count_nonzero,
        "where" => index::select::where_,
        "inner" => products::inner,
        "vdot" => products::vdot,
        "result_type" => casting::result_type,
        "add_docstring" => index::compiled::add_docstring,
        "_is_view_safe_cast" => casting::is_view_safe_cast,
    } one {
        "_finfo_get_realdtype" => finfo::finfo_get_realdtype,
        "_set_numpy_warn_if_no_mem_policy" => array::memory::set_warn_if_no_mem_policy,
        "_set_madvise_hugepage" => set_madvise_hugepage,
        "_blas_supports_fpe" => blas_supports_fpe,
    } none {
        "_get_ndarray_c_version" => ndarray_c_version,
        "_get_extobj_dict" => ufunc::extobj::get_extobj_dict,
        "_get_madvise_hugepage" => get_madvise_hugepage,
        "_reload_guard" => reload_guard,
    })
}

/// NumPy's ABI version.
fn ndarray_c_version<'py>(m: &Bound<'py, PyModule>) -> PyResult<Obj<'py>> {
    Ok(0x0200_0000i64.into_pyobject(m.py())?.into_any())
}

/// `normalize_axis_index(axis, ndim, msg_prefix=None)`
fn normalize_axis_index<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (axis, ndim, prefix) = args.parse_with(
        "normalize_axis_index",
        ["axis", "ndim", "|msg_prefix"],
        |[axis, ndim, prefix]| {
            let axis = axis.map(python_int_arg).transpose()?;
            Ok((axis, ndim.map(python_int_arg).transpose()?, prefix))
        },
    )?;
    let axis = axis.expect("a required argument");
    let ndim = ndim.expect("a required argument");
    if axis < -ndim || axis >= ndim {
        let class = imported!(py, ".exceptions", "AxisError")?;
        let none = py.None().into_bound(py);
        return Err(PyErr::from_value(class.call1((
            axis,
            ndim,
            prefix.unwrap_or(&none),
        ))?));
    }
    Ok((if axis < 0 { axis + ndim } else { axis })
        .into_pyobject(py)?
        .into_any())
}

/// Swaps a setting for a new value and returns the old one, like the C
/// functions that control global state.
pub fn swap_flag<'py>(py: Python<'py>, flag: &AtomicBool, value: &Obj<'py>) -> PyResult<Obj<'py>> {
    let old = flag.swap(value.is_truthy()?, Ordering::Relaxed);
    Ok(PyBool::new(py, old).to_owned().into_any())
}

/// Request transparent huge pages for large Linux array allocations.
pub(crate) static MADVISE_HUGEPAGE: AtomicBool = AtomicBool::new(true);

fn get_madvise_hugepage<'py>(m: &Bound<'py, PyModule>) -> PyResult<Obj<'py>> {
    let enabled = cfg!(target_os = "linux") && MADVISE_HUGEPAGE.load(Ordering::Relaxed);
    Ok(PyBool::new(m.py(), enabled).to_owned().into_any())
}

fn set_madvise_hugepage<'py>(enabled: &Obj<'py>) -> PyResult<Obj<'py>> {
    swap_flag(enabled.py(), &MADVISE_HUGEPAGE, enabled)
}

/// Whether floating point errors in matrix products are reported. The Rust
/// kernels raise the same flags as the scalar operations, so they are by
/// default.
static BLAS_SUPPORTS_FPE: AtomicBool = AtomicBool::new(true);

fn blas_supports_fpe<'py>(arg: &Obj<'py>) -> PyResult<Obj<'py>> {
    if arg.is_none() {
        return Ok(
            PyBool::new(arg.py(), BLAS_SUPPORTS_FPE.load(Ordering::Relaxed))
                .to_owned()
                .into_any(),
        );
    }
    let Ok(value) = arg.cast::<PyBool>() else {
        return Err(PyTypeError::new_err(
            "BLAS FPE support must be None, True, or False",
        ));
    };
    BLAS_SUPPORTS_FPE.store(value.is_true(), Ordering::Relaxed);
    Ok(value.as_any().clone())
}

/// Warns if the package is imported twice.
fn reload_guard<'py>(m: &Bound<'py, PyModule>) -> PyResult<Obj<'py>> {
    static LOADED: AtomicBool = AtomicBool::new(false);
    let py = m.py();
    if LOADED.swap(true, Ordering::Relaxed) {
        warn_with(
            py.get_type::<PyUserWarning>().as_any(),
            "The NumPy module was reloaded (imported a second time). This can in some cases result in small but \
             subtle issues and is discouraged.",
            2,
        )?;
    }
    Ok(py.None().into_bound(py))
}
