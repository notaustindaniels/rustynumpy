//! The module `_multiarray_umath` (`multiarraymodule.c`).

use crate::prelude::*;
use crate::support::docs::document_functions;
use crate::support::warn_with;
use crate::{
    array, busday, casting, castingimpl, datetime, descr, docs, einsum, finfo, format,
    function_override, index, iter, object_ops, overlap, products, scalar, strings, testing,
    textreading, ufunc,
};
use pyo3::exceptions::{PyException, PyTypeError, PyUserWarning};
use pyo3::types::PyDict;
use rustynumpy_core::dtype::DTypeClass;
use std::sync::atomic::{AtomicBool, Ordering};

/// Creates and fills the module.
pub fn create(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, concat!(package!(), "._core._multiarray_umath"))?;
    rustynumpy_core::package::set_name(package!());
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
    m.setattr("tracemalloc_domain", 389047)?;
    m.setattr("__version__", "3.1")?;
    let (features, baseline, dispatch) = cpu_features(py)?;
    m.setattr("__cpu_features__", features)?;
    m.setattr("__cpu_baseline__", baseline)?;
    m.setattr("__cpu_dispatch__", dispatch)?;
    m.setattr("__cpu_targets_info__", PyDict::new(py))?;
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
        ("euler_gamma", 0.577_215_664_901_532_9),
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
    for &num in TypeNum::ALL.iter().filter(|&&num| num != TypeNum::VString) {
        let dtype = PyDescr::builtin(py, num);
        let (c_name, name) = c_names(num);
        info.set_item(format!("NPY_{c_name}"), &dtype)?;
        info.set_item(name, &dtype)?;
    }
    // Names that depend on the platform. `long` comes last for the 64-bit
    // integers because it is NumPy's default integer.
    for (name, num) in [
        ("float16", TypeNum::Half),
        ("float32", TypeNum::Float),
        ("float64", TypeNum::Double),
        ("complex64", TypeNum::CFloat),
        ("complex128", TypeNum::CDouble),
        ("int8", TypeNum::Byte),
        ("uint8", TypeNum::UByte),
        ("int16", TypeNum::Short),
        ("uint16", TypeNum::UShort),
        ("int32", TypeNum::Int),
        ("uint32", TypeNum::UInt),
        ("int64", TypeNum::integer(8, true).expect("exists")),
        ("uint64", TypeNum::integer(8, false).expect("exists")),
        (
            "intp",
            TypeNum::integer(size_of::<isize>(), true).expect("exists"),
        ),
        (
            "uintp",
            TypeNum::integer(size_of::<usize>(), false).expect("exists"),
        ),
    ] {
        info.set_item(name, PyDescr::builtin(py, num))?;
    }
    m.setattr("typeinfo", info)
}

/// The names of a type in `numpy/ndarraytypes.h` and of its scalar type.
fn c_names(num: TypeNum) -> (&'static str, &'static str) {
    match num {
        TypeNum::Bool => ("BOOL", "bool"),
        TypeNum::Byte => ("BYTE", "byte"),
        TypeNum::UByte => ("UBYTE", "ubyte"),
        TypeNum::Short => ("SHORT", "short"),
        TypeNum::UShort => ("USHORT", "ushort"),
        TypeNum::Int => ("INT", "intc"),
        TypeNum::UInt => ("UINT", "uintc"),
        TypeNum::Long => ("LONG", "long"),
        TypeNum::ULong => ("ULONG", "ulong"),
        TypeNum::LongLong => ("LONGLONG", "longlong"),
        TypeNum::ULongLong => ("ULONGLONG", "ulonglong"),
        TypeNum::Half => ("HALF", "float16"),
        TypeNum::Float => ("FLOAT", "float32"),
        TypeNum::Double => ("DOUBLE", "float64"),
        TypeNum::LongDouble => ("LONGDOUBLE", "longdouble"),
        TypeNum::CFloat => ("CFLOAT", "complex64"),
        TypeNum::CDouble => ("CDOUBLE", "complex128"),
        TypeNum::CLongDouble => ("CLONGDOUBLE", "clongdouble"),
        TypeNum::Object => ("OBJECT", "object_"),
        TypeNum::String => ("STRING", "bytes_"),
        TypeNum::Unicode => ("UNICODE", "str_"),
        TypeNum::Void => ("VOID", "void"),
        TypeNum::Datetime => ("DATETIME", "datetime64"),
        TypeNum::Timedelta => ("TIMEDELTA", "timedelta64"),
        TypeNum::VString => ("VSTRING", "StringDType"),
        TypeNum::User(_) => unreachable!("only the builtin types have names in C"),
    }
}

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
            TypeNum::Int => Some("IntDType"),
            TypeNum::UInt => Some("UIntDType"),
            TypeNum::Long => Some("LongDType"),
            TypeNum::ULong => Some("ULongDType"),
            _ => None,
        };
        let alias = alias.map(|a| format!(concat!(package!(), ".dtypes.{}"), a));
        helper.call1((class, alias))?;
    }
    Ok(())
}

type CpuFeatures<'py> = (Bound<'py, PyDict>, Bound<'py, PyList>, Bound<'py, PyList>);

fn cpu_features(py: Python<'_>) -> PyResult<CpuFeatures<'_>> {
    let features = PyDict::new(py);
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! detect {
            ($($name:literal: $($feature:tt)&&+,)*) => {$(
                features.set_item($name, true $(&& std::arch::is_x86_feature_detected!($feature))+)?;
            )*};
        }
        detect! {
            "MMX": "mmx", "SSE": "sse", "SSE2": "sse2", "SSE3": "sse3", "SSSE3": "ssse3", "SSE41": "sse4.1",
            "POPCNT": "popcnt", "SSE42": "sse4.2",
            "X86_V2": "sse4.2" && "popcnt" && "cmpxchg16b",
            "AVX": "avx", "F16C": "f16c", "FMA3": "fma", "AVX2": "avx2", "CX16": "cmpxchg16b", "MOVBE": "movbe",
            "BMI": "bmi1", "BMI2": "bmi2", "LZCNT": "lzcnt", "GFNI": "gfni", "VPCLMULQDQ": "vpclmulqdq",
            "VAES": "vaes",
            "X86_V3": "avx2" && "fma" && "f16c" && "bmi1" && "bmi2" && "lzcnt" && "movbe",
            "AVX512F": "avx512f", "AVX512CD": "avx512cd", "AVX512VPOPCNTDQ": "avx512vpopcntdq",
            "AVX512VL": "avx512vl", "AVX512BW": "avx512bw", "AVX512DQ": "avx512dq", "AVX512VNNI": "avx512vnni",
            "AVX512IFMA": "avx512ifma", "AVX512VBMI": "avx512vbmi", "AVX512VBMI2": "avx512vbmi2",
            "AVX512BITALG": "avx512bitalg", "AVX512FP16": "avx512fp16", "AVX512BF16": "avx512bf16",
            "AVX512_SKX": "avx512f" && "avx512cd" && "avx512vl" && "avx512bw" && "avx512dq",
            "X86_V4": "avx512f" && "avx512cd" && "avx512vl" && "avx512bw" && "avx512dq",
            "AVX512_CLX": "avx512bw" && "avx512dq" && "avx512vnni",
            "AVX512_CNL": "avx512bw" && "avx512dq" && "avx512ifma" && "avx512vbmi",
            "AVX512_ICL": "avx512vbmi2" && "avx512bitalg" && "avx512vpopcntdq" && "avx512vnni" && "avx512ifma",
            "AVX512_SPR": "avx512vbmi2" && "avx512bitalg" && "avx512vpopcntdq" && "avx512fp16" && "avx512bf16",
        }
        // SAFETY: the leaf exists on every x86-64 processor.
        let lahf = unsafe { std::arch::x86_64::__cpuid(0x8000_0001) }.ecx & 1 != 0;
        features.set_item("LAHF", lahf)?;
    }
    #[cfg(target_arch = "aarch64")]
    for name in ["NEON", "NEON_FP16", "NEON_VFPV4", "ASIMD"] {
        features.set_item(name, true)?;
    }
    // Everything NumPy knows about is listed, on every platform.
    for name in [
        "MMX",
        "SSE",
        "SSE2",
        "SSE3",
        "SSSE3",
        "SSE41",
        "POPCNT",
        "SSE42",
        "X86_V2",
        "AVX",
        "F16C",
        "XOP",
        "FMA4",
        "FMA3",
        "AVX2",
        "LAHF",
        "CX16",
        "MOVBE",
        "BMI",
        "BMI2",
        "LZCNT",
        "GFNI",
        "VPCLMULQDQ",
        "VAES",
        "X86_V3",
        "AVX512F",
        "AVX512CD",
        "AVX512ER",
        "AVX512PF",
        "AVX5124FMAPS",
        "AVX5124VNNIW",
        "AVX512VPOPCNTDQ",
        "AVX512VL",
        "AVX512BW",
        "AVX512DQ",
        "AVX512VNNI",
        "AVX512IFMA",
        "AVX512VBMI",
        "AVX512VBMI2",
        "AVX512BITALG",
        "AVX512FP16",
        "AVX512BF16",
        "AVX512_KNL",
        "AVX512_KNM",
        "AVX512_SKX",
        "X86_V4",
        "AVX512_CLX",
        "AVX512_CNL",
        "AVX512_ICL",
        "AVX512_SPR",
        "VSX",
        "VSX2",
        "VSX3",
        "VSX4",
        "VX",
        "VXE",
        "VXE2",
        "NEON",
        "NEON_FP16",
        "NEON_VFPV4",
        "ASIMD",
        "FPHP",
        "ASIMDHP",
        "ASIMDDP",
        "ASIMDFHM",
        "SVE",
        "RVV",
        "LSX",
    ] {
        if !features.contains(name)? {
            features.set_item(name, false)?;
        }
    }
    let empty: [&str; 0] = [];
    // Rust's x86-64 target only promises SSE2; everything above it is selected
    // at run time.
    let dispatch: &[&str] = if cfg!(target_arch = "x86_64") {
        &["X86_V3", "X86_V4"]
    } else {
        &[]
    };
    Ok((
        features,
        PyList::new(py, empty)?,
        PyList::new(py, dispatch)?,
    ))
}

fn add_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m => {
        "_get_implementing_args" => function_override::get_implementing_args,
        "_get_ndarray_c_version" => ndarray_c_version,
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
        "count_nonzero" => index::select::count_nonzero,
        "empty" => array::creation::empty,
        "empty_like" => array::creation::empty_like,
        "scalar" => scalar::new::scalar,
        "where" => index::select::where_,
        "lexsort" => index::select::lexsort,
        "putmask" => index::select::putmask,
        "fromstring" => array::file::fromstring,
        "fromiter" => array::creation::fromiter,
        "concatenate" => array::concatenate::concatenate,
        "inner" => products::inner,
        "dot" => products::dot,
        "vdot" => products::vdot,
        "c_einsum" => einsum::c_einsum,
        "correlate" => products::correlate,
        "correlate2" => products::correlate2,
        "frombuffer" => array::creation::frombuffer,
        "fromfile" => array::file::fromfile,
        "can_cast" => casting::can_cast,
        "promote_types" => casting::promote_types,
        "min_scalar_type" => casting::min_scalar_type,
        "result_type" => casting::result_type,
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
        "add_docstring" => index::compiled::add_docstring,
        "packbits" => index::compiled::packbits,
        "unpackbits" => index::compiled::unpackbits,
        "normalize_axis_index" => normalize_axis_index,
        "_discover_array_parameters" => array::coercion::discover_array_parameters,
        "_get_castingimpl" => castingimpl::get_castingimpl,
        "_is_view_safe_cast" => casting::is_view_safe_cast,
        "_load_from_filelike" => textreading::load_from_filelike,
        "_populate_finfo_constants" => finfo::populate_finfo_constants,
        "_finfo_get_realdtype" => finfo::finfo_get_realdtype,
        "frompyfunc" => ufunc::frompyfunc::frompyfunc,
        "_make_extobj" => ufunc::extobj::make_extobj,
        "_get_extobj_dict" => ufunc::extobj::get_extobj_dict,
        "get_handler_name" => array::memory::get_handler_name,
        "get_handler_version" => array::memory::get_handler_version,
        "_set_numpy_warn_if_no_mem_policy" => array::memory::set_warn_if_no_mem_policy,
        "_get_sfloat_dtype" => testing::get_sfloat_dtype,
        "_get_madvise_hugepage" => get_madvise_hugepage,
        "_set_madvise_hugepage" => set_madvise_hugepage,
        "_blas_supports_fpe" => blas_supports_fpe,
        "_reload_guard" => reload_guard,
        "from_dlpack" => array::dlpack::from_dlpack,
        "_register_dlpack_dtype" => array::dlpack::register_dtype,
        "_dlpack_registry_replace" => array::dlpack::registry_replace,
        "_unique_hash" => index::unique::unique_hash,
    })
}

/// NumPy's ABI version.
fn ndarray_c_version<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("_get_ndarray_c_version")?;
    Ok(0x0200_0000i64.into_pyobject(py)?.into_any())
}

/// `normalize_axis_index(axis, ndim, msg_prefix=None)`
fn normalize_axis_index<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([axis, ndim], [prefix]) =
        args.parse_required("normalize_axis_index", ["axis", "ndim"], ["|msg_prefix"])?;
    let axis = crate::support::convert::python_int_arg(axis)?;
    let ndim = crate::support::convert::python_int_arg(ndim)?;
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

/// The allocator leaves huge pages to the operating system; the setting is only
/// remembered.
static MADVISE_HUGEPAGE: AtomicBool = AtomicBool::new(true);

fn get_madvise_hugepage<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("_get_madvise_hugepage")?;
    let enabled = cfg!(target_os = "linux") && MADVISE_HUGEPAGE.load(Ordering::Relaxed);
    Ok(PyBool::new(py, enabled).to_owned().into_any())
}

fn set_madvise_hugepage<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    swap_flag(py, &MADVISE_HUGEPAGE, args.one("_set_madvise_hugepage")?)
}

/// Whether floating point errors in matrix products are reported. The Rust
/// kernels raise the same flags as the scalar operations, so they are by
/// default.
static BLAS_SUPPORTS_FPE: AtomicBool = AtomicBool::new(true);

fn blas_supports_fpe<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let arg = args.one("_blas_supports_fpe")?;
    if arg.is_none() {
        return Ok(PyBool::new(py, BLAS_SUPPORTS_FPE.load(Ordering::Relaxed))
            .to_owned()
            .into_any());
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
fn reload_guard<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    static LOADED: AtomicBool = AtomicBool::new(false);
    args.none("_reload_guard")?;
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
