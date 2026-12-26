//! Objects of NumPy's Python files and of the standard library that the extension uses
//! (`_core/src/common/npy_import.{c,h}`, `_core/src/multiarray/npy_static_data.c`).
//!
//! Each is imported on first use and then kept: `imports::AXIS_ERROR.get(py)?`. NumPy imports some
//! of them when the module starts; here none is, so that a compiled module can be loaded alone.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyString;

use super::call::Object;

/// An attribute of a module, imported once.
pub struct Import {
    module: &'static str,
    name: &'static str,
    value: PyOnceLock<Py<PyAny>>,
}

impl Import {
    pub const fn new(module: &'static str, name: &'static str) -> Import {
        Import { module, name, value: PyOnceLock::new() }
    }

    /// The object. A failed import is not remembered.
    #[inline]
    pub fn get<'py>(&'static self, py: Python<'py>) -> PyResult<&'py Object<'py>> {
        match self.value.get(py) {
            Some(value) => Ok(value.bind(py)),
            None => self.import(py),
        }
    }

    #[cold]
    fn import<'py>(&'static self, py: Python<'py>) -> PyResult<&'py Object<'py>> {
        let value = py.import(self.module)?.getattr(self.name)?;
        // Importing can run code that gets here for the same object: the first one stays.
        let _ = self.value.set(py, value.unbind());
        match self.value.get(py) {
            Some(value) => Ok(value.bind(py)),
            None => unreachable!("the cell was filled"),
        }
    }
}

macro_rules! imports {
    ($($module:literal { $($name:ident = $attr:literal),* $(,)? })*) => {$($(
        #[doc = concat!("`", $module, ".", $attr, "`")]
        pub static $name: Import = Import::new($module, $attr);
    )*)*};
}

imports! {
    "math" {
        MATH_FLOOR = "floor", MATH_CEIL = "ceil", MATH_TRUNC = "trunc", MATH_GCD = "gcd",
    }
    "os" { FSPATH = "fspath", PATH_LIKE = "PathLike" }
    "types" { METHOD_TYPE = "MethodType" }
    "zipfile" { BAD_ZIP_FILE = "BadZipFile" }
    "zlib" { ZLIB_ERROR = "error" }
    "pickle" { PICKLE_BUFFER = "PickleBuffer", UNPICKLING_ERROR = "UnpicklingError" }
    "tokenize" { TOKEN_ERROR = "TokenError" }
    "numpy" { MATRIX = "matrix" }
    "numpy.exceptions" {
        AXIS_ERROR = "AxisError",
        COMPLEX_WARNING = "ComplexWarning",
        DTYPE_PROMOTION_ERROR = "DTypePromotionError",
        RANK_WARNING = "RankWarning",
        TOO_HARD_ERROR = "TooHardError",
        VISIBLE_DEPRECATION_WARNING = "VisibleDeprecationWarning",
    }
    "numpy._globals" {
        COPY_MODE = "_CopyMode", NO_VALUE = "_NoValue",
        SIGNATURE_DESCRIPTOR = "_signature_descriptor",
    }
    "numpy.dtypes" { ADD_DTYPE_HELPER = "_add_dtype_helper" }
    "numpy._core._dtype" { DTYPE_NAME = "_name_get", DTYPE_REPR = "__repr__", DTYPE_STR = "__str__" }
    "numpy._core._dtype_ctypes" { DTYPE_FROM_CTYPES_TYPE = "dtype_from_ctypes_type" }
    "numpy._core._exceptions" {
        ARRAY_MEMORY_ERROR = "_ArrayMemoryError",
        UFUNC_BINARY_RESOLUTION_ERROR = "_UFuncBinaryResolutionError",
        UFUNC_INPUT_CASTING_ERROR = "_UFuncInputCastingError",
        UFUNC_NO_LOOP_ERROR = "_UFuncNoLoopError",
        UFUNC_OUTPUT_CASTING_ERROR = "_UFuncOutputCastingError",
    }
    "numpy._core.printoptions" { FORMAT_OPTIONS = "format_options" }
    "numpy._core.arrayprint" {
        DEFAULT_ARRAY_REPR = "_default_array_repr",
        DEFAULT_ARRAY_STR = "_default_array_str",
        VOID_SCALAR_TO_STRING = "_void_scalar_to_string",
    }
    "numpy._core.numeric" { FROMBUFFER = "_frombuffer" }
    "numpy._core._internal" {
        ARRAY_DESCR = "_array_descr", CTYPES = "_ctypes", NEWNAMES = "_newnames",
        ARRAY_FUNCTION_ERRMSG_FORMATTER = "array_function_errmsg_formatter",
        ARRAY_UFUNC_ERRMSG_FORMATTER = "array_ufunc_errmsg_formatter",
        COMMASTRING = "_commastring",
        CONVERT_TO_STRINGDTYPE_KWARGS = "_convert_to_stringdtype_kwargs",
        GETFIELD_IS_SAFE = "_getfield_is_safe",
        INTERNAL_GCD = "_gcd",
        NPY_CTYPES_CHECK = "npy_ctypes_check",
        PROMOTE_FIELDS = "_promote_fields",
        UFUNC_DOC_SIGNATURE_FORMATTER = "_ufunc_doc_signature_formatter",
        UFUNC_INSPECT_SIGNATURE_BUILDER = "_ufunc_inspect_signature_builder",
        USEFIELDS = "_usefields",
        VIEW_IS_SAFE = "_view_is_safe",
    }
    "numpy._core._multiarray_umath" { RECONSTRUCT = "_reconstruct", SCALAR = "scalar" }
    "numpy._core.records" { RECORD = "record" }
    "numpy._core._methods" {
        ALL = "_all", AMAX = "_amax", AMIN = "_amin", ANY = "_any", CLIP = "_clip",
        DUMP = "_dump", DUMPS = "_dumps", MEAN = "_mean", PROD = "_prod", STD = "_std",
        SUM = "_sum", VAR = "_var",
    }
    "numpy.lib._iotools" {
        CONVERSION_WARNING = "ConversionWarning", CONVERTER_ERROR = "ConverterError",
        CONVERTER_LOCK_ERROR = "ConverterLockError",
    }
    "numpy.linalg" { LIN_ALG_ERROR = "LinAlgError" }
    "numpy.ma" { MASK_ERROR = "MaskError", MA_ERROR = "MAError" }
    "numpy.polynomial.polyutils" { POLY_DOMAIN_ERROR = "PolyDomainError" }
}

/// Import an object named like an entry point: `module:object.attr`, where the module is `numpy` if
/// there is none (`npy_import_entry_point`).
pub fn entry_point<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    let (module, path) = name.split_once(':').unwrap_or(("numpy", name));
    let mut object = py.import(PyString::new(py, module))?.into_any();
    for attr in path.split('.') {
        object = object.getattr(attr)?;
    }
    Ok(object)
}
