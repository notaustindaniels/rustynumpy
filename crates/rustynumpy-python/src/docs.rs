//! The docstrings of core objects that NumPy's C code contains. The others are added by
//! `_add_newdocs.py`.

use crate::support::docs::Docs;

const CLASS_GETITEM: (&str, &std::ffi::CStr) = (
    "__class_getitem__",
    c"__class_getitem__($type, object, /)\n--\n\n",
);

pub static NDARRAY: &Docs = &[
    ("__complex__", c"__complex__($self, /)\n--\n\ncomplex(self)"),
    (
        "__format__",
        c"__format__($self, spec, /)\n--\n\nformat(self[, spec])",
    ),
    ("__sizeof__", c"__sizeof__($self, /)\n--\n\nSize in memory."),
    ("_set_dtype", c"_set_dtype($self, object, /)\n--\n\n"),
    ("_set_shape", c"_set_shape($self, object, /)\n--\n\n"),
];

pub static DTYPE: &Docs = &[CLASS_GETITEM];

/// NumPy's text has the same typing error.
pub static STRING_DTYPE: &Docs = &[
    (
        "coerce",
        c"Controls hether non-string values should be coerced to string",
    ),
    (
        "na_object",
        c"The missing value object associated with the dtype instance",
    ),
];

pub static STRING_DTYPE_METHODS: &Docs =
    &[("__reduce__", c"Reduction method for a StringDType object")];

pub static DTYPE_META: &std::ffi::CStr =
    c"Preliminary NumPy API: The Type of NumPy DTypes (metaclass)";

pub static NDITER: &Docs = &[
    ("__copy__", c"__copy__($self, /)\n--\n\n"),
    ("__enter__", c"__enter__($self, /)\n--\n\n"),
];

pub static DISPATCHER: &Docs = &[("__reduce__", c"__reduce__($self, /)\n--\n\n")];

/// Scalars of every type.
pub static GENERIC: &Docs = &[
    (
        "__array__",
        c"sc.__array__(dtype) return 0-dim array from scalar with specified dtype",
    ),
    ("__array_interface__", c"Array protocol: Python side"),
    ("__array_priority__", c"Array priority."),
    ("__array_struct__", c"Array protocol: struct"),
    (
        "__array_wrap__",
        c"__array_wrap__ implementation for scalar types",
    ),
    ("__format__", c"NumPy array scalar formatter"),
    ("__sizeof__", c"__sizeof__($self, /)\n--\n\n"),
];

pub static INTEGER: &Docs = &[
    ("denominator", c"denominator of value (1)"),
    ("numerator", c"numerator of value (the value itself)"),
];

pub static VOID: &Docs = &[
    ("base", c"base object"),
    ("dtype", c"dtype object"),
    ("flags", c"integer value of flags"),
];

/// A concrete type of scalars.
pub static SCALAR: &Docs = &[CLASS_GETITEM];

pub static FUNCTIONS: &Docs = &[
    (
        "_blas_supports_fpe",
        c"_blas_supports_fpe($self, object, /)\n--\n\nBLAS FPE support pass None, True, or False and returns new value",
    ),
    (
        "_dlpack_registry_replace",
        c"unsafe testing helper to swap out dlpack registry",
    ),
    ("_finfo_get_realdtype", c"_finfo_get_realdtype($self, object, /)\n--\n\n"),
    ("_get_extobj_dict", c"_get_extobj_dict($self, /)\n--\n\n"),
    ("_get_madvise_hugepage", c"_get_madvise_hugepage($self, /)\n--\n\n"),
    ("_get_ndarray_c_version", c"_get_ndarray_c_version($self, /)\n--\n\n"),
    ("_get_sfloat_dtype", c"_get_sfloat_dtype($self, /)\n--\n\n"),
    (
        "_place",
        c"Insert vals sequentially into equivalent 1-d positions indicated by mask.",
    ),
    (
        "_reload_guard",
        c"_reload_guard($self, /)\n--\n\nGive a warning on reload and big warning in sub-interpreters.",
    ),
    ("_set_madvise_hugepage", c"_set_madvise_hugepage($self, object, /)\n--\n\n"),
    (
        "_set_numpy_warn_if_no_mem_policy",
        c"_set_numpy_warn_if_no_mem_policy($self, object, /)\n--\n\nChange the warn if no mem policy flag for testing.",
    ),
    ("_unique_hash", c"Collect unique values via a hash map."),
];
