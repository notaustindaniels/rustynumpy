//! Facts about dtypes: limits of number types (`_core/getlimits.py`), the hierarchy of scalar
//! types (`_core/numerictypes.py`, `_core/_type_aliases.py`), helpers of
//! `lib/_type_check_impl.py` and the data of `_array_api_info.py`.

use crate::pytext::repr_str;

mod array_api;
mod hierarchy;
mod limits;
mod type_check;

pub use array_api::{ArrayNamespaceInfo, Capabilities};
pub use hierarchy::{
    AbstractType, DTypeKind, PYTHON_SCALAR_TYPES, SCALAR_TYPES, SCTYPE_DICT, SCTYPES, ScalarClass,
    TYPECODES, isdtype, issctype, issubdtype, sctype2char,
};
pub use limits::{FInfo, IInfo, finfo, iinfo};
pub use type_check::{
    common_type, iscomplexobj, isrealobj, mintypecode, mintypecode_with, typename,
};

/// `repr` of a `str`, for messages.
pub(super) fn python_repr(text: &str) -> String {
    repr_str(&text.chars().map(u32::from).collect::<Vec<_>>())
}
