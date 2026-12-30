//! Variable-width strings: `numpy.dtypes.StringDType` and its elements.
//!
//! [`VStringInfo`] has the parameters of a dtype (`stringdtype/dtype.c`),
//! [`VString`] is the storage of one element. The functions of this module work
//! on elements in array memory; what `NpyString_load`, `NpyString_pack` and
//! friends are for NumPy, [`text`], [`store`] and [`VString::new`] are here.

mod arena;
mod element;
mod info;

pub use arena::Binding;
pub use element::{
    ITEMSIZE, MAX_INLINE, PackedStorage, VString, adopt_copy, argmax, argmin, clear, compare,
    duplicate, fill, get, hash, is_nonzero, load, packed, set, store, text,
};
pub(crate) use element::{compare_present, decoded, equal_present};
pub use info::{Missing, Nan, VStringInfo, cast_safety, claim, common_instance};
