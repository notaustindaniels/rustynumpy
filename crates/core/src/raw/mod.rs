//! Raw data and bits: `frombuffer`, `fromfile`, `fromstring`, `bincount`,
//! `digitize`, `interp`, `packbits`, `base_repr`, ...
//!
//! `tofile` is a method of [`NdArray`](crate::NdArray), like `tobytes` and `byteswap`.

mod bits;
mod buffer;
mod count;
mod file;
mod interp;
mod item;
mod repr;
mod text;
mod tofile;
mod unique;

pub use bits::{
    BitOrder, PackbitsOpts, UnpackbitsOpts, packbits, packbits_with, unpackbits, unpackbits_with,
};
pub use buffer::{Buffer, FrombufferOpts, frombuffer, frombuffer_with};
pub use count::{BincountOpts, bincount, bincount_with, digitize, monotonicity};
pub use file::{
    FromfileOpts, FromstringOpts, fromfile, fromfile_from, fromfile_with, fromstring,
    fromstring_with,
};
pub use interp::{InterpOpts, interp, interp_complex, interp_with};
pub use repr::{BaseReprOpts, base_repr, base_repr_with, binary_repr};
pub use tofile::TofileOpts;
pub use unique::unique_hash;
