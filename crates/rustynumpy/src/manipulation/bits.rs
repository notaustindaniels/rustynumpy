//! Booleans as bits (`numpy/_core/src/multiarray/compiled_base.c`).

use crate::args::options::options;
use crate::error::Result;
use crate::{Array, ArrayLike, calls};
use rustynumpy_core::compiled;

/// Which bit of a byte belongs to the first of eight elements.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum BitOrder {
    /// `"big"`: the most significant one, so that the bits are in the order in which binary
    /// numbers are written.
    #[default]
    Big,
    /// `"little"`: the least significant one.
    Little,
}

impl BitOrder {
    fn engine(self) -> compiled::BitOrder {
        match self {
            BitOrder::Big => compiled::BitOrder::Big,
            BitOrder::Little => compiled::BitOrder::Little,
        }
    }
}

options! {
    /// Options of [`np::packbits`](crate::packbits). The axis can also be given directly.
    PackBits from axes {
        /// `axis=`: the axis along which eight elements become one. Without one, the array is
        /// flattened.
        axis: axes;
        /// `bitorder=`: which bit belongs to the first element.
        bitorder: value(BitOrder) = BitOrder::Big;
    }
}

/// `np.packbits(a, axis, bitorder)`: puts eight booleans into each byte of the result.
///
/// ```
/// # use rustynumpy as np;
/// let bits = np::packbits([true, false, false, false, false, false, true, true], ())?;
/// assert_eq!(bits, [0b1000_0011]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Integers count as true if they are not 0. The last byte is filled up with zeros.
///
/// # Errors
/// If these are neither booleans nor integers, or there is no such axis.
#[track_caller]
pub fn packbits(a: impl ArrayLike, options: impl Into<PackBits>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(None)?;
    Ok(calls::packbits(
        &a.asarray(),
        axis,
        options.bitorder.engine(),
    )?)
}

options! {
    /// Options of [`np::unpackbits`](crate::unpackbits). The axis can also be given directly.
    UnpackBits from axes {
        /// `axis=`: the axis along which each byte becomes eight elements. Without one, the array
        /// is flattened.
        axis: axes;
        /// `count=`: how many elements there are along the axis, since the last bits may have no
        /// meaning. If this is negative, it is the number of those to leave out.
        count: some_integer;
        /// `bitorder=`: which bit belongs to the first element.
        bitorder: value(BitOrder) = BitOrder::Big;
    }
}

/// `np.unpackbits(a, axis, count, bitorder)`: the bits of each byte, as zeros and ones.
///
/// ```
/// # use rustynumpy as np;
/// let bytes = np::array(vec![0b1000_0011u8]);
/// assert_eq!(np::unpackbits(&bytes, ())?, [1, 0, 0, 0, 0, 0, 1, 1]);
/// assert_eq!(np::unpackbits(&bytes, np::UnpackBits::new().count(3))?, [1, 0, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The result has the dtype `np::uint8`; `astype(np::bool_)` makes booleans of it.
///
/// # Errors
/// If the elements are not of the type `np::uint8`, or there is no such axis.
#[track_caller]
pub fn unpackbits(a: impl ArrayLike, options: impl Into<UnpackBits>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(None)?;
    Ok(calls::unpackbits(
        &a.asarray(),
        axis,
        options.count,
        options.bitorder.engine(),
    )?)
}
