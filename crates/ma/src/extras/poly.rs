//! Powers of the elements (`vander` in `ma/extras.py`).

use rustynumpy_core::manip::{self, VanderOpts};
use rustynumpy_core::{NdArray, Result};

use crate::MaArg;
use crate::functions::args::data_of;
use crate::masks::Mask;

/// The Vandermonde matrix of the elements of `x`: a row for each with its powers, the 0th one
/// last. Rows of masked elements are zero.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::vander};
/// let x = MaskedArray::with_mask([2, 3, 4], [false, true, false])?;
/// assert_eq!(vander(&x)?.to_vec::<i64>()?, [4, 2, 1, 0, 0, 0, 16, 4, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn vander(x: impl Into<MaArg>) -> Result<NdArray> {
    vander_with(x, &VanderOpts::default())
}

/// `np.ma.vander(x, n)`, or with [`VanderOpts::increasing`] the same for the other order.
pub fn vander_with(x: impl Into<MaArg>, opts: &VanderOpts) -> Result<NdArray> {
    let x = x.into();
    let out = manip::vander_with(&data_of(&x)?, opts)?;
    if let Mask::Array(mask) = x.mask() {
        out.set_i(&mask, 0)?;
    }
    Ok(out)
}
