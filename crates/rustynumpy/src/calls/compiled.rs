//! Helpers behind functions for statistics (`compiled_base.c`).

use super::*;

/// `np.bincount(values, weights, minlength)`
pub fn bincount(
    values: &ArrayView<'_>,
    weights: Option<&ArrayView<'_>>,
    minlength: isize,
) -> Result<Array> {
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe {
        wrap(engine::compiled::bincount(
            values.raw(),
            weights.map(ArrayView::raw),
            minlength,
        )?)
    }
}

/// Whether an array of floats increases (1), decreases (-1), or neither (0).
pub fn monotonicity(bins: &ArrayView<'_>) -> Result<i32> {
    // SAFETY: the array can be read.
    unsafe { engine::compiled::monotonicity(bins.raw()) }
}

/// `np.packbits(array, axis, bitorder)`
pub fn packbits(
    array: &ArrayView<'_>,
    axis: Option<isize>,
    order: engine::compiled::BitOrder,
) -> Result<Array> {
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(engine::compiled::packbits(array.raw(), axis, order)?) }
}

/// `np.unpackbits(array, axis, count, bitorder)`
pub fn unpackbits(
    array: &ArrayView<'_>,
    axis: Option<isize>,
    count: Option<isize>,
    order: engine::compiled::BitOrder,
) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        wrap(engine::compiled::unpackbits(
            array.raw(),
            axis,
            count,
            order,
        )?)
    }
}

/// `np.interp(x, xp, fp, left, right)` for `f64` or complex values.
pub fn interp<T: engine::compiled::Ordinate>(
    x: &ArrayView<'_>,
    xp: &ArrayView<'_>,
    fp: &ArrayView<'_>,
    left: Option<T>,
    right: Option<T>,
) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        wrap(engine::compiled::interp(
            x.raw(),
            xp.raw(),
            fp.raw(),
            left,
            right,
        )?)
    }
}
