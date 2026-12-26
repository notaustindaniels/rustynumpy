//! More functions on masked arrays (`ma/extras.py`).
//!
//! Except for the functions about places of masked elements, everything here is a variant of a
//! function of the same name for plain arrays: joining, set operations, averages, covariances.
//! Arguments are anything that converts to a [`MaArg`](crate::MaArg).
//!
//! ```
//! use rustynumpy_ma::MaskedArray;
//! use rustynumpy_ma::extras::{average_with, clump_unmasked, AverageOpts};
//! let x = MaskedArray::with_mask([1.0, 2.0, 3.0, 4.0], [false, false, true, false])?;
//! let opts = AverageOpts { weights: Some([3, 1, 0, 0].into()), ..Default::default() };
//! assert_eq!(average_with(&x, &opts)?.average.item::<f64>()?, Some(1.25));
//! let clumps = clump_unmasked(&x)?;
//! assert_eq!((clumps.len(), clumps[0].stop), (2, Some(2)));
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod apply;
mod average;
mod compress;
mod concatenator;
mod covariance;
mod median;
mod poly;
mod setops;
mod stacking;
mod unmasked;

pub use apply::{apply_along_axis, apply_over_axes};
pub use average::{AverageOpts, AverageResult, average, average_with};
pub use compress::{
    compress_cols, compress_nd, compress_rowcols, compress_rows, mask_cols, mask_cols_with,
    mask_rowcols, mask_rows, mask_rows_with, MaskRowsOpts,
};
pub use concatenator::{MaItem, mr_};
pub use covariance::{MaCorrcoefOpts, MaCovOpts, corrcoef, corrcoef_with, cov, cov_with};
pub use median::{MaMedianOpts, median, median_with};
pub use poly::{vander, vander_with};
pub use setops::{
    MaEdiff1dOpts, MaIsinOpts, MaSetOpts, MaUniqueOpts, MaUniqueResult, ediff1d, ediff1d_with,
    in1d, in1d_with, intersect1d, intersect1d_with, isin, isin_with, setdiff1d, setdiff1d_with,
    setxor1d, setxor1d_with, union1d, unique, unique_with,
};
pub use stacking::{
    MaStackOpts, atleast_1d, atleast_2d, atleast_3d, column_stack, count_masked, diagflat, dstack,
    hsplit, hstack, hstack_with, masked_all, masked_all_like, row_stack, row_stack_with, stack,
    stack_with, vstack, vstack_with,
};
pub use unmasked::{
    MaNdEnumerate, NotMaskedContiguous, NotMaskedEdges, clump_masked, clump_unmasked,
    flatnotmasked_contiguous, flatnotmasked_edges, ndenumerate, ndenumerate_all,
    notmasked_contiguous, notmasked_edges,
};
