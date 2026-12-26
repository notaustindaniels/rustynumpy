//! `average`, `median`, `quantile`, `percentile`, `cov` and `corrcoef`
//! (`lib/_function_base_impl.py`).

mod average;
mod cov;
pub(crate) mod lanes;
mod median;
mod method;
pub(crate) mod quantile;
pub(crate) mod scalars;

pub use average::{AverageOpts, AverageResult, average, average_with};
pub use cov::{CorrcoefOpts, CovOpts, corrcoef, corrcoef_with, cov, cov_with};
#[doc(hidden)]
pub use median::median_watched;
pub use median::{MedianOpts, median, median_with};
pub use method::QuantileMethod;
pub use quantile::{QuantileOpts, percentile, percentile_with, quantile, quantile_with};
