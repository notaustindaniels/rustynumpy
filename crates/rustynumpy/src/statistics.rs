//! Averages, percentiles, covariances (`numpy/lib/_function_base_impl.py`).

mod averages;
mod covariance;
pub(crate) mod quantiles;

pub(crate) use averages::fitting_weights;
pub use averages::{Average, average, average_with_weights};
pub use covariance::{Cov, corrcoef, cov};
pub(crate) use quantiles::along_one_axis;
pub use quantiles::{Quantile, median, percentile, quantile};
