//! Averages, percentiles, covariances (`numpy/lib/_function_base_impl.py`).

mod averages;
mod covariance;
pub(crate) mod quantiles;

pub use averages::{Average, average, average_with_weights};
pub use covariance::{Cov, corrcoef, cov};
pub use quantiles::{Quantile, median, percentile, quantile};
