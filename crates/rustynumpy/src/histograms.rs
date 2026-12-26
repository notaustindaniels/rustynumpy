//! Histograms (`numpy/lib/_histograms_impl.py`).

mod bins;
mod counting;

pub use bins::BinRange;
pub use counting::*;
