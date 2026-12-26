//! `numpy.nditer`, `numpy.flatiter` and `numpy.broadcast`.

pub mod construct;
pub mod flat;
mod iterator;
mod multi;

pub use flat::{FLATITER, flatiter};
pub use iterator::{NDITER, allocated, nested_iters};
pub use multi::BROADCAST;
