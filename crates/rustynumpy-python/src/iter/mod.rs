//! Iterator objects.

pub mod broadcast;
pub mod flatiter;
pub mod nditer;

use crate::prelude::*;

pub fn init(py: Python<'_>) -> PyResult<()> {
    flatiter::init(py)?;
    nditer::init(py)?;
    broadcast::init(py)
}
