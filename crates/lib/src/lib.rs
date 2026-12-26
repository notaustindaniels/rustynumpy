//! Array functions built on the core: a port of `numpy.lib`, `numpy.matrixlib`,
//! `numpy.rec` and `numpy.testing`.

pub mod apply;
pub mod functions;
pub mod histograms;
pub mod matrix;
pub mod nanfunctions;
mod number;
pub mod pad;
pub mod poly;
pub mod rec;
pub mod scimath;
pub mod setops;
mod slicing;
pub mod statistics;
pub mod testing;
pub mod type_check;
pub mod user_array;
