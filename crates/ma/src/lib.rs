//! Arrays with missing values: a port of `numpy.ma`, plus the functions on
//! structured arrays of `numpy.lib.recfunctions`, which need masked arrays.

pub mod array;
pub mod extras;
pub mod functions;
pub mod masks;
pub mod mrecords;
pub mod recfunctions;
