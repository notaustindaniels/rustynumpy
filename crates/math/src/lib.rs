//! Numerical kernels that know nothing about arrays: a port of NumPy's
//! `npymath` and `npysort`, plus the BLAS kernels `numpy.linalg` and `matmul`
//! need. Everything here works on scalars, slices and raw pointers.

pub mod blas;
pub mod cmath;
pub mod dragon4;
pub mod fpe;
pub mod half;
pub mod parallel;
pub mod real;
pub mod sorting;

pub use ::half::f16;
#[allow(non_camel_case_types)]
pub type c64 = num_complex::Complex<f32>;
#[allow(non_camel_case_types)]
pub type c128 = num_complex::Complex<f64>;
