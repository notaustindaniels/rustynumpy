//! NumPy's npymath in Rust: half precision, complex numbers, the floating point status,
//! and the operations on elements behind the ufuncs.
//!
//! This is the bottom layer of rustynumpy. It has no dependencies.
//!
//! - [`real`], [`half_ops`], [`cmath`] and [`int`] have the ufuncs for single values,
//!   under the names they have in Python.
//! - [`simd`] has those that NumPy computes with vectorised code of its own, for whole
//!   arrays. [`pairwise`] adds up the elements of an array.
//! - [`fpstatus`] accesses the flags that `np.errstate` is about.
//! - [`Float`] and [`int::Int`] are the traits that make the functions generic.
//! - [`extint128`] has the 128-bit integers with which NumPy finds out whether arrays
//!   share memory.
//!
//! # Loops
//!
//! A loop that applies one of the functions to every element gives the results and the
//! flags of NumPy's loop, if it takes care of the following:
//!
//! - `exp`, `log`, `sin`, `cos` and `tanh` for `f32` and `f64`, and the product, the
//!   square and the magnitude of complex numbers have to come from [`simd`], also for
//!   arrays with one element. The functions for single values round differently.
//! - Some functions are not supposed to raise flags but do. The modules list them. Their
//!   loops have to discard the flags, for example with [`fpstatus::suppress`].
//! - If an operand is the same for the whole loop, that is, if its stride is zero, NumPy
//!   may use another formula or a faster algorithm: see [`real::PowerKernel`],
//!   [`real::clip_const`] and [`int::divisor`].
//!
//! # Scalars
//!
//! Python's operators for NumPy scalars use the same functions, with a few exceptions:
//!
//! - [`int::scalar`] has those for integers, which report overflow.
//! - Complex numbers are multiplied with [`cmath::multiply`], and their magnitude is
//!   [`cmath::absolute`].
//! - For `float16` see [`half_ops::floor_divide`] and [`half_ops::remainder`].
//! - NumPy ignores the flags of comparisons and of the unary operators.

pub mod cmath;
pub mod complex;
pub mod extint128;
pub mod float;
pub mod fpstatus;
pub mod half;
pub mod half_ops;
pub mod int;
mod libm;
pub mod pairwise;
pub mod real;
pub mod simd;

pub use complex::{Complex, c64, c128};
pub use float::Float;
pub use half::f16;
