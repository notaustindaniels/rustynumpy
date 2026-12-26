//! Numbers that have a name.
#![allow(non_upper_case_globals)]

/// `np.pi`: the circumference of a circle divided by its diameter, 3.14159…
pub const pi: f64 = std::f64::consts::PI;

/// `np.e`: the base of the natural logarithm, 2.71828…
pub const e: f64 = std::f64::consts::E;

/// `np.euler_gamma`: the Euler–Mascheroni constant, 0.57721…
#[expect(clippy::excessive_precision, reason = "the digits of NumPy")]
pub const euler_gamma: f64 = 0.577215664901532860606512090082402431;

/// `np.inf`: positive infinity.
pub const inf: f64 = f64::INFINITY;

/// `np.nan`: not a number. It is not equal to itself; use [`np::isnan`](crate::isnan).
pub const nan: f64 = f64::NAN;
