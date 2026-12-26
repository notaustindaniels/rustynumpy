//! Parameters of the QR algorithm (`f2c_lapack.c`: `iparmq` and constants of `?laqr0`).

use rustynumpy_math::blas::RealScalar;

/// Larger matrices are reduced by [`super::laqr0`], others by [`super::lahqr`].
pub const NMIN: usize = 75;
/// No sweep follows an aggressive early deflation if more than this percentage of the
/// window deflated.
pub const NIBBLE: usize = 14;
/// Matrices up to this order are always left to [`super::lahqr`].
pub(super) const NTINY: usize = 15;
/// If nothing deflates for so many iterations, the deflation window grows.
pub(super) const KEXNW: usize = 5;
/// [`super::laqr0`] tries exceptional shifts each time that nothing has deflated for so
/// many iterations. The interval of [`super::lahqr`] is [`KEXSH`].
pub(super) const KEXSH_SWEEPS: usize = 6;
/// See [`KEXSH_SWEEPS`].
pub(super) const KEXSH: usize = 10;

/// Number of simultaneous shifts for an active block of the order `nh`: even, at least
/// 2.
pub fn shift_count(nh: usize) -> usize {
    let ns = match nh {
        0..30 => 2,
        30..60 => 4,
        60..150 => 10,
        150..590 => {
            // In single precision, as in LAPACK.
            let log2 = RealScalar::round((nh as f32).ln() / 2.0f32.ln());
            10.max(nh / log2 as usize)
        }
        590..3000 => 64,
        3000..6000 => 128,
        _ => 256,
    };
    2.max(ns - ns % 2)
}

/// Order of the deflation window for an active block of the order `nh`.
pub fn window_order(nh: usize) -> usize {
    let ns = shift_count(nh);
    if nh <= 500 { ns } else { 3 * ns / 2 }
}
