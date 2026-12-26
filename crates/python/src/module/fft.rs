//! `numpy.fft._pocketfft_umath` (`fft/_pocketfft_umath.cpp`).

use super::table::{Entry, Module, missing_ufunc};

/// The module.
pub static MODULE: Module =
    Module::new(c"numpy.fft._pocketfft_umath", &[ENTRIES]).once_per_process();

#[rustfmt::skip]
static ENTRIES: &[Entry] = &[
    missing_ufunc(c"fft", 2, 1),
    missing_ufunc(c"ifft", 2, 1),
    missing_ufunc(c"rfft_n_even", 2, 1),
    missing_ufunc(c"rfft_n_odd", 2, 1),
    missing_ufunc(c"irfft", 2, 1),
];
