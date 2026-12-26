//! `numpy.fft._pocketfft_umath` (`fft/_pocketfft_umath.cpp`).

use rustynumpy_fft::gufuncs;

use super::table::{Entry, Module, own_ufunc};

/// The module.
pub static MODULE: Module =
    Module::new(c"numpy.fft._pocketfft_umath", &[ENTRIES]).once_per_process();

#[rustfmt::skip]
static ENTRIES: &[Entry] = &[
    own_ufunc(c"fft", &gufuncs::FFT, "complex forward FFT\n"),
    own_ufunc(c"ifft", &gufuncs::IFFT, "complex backward FFT\n"),
    own_ufunc(c"rfft_n_even", &gufuncs::RFFT_N_EVEN, "real forward FFT for even n\n"),
    own_ufunc(c"rfft_n_odd", &gufuncs::RFFT_N_ODD, "real forward FFT for odd n\n"),
    own_ufunc(c"irfft", &gufuncs::IRFFT, "real backward FFT\n"),
];
