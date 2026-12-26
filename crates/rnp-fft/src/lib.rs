//! NumPy's pocketfft in Rust.
//!
//! This is a port of `numpy.fft`: the C++ header library pocketfft by Martin
//! Reinecke and Peter Bell, which does the work; the ufuncs NumPy wraps around it;
//! and the Python functions on top. Results have the same bits as those of NumPy
//! on x86-64 Linux, for `f32` and `f64`, whatever the length, the strides or the
//! instruction set. Wherever the platform's sine and cosine agree with those of
//! glibc, that is; otherwise a few last bits of the twiddle factors differ.
//!
//! | Level | Functions |
//! |---|---|
//! | `numpy.fft`, contiguous arrays | [`fft`], [`ifft`], [`rfft`], [`irfft`], [`hfft`], [`ihfft`], [`fftn`], [`ifftn`], [`rfftn`], [`irfftn`], [`fftfreq`], [`rfftfreq`], [`fftshift`], [`ifftshift`], [`fftshiftn`], [`ifftshiftn`] |
//! | inner loops of the ufuncs | [`umath`] |
//! | strided arrays, any axes | [`nd`] |
//! | one transform, slice to slice | [`c2c()`], [`r2c()`], [`c2r()`] |
//! | plans | [`CfftPlan`], [`RfftPlan`] |
//!
//! Lengths whose prime factors are small are fastest. The others go through
//! Bluestein's algorithm, so no length takes more than `O(n log n)` operations;
//! [`util`] has functions that find a good length near a given one.
//!
//! A transform is called forward if the sign of its exponent is negative, and it
//! is never scaled by anything but the factor `fct` that most functions take.
//!
//! ```
//! use rnp_fft::{Norm, irfft, rfft};
//!
//! // One period of a cosine.
//! let a: [f64; 4] = [1.0, 0.0, -1.0, 0.0];
//! let spectrum = rfft(&a, None, Norm::Backward)?;
//! assert_eq!(spectrum.iter().map(|z| z.re).collect::<Vec<_>>(), [0.0, 2.0, 0.0]);
//! assert_eq!(irfft(&spectrum, None, Norm::Backward)?, a);
//! # Ok::<(), rnp_fft::FftError>(())
//! ```

mod bluestein;
mod cfftp;
mod error;
mod float;
mod helper;
mod lines;
pub mod nd;
mod plan;
mod rfftp;
mod scratch;
mod simd;
mod slices;
mod transforms;
mod twiddle;
pub mod umath;
pub mod util;

pub use error::{AxisCheck, ErrorClass, FftError};
pub use float::FftFloat;
pub use helper::{
    fftfreq, fftshift, fftshift_index, fftshiftn, ifftshift, ifftshift_index, ifftshiftn, rfftfreq,
};
pub use plan::{CfftPlan, RfftPlan};
pub use slices::{c2c, c2r, r2c};
pub use transforms::{Norm, fft, fftn, hfft, ifft, ifftn, ihfft, irfft, irfftn, rfft, rfftn};
