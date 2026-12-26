//! Fast Fourier transforms: a port of `numpy.fft`.
//!
//! [`fft`], [`rfft`] and their relatives transform along one axis, [`fft2`] and [`fftn`] along
//! several. [`fftfreq`] gives the frequencies of the results, and [`fftshift`] moves frequency
//! zero to the middle.
//!
//! ```
//! use rustynumpy_core::NdArray;
//! use rustynumpy_fft::{FftOpts, Norm, rfft_with, rfftfreq};
//!
//! let a = NdArray::from_shape_vec([3, 2], vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0])?;
//! let opts = FftOpts { axis: 0.into(), n: Some(8), norm: Norm::Ortho, ..Default::default() };
//! assert_eq!(rfft_with(&a, &opts)?.shape(), [5, 2]);
//! assert_eq!(rfftfreq(8, 1.0)?.to_vec::<f64>()?, [0.0, 0.125, 0.25, 0.375, 0.5]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

pub mod gufuncs;
pub mod helper;
pub mod pocketfft;
pub mod transforms;

pub use helper::{fftfreq, fftshift, ifftshift, rfftfreq};
pub use transforms::{
    Fft2Opts, FftOpts, FftnOpts, Norm, fft, fft_with, fft2, fft2_with, fftn, fftn_with, hfft,
    hfft_with, ifft, ifft_with, ifft2, ifft2_with, ifftn, ifftn_with, ihfft, ihfft_with, irfft,
    irfft_with, irfft2, irfft2_with, irfftn, irfftn_with, rfft, rfft_with, rfft2, rfft2_with,
    rfftn, rfftn_with,
};
