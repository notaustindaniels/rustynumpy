//! One-dimensional complex and real transforms (`fft/pocketfft/pocketfft_hdronly.h` and
//! `fft/_pocketfft_umath.cpp`).
//!
//! * [`PocketfftC`] and [`PocketfftR`]: plans that transform contiguous data in place.
//! * [`complex_plan`], [`real_plan`]: the same from a cache.
//! * [`loops`]: many transforms over strided memory, as needed by the gufuncs `fft`, `ifft`,
//!   `rfft_n_even`, `rfft_n_odd` and `irfft`.
//!
//! Results have the same bits as those of NumPy for x86-64. Only the `sin` and `cos` of the
//! platform's C library, from which the twiddle factors are computed, can make a difference.
//! There is no `long double`: it is `f64`.
//!
//! ```
//! use rustynumpy_fft::pocketfft::PocketfftR;
//!
//! let mut data = [1.0, 2.0, 3.0, 4.0];
//! let plan = PocketfftR::new(4)?;
//! plan.exec(&mut data, 1.0, true)?;
//! assert_eq!(data, [10.0, -2.0, 2.0, -2.0]); // R0, R1, I1, R2
//! plan.exec(&mut data, 0.25, false)?;
//! assert_eq!(data, [1.0, 2.0, 3.0, 4.0]);
//! # Ok::<(), rustynumpy_core::error::Error>(())
//! ```

mod blue;
mod buffer;
mod cfftp;
mod cube;
pub mod loops;
mod num;
mod plan;
mod radb;
mod radf;
mod radix;
mod rfftp;
mod simd;
pub mod twiddle;
pub mod util;

pub use num::Real;
pub use plan::{PocketfftC, PocketfftR, complex_plan, real_plan};
#[doc(hidden)]
pub use simd::set_portable_only;
