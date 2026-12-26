//! The generalized ufuncs of `numpy.fft._pocketfft_umath` (`fft/_pocketfft_umath.cpp`).
//!
//! They take the points and a factor for the results. The number of output points cannot follow
//! from the operands, so `out=` is required.

use std::sync::LazyLock;

use rustynumpy_core::bail;
use rustynumpy_core::dtype::{DTypeClass, TypeNum};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopDef, LoopFn, UFunc};

use crate::pocketfft::Real;
use crate::pocketfft::loops::{fft_loop, irfft_loop, rfft_loop};

// The loops ask for more than `LoopFn` promises: the output must not overlap an input, unless it
// is that input with the same strides. The engine copies an output that overlaps an input in any
// other way, and the operands of the real transforms have different dtypes.

unsafe fn complex<T: Real, const FORWARD: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    // SAFETY: the contract of `LoopFn`, and see above.
    unsafe { fft_loop::<T>(args, dims, steps, FORWARD) }
}

unsafe fn real_to_complex<T: Real, const ODD: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    if !ODD && dims[0] > 0 && dims[2] == 1 {
        // NumPy only fails if there are few such transforms. For more it leaves the output as it
        // is, which may be memory without contents.
        bail!(Runtime, "zero-length FFT requested");
    }
    // SAFETY: as above.
    unsafe { rfft_loop::<T>(args, dims, steps, ODD) }
}

unsafe fn complex_to_real<T: Real>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    // SAFETY: as above.
    unsafe { irfft_loop::<T>(args, dims, steps) }
}

/// `double` comes first, as in NumPy: single precision data with a plain number as factor is
/// transformed in double precision.
fn build(name: &str, signature: &str, inputs: [&str; 3], kernels: [LoopFn; 3]) -> UFunc {
    let row = |(types, kernel): (&str, LoopFn)| {
        let class = |c| DTypeClass::Concrete(TypeNum::from_char(c).expect("a type character"));
        LoopDef::new(types.chars().map(class), kernel)
    };
    let rows = inputs.into_iter().zip(kernels).map(row).collect();
    UFunc::new(name, 2, 1, Identity::None, Some(signature), rows).expect("a valid ufunc")
}

const COMPLEX: [&str; 3] = ["DdD", "FfF", "GgG"];
const REAL_TO_COMPLEX: [&str; 3] = ["ddD", "ffF", "ggG"];
const COMPLEX_TO_REAL: [&str; 3] = ["Ddd", "Fff", "Ggg"];

/// `fft(points, factor, out=)`: forward transforms of complex numbers.
pub static FFT: LazyLock<UFunc> = LazyLock::new(|| {
    let kernels: [LoopFn; 3] = [complex::<f64, true>, complex::<f32, true>, complex::<f64, true>];
    build("fft", "(n),()->(m)", COMPLEX, kernels)
});

/// `ifft(points, factor, out=)`: backward transforms of complex numbers.
pub static IFFT: LazyLock<UFunc> = LazyLock::new(|| {
    let kernels: [LoopFn; 3] =
        [complex::<f64, false>, complex::<f32, false>, complex::<f64, false>];
    build("ifft", "(m),()->(n)", COMPLEX, kernels)
});

/// `rfft_n_even(points, factor, out=)`: the first half of the spectra of `2 m - 2` real numbers,
/// where `m` is the number of points of the output. An `m` of 1 is a `RuntimeError`.
pub static RFFT_N_EVEN: LazyLock<UFunc> = LazyLock::new(|| {
    let kernels: [LoopFn; 3] = [
        real_to_complex::<f64, false>,
        real_to_complex::<f32, false>,
        real_to_complex::<f64, false>,
    ];
    build("rfft_n_even", "(n),()->(m)", REAL_TO_COMPLEX, kernels)
});

/// `rfft_n_odd(points, factor, out=)`: the same for `2 m - 1` real numbers.
pub static RFFT_N_ODD: LazyLock<UFunc> = LazyLock::new(|| {
    let kernels: [LoopFn; 3] =
        [real_to_complex::<f64, true>, real_to_complex::<f32, true>, real_to_complex::<f64, true>];
    build("rfft_n_odd", "(n),()->(m)", REAL_TO_COMPLEX, kernels)
});

/// `irfft(points, factor, out=)`: real numbers from the first half of their spectrum.
pub static IRFFT: LazyLock<UFunc> = LazyLock::new(|| {
    let kernels: [LoopFn; 3] =
        [complex_to_real::<f64>, complex_to_real::<f32>, complex_to_real::<f64>];
    build("irfft", "(m),()->(n)", COMPLEX_TO_REAL, kernels)
});
