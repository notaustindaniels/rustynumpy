//! Which vector instructions the engine uses.
//!
//! The kernels find out by themselves what the CPU can do. This module limits all of
//! them together, which is what NumPy's environment variables `NPY_DISABLE_CPU_FEATURES`
//! and `NPY_ENABLE_CPU_FEATURES` are for.

use crate::linalg_kernels::blas;
use crate::math::simd;
use crate::sort_kernels::cpu::{self as sorts, SimdLevel};

/// Extensions of x86-64 that there is special code for, from the least to the most
/// capable one. The names are NumPy's.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    /// What the compiler was allowed to use for the whole program.
    Baseline,
    /// AVX2, FMA, F16C and the bit manipulations that came with them.
    X86V3,
    /// AVX-512 with the F, BW, CD, DQ and VL extensions.
    X86V4,
    /// AVX-512 as in Ice Lake. Only sorting has special code for it.
    Avx512Icl,
    /// AVX-512 as in Sapphire Rapids. Only sorting has special code for it.
    Avx512Spr,
}

/// The best level that this machine supports.
pub fn detected() -> Level {
    match sorts::detected_level() {
        SimdLevel::Scalar => Level::Baseline,
        SimdLevel::Avx2 => Level::X86V3,
        SimdLevel::Avx512 => Level::X86V4,
        SimdLevel::Avx512Icl => Level::Avx512Icl,
        SimdLevel::Avx512Spr => Level::Avx512Spr,
    }
}

/// Keeps the engine from using instructions above `max`.
///
/// This holds for the whole process, but not for loops that somebody already looked up.
/// It is meant to be called before anything else, by whoever starts the engine.
pub fn limit(max: Level) {
    let (numbers, products, order) = match max {
        Level::Baseline => (
            simd::Level::Baseline,
            blas::SimdLevel::Portable,
            SimdLevel::Scalar,
        ),
        Level::X86V3 => (simd::Level::X86V3, blas::SimdLevel::Avx2, SimdLevel::Avx2),
        Level::X86V4 => (
            simd::Level::X86V4,
            blas::SimdLevel::Avx512,
            SimdLevel::Avx512,
        ),
        Level::Avx512Icl => (
            simd::Level::X86V4,
            blas::SimdLevel::Avx512,
            SimdLevel::Avx512Icl,
        ),
        Level::Avx512Spr => (
            simd::Level::X86V4,
            blas::SimdLevel::Avx512,
            SimdLevel::Avx512Spr,
        ),
    };
    simd::limit_level(numbers);
    blas::set_simd_level(products);
    sorts::set_max_level(order);
}

/// The macOS NumPy wheel uses Accelerate. The standalone Rust library
/// keeps the portable complex BLAS kernels, even on Apple silicon.
/// In particular, those kernels multiply a matrix product by 1 + 0i,
/// which changes infinities when the other component is NaN.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub mod apple {
    use std::sync::atomic::{AtomicBool, Ordering};

    static WHEEL_ORDER: AtomicBool = AtomicBool::new(false);

    /// Select the wheel's order for small complex products at engine startup.
    pub fn use_wheel_order() {
        WHEEL_ORDER.store(true, Ordering::Relaxed);
    }

    pub(crate) fn wheel_order() -> bool {
        WHEEL_ORDER.load(Ordering::Relaxed)
    }
}
