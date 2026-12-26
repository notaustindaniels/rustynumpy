//! Run-time selection of the vector instruction set.
//!
//! The levels correspond to the dispatch targets NumPy compiles its sorts for
//! (`X86_V3`, `X86_V4`, `AVX512_ICL` and `AVX512_SPR`, see `meson.build` and
//! `common/npy_cpu_features.c`). The level matters for more than speed: the
//! vector quicksorts order ties differently from the scalar code and from each
//! other, so matching NumPy bit for bit means choosing the same level that
//! NumPy would choose on the same machine.

use core::sync::atomic::{AtomicU8, Ordering};

/// A set of x86-64 vector extensions, ordered from least to most capable.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum SimdLevel {
    /// No vector sorts. The only level on targets other than x86-64.
    Scalar = 0,
    /// `X86_V3`: AVX2 sorts for 32 and 64-bit keys.
    Avx2 = 1,
    /// `X86_V4`: AVX-512 sorts for 32 and 64-bit keys.
    Avx512 = 2,
    /// `AVX512_ICL` (Ice Lake): adds 16-bit keys through VBMI2.
    Avx512Icl = 3,
    /// `AVX512_SPR` (Sapphire Rapids): half precision through AVX512-FP16.
    Avx512Spr = 4,
}

impl SimdLevel {
    /// All levels, least capable first.
    pub const ALL: [SimdLevel; 5] = [
        SimdLevel::Scalar,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
        SimdLevel::Avx512Icl,
        SimdLevel::Avx512Spr,
    ];

    fn from_u8(x: u8) -> SimdLevel {
        SimdLevel::ALL[x as usize]
    }
}

const UNSET: u8 = u8::MAX;
static LEVEL: AtomicU8 = AtomicU8::new(UNSET);

/// The best level this machine supports.
pub fn detected_level() -> SimdLevel {
    // NumPy tests every feature of a group before enabling it, including those
    // the sorts do not need themselves.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        macro_rules! all_detected {
            ($($feature:tt),*) => { true $(&& std::arch::is_x86_feature_detected!($feature))* };
        }
        if !all_detected!(
            "popcnt", "avx", "avx2", "f16c", "fma", "bmi1", "bmi2", "lzcnt", "movbe"
        ) {
            return SimdLevel::Scalar;
        }
        if !all_detected!("avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl") {
            return SimdLevel::Avx2;
        }
        if !all_detected!(
            "avx512vnni",
            "avx512ifma",
            "avx512vbmi",
            "avx512vbmi2",
            "avx512bitalg",
            "avx512vpopcntdq",
            "gfni",
            "vaes",
            "vpclmulqdq"
        ) {
            return SimdLevel::Avx512;
        }
        if !all_detected!("avx512fp16", "avx512bf16") {
            return SimdLevel::Avx512Icl;
        }
        SimdLevel::Avx512Spr
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    SimdLevel::Scalar
}

/// The level currently used by the sorts.
#[inline]
pub fn level() -> SimdLevel {
    match LEVEL.load(Ordering::Relaxed) {
        UNSET => set_max_level(SimdLevel::Avx512Spr),
        x => SimdLevel::from_u8(x),
    }
}

/// Limits the sorts to `max`, or to the best level of this machine if that is
/// lower, and returns the level now in effect.
///
/// This is the counterpart of NumPy's `NPY_DISABLE_CPU_FEATURES`. The setting is
/// global; sorts that are already running are not affected.
pub fn set_max_level(max: SimdLevel) -> SimdLevel {
    let level = detected_level().min(max);
    LEVEL.store(level as u8, Ordering::Relaxed);
    level
}

/// Runs a test at every level that this machine supports. Tests of results that depend
/// on the level must use this function, which lets only one of them run at a time.
#[cfg(test)]
pub(crate) fn at_every_level(mut test: impl FnMut(SimdLevel)) {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for level in SimdLevel::ALL {
        if set_max_level(level) == level {
            test(level);
        }
    }
    set_max_level(SimdLevel::Avx512Spr);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_round_trip() {
        for level in SimdLevel::ALL {
            assert_eq!(SimdLevel::from_u8(level as u8), level);
        }
        assert!(SimdLevel::Scalar < SimdLevel::Avx2);
    }

    #[test]
    fn level_never_exceeds_the_machine() {
        assert!(level() <= detected_level());
    }
}
