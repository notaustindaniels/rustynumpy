//! Which instruction set the matrix kernels use (the counterpart of OpenBLAS's
//! `DYNAMIC_ARCH` core selection).

use std::cell::Cell;
use std::sync::OnceLock;

/// Instruction set levels, named after the x86-64 psABI levels. Other
/// architectures always use `Base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Level {
    /// Portable code compiled for the target's baseline.
    Base = 1,
    /// SSE4.2 machines. No kernel gains from it, so it runs the `Base` kernels.
    V2 = 2,
    /// AVX2 and FMA.
    V3 = 3,
    /// AVX-512 F/BW/CD/DQ/VL.
    V4 = 4,
}

impl Level {
    /// Every level, lowest first.
    pub const ALL: [Level; 4] = [Level::Base, Level::V2, Level::V3, Level::V4];

    fn from_u8(v: u8) -> Option<Level> {
        Level::ALL.into_iter().find(|&l| l as u8 == v)
    }
}

/// The highest level this CPU supports.
pub fn detected() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        let v3 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let v4 = v3
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512cd")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl");
        if v4 {
            return Level::V4;
        }
        if v3 {
            return Level::V3;
        }
        if is_x86_feature_detected!("sse4.2") && is_x86_feature_detected!("popcnt") {
            return Level::V2;
        }
    }
    Level::Base
}

/// Parse a value of `RUSTYNUMPY_CPU`; `None` if it names no level.
fn parse(name: &str) -> Option<Level> {
    match name.trim().to_ascii_lowercase().as_str() {
        "base" => Some(Level::Base),
        "v2" => Some(Level::V2),
        "v3" => Some(Level::V3),
        "v4" => Some(Level::V4),
        _ => None,
    }
}

/// The level of this process: what the CPU supports, capped by the environment
/// variable `RUSTYNUMPY_CPU` (`base`, `v2`, `v3` or `v4`; anything else is
/// ignored). Decided once.
fn process_level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let cap = std::env::var("RUSTYNUMPY_CPU").ok().and_then(|v| parse(&v));
        detected().min(cap.unwrap_or(Level::V4))
    })
}

thread_local! {
    /// Level used by this thread; 0 until it is first asked for.
    static CURRENT: Cell<u8> = const { Cell::new(0) };
}

/// The level kernels called from this thread use.
#[inline]
pub fn current() -> Level {
    match Level::from_u8(CURRENT.get()) {
        Some(level) => level,
        None => {
            let level = process_level();
            CURRENT.set(level as u8);
            level
        }
    }
}

/// Run `f` with the kernels of `level` (or of the best supported level below
/// it). Parallel kernels hand the choice on to their workers. For tests and
/// benchmarks.
#[doc(hidden)]
pub fn with_level<R>(level: Level, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.set(self.0);
        }
    }
    let _restore = Restore(CURRENT.replace(level.min(detected()) as u8));
    f()
}
