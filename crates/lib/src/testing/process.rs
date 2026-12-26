//! What tests want to know about the platform and the process.

use std::sync::OnceLock;
use std::time::Instant;

use rustynumpy_core::{Result, bail};

/// Do pointers have 64 bits?
pub const IS_64BIT: bool = size_of::<isize>() == 8;
/// Does this run as WebAssembly?
pub const IS_WASM: bool = cfg!(target_family = "wasm");
/// Is musl the C library?
pub const IS_MUSL: bool = cfg!(target_env = "musl");
/// Never: this is no Python interpreter.
pub const IS_PYPY: bool = false;
/// Never: this is no Python interpreter.
pub const IS_PYSTON: bool = false;
/// Do matrices of any size work in linear algebra? The port of LAPACK has 64-bit indices.
pub const HAS_LAPACK64: bool = IS_64BIT;
/// Do matrix products report floating point errors?
pub const BLAS_SUPPORTS_FPE: bool = true;

/// Size of the virtual memory of this process in bytes. `None` if the system does not say it.
/// `NotImplementedError` on other systems than Linux, as in NumPy, which there needs an
/// additional library or raises the error itself.
pub fn memusage() -> Result<Option<i64>> {
    if !cfg!(target_os = "linux") {
        bail!(NotImplemented, "");
    }
    Ok(process_status(22))
}

/// How long the process has been running in user mode, in hundredths of a second. Where the
/// system does not say it, the time since the first call.
pub fn jiffies() -> i64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let start = *START.get_or_init(Instant::now);
    process_status(13).unwrap_or_else(|| (start.elapsed().as_secs_f64() * 100.0) as i64)
}

/// A field of `/proc/self/stat`; the number of the process is field 0.
fn process_status(field: usize) -> Option<i64> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    // Field 1 is the name of the program in parentheses, which may contain spaces.
    let (_, rest) = text.rsplit_once(')')?;
    rest.split_whitespace().nth(field.checked_sub(2)?)?.parse().ok()
}
