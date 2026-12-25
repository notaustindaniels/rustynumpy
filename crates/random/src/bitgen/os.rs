//! Entropy from the operating system (the role of `secrets.randbits` in `bit_generator.pyx`).

use num_bigint::BigUint;
use rustynumpy_core::Result;

/// Fill `buf` with cryptographically strong random bytes from the operating system.
///
/// Fails with an `OSError` if the system has no usable source.
pub fn fill_os_random(buf: &mut [u8]) -> Result<()> {
    imp::fill(buf).map_err(|e| {
        rustynumpy_core::err!(Os, "cannot read random bytes from the operating system: {e}")
    })
}

/// A uniformly distributed integer of `words * 32` bits.
pub(crate) fn random_bits(words: usize) -> Result<BigUint> {
    let mut bytes = Vec::new();
    let len = words.checked_mul(4).filter(|&n| bytes.try_reserve_exact(n).is_ok());
    let Some(len) = len else {
        rustynumpy_core::bail!(Memory, "cannot allocate an entropy pool of {words} words");
    };
    bytes.resize(len, 0);
    fill_os_random(&mut bytes)?;
    Ok(BigUint::from_bytes_be(&bytes))
}

#[cfg(unix)]
fn from_device(buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(buf)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod imp {
    use std::ffi::{c_uint, c_void};
    use std::io::{Error, ErrorKind};

    unsafe extern "C" {
        fn getrandom(buf: *mut c_void, len: usize, flags: c_uint) -> isize;
    }

    pub fn fill(mut buf: &mut [u8]) -> std::io::Result<()> {
        while !buf.is_empty() {
            // SAFETY: the pointer and length describe `buf`.
            let got = unsafe { getrandom(buf.as_mut_ptr().cast(), buf.len(), 0) };
            if got > 0 {
                buf = &mut buf[got as usize..];
                continue;
            }
            let error = Error::last_os_error();
            if got < 0 && error.kind() == ErrorKind::Interrupted {
                continue;
            }
            // Old kernels and some sandboxes lack the system call.
            return super::from_device(buf);
        }
        Ok(())
    }
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
mod imp {
    use std::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn getentropy(buf: *mut c_void, len: usize) -> c_int;
    }

    pub fn fill(buf: &mut [u8]) -> std::io::Result<()> {
        // The system call refuses more than 256 bytes at once.
        for chunk in buf.chunks_mut(256) {
            // SAFETY: the pointer and length describe `chunk`.
            if unsafe { getentropy(chunk.as_mut_ptr().cast(), chunk.len()) } != 0 {
                super::from_device(chunk)?;
            }
        }
        Ok(())
    }
}

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))
))]
mod imp {
    pub use super::from_device as fill;
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;

    const USE_SYSTEM_PREFERRED_RNG: u32 = 2;

    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(algorithm: *mut c_void, buf: *mut u8, len: u32, flags: u32) -> i32;
    }

    pub fn fill(buf: &mut [u8]) -> std::io::Result<()> {
        for chunk in buf.chunks_mut(1 << 30) {
            // SAFETY: the pointer and length describe `chunk`; a null algorithm is
            // what this flag asks for.
            let status = unsafe {
                BCryptGenRandom(
                    std::ptr::null_mut(),
                    chunk.as_mut_ptr(),
                    chunk.len() as u32,
                    USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status < 0 {
                return Err(std::io::Error::other(format!("BCryptGenRandom failed: {status:#x}")));
            }
        }
        Ok(())
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub fn fill(_buf: &mut [u8]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}
