//! Conversion of array elements between dtypes.
//!
//! [`get_cast`] returns a strided kernel for a pair of dtypes; everything that
//! copies or converts array data (`astype`, assignment, ufunc buffering) goes
//! through it.

mod numeric;

use std::sync::Arc;

pub use numeric::CastTo;

use crate::dtype::DType;
use crate::error::Result;

/// Converts `n` elements from `src` to `dst`. Pointers may be unaligned; the
/// two regions must not overlap unless they are identical in place.
pub type CastFn = unsafe fn(
    src: *const u8,
    src_stride: isize,
    dst: *mut u8,
    dst_stride: isize,
    n: usize,
) -> Result<()>;

/// Closure form of [`CastFn`] for parametric conversions.
pub type DynCast = dyn Fn(*const u8, isize, *mut u8, isize, usize) -> Result<()> + Send + Sync;

/// A resolved conversion between two concrete dtypes.
#[derive(Clone)]
pub struct CastLoop {
    imp: Imp,
}

#[derive(Clone)]
enum Imp {
    Direct(CastFn),
    Dyn(Arc<DynCast>),
}

impl CastLoop {
    pub fn direct(f: CastFn) -> CastLoop {
        CastLoop { imp: Imp::Direct(f) }
    }
    pub fn from_closure(
        f: impl Fn(*const u8, isize, *mut u8, isize, usize) -> Result<()> + Send + Sync + 'static,
    ) -> CastLoop {
        CastLoop { imp: Imp::Dyn(Arc::new(f)) }
    }

    /// Convert `n` elements.
    ///
    /// # Safety
    /// `src` and `dst` must be valid for `n` elements of the source and target
    /// dtype at the given strides.
    #[inline]
    pub unsafe fn call(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        match &self.imp {
            Imp::Direct(f) => unsafe { f(src, src_stride, dst, dst_stride, n) },
            Imp::Dyn(f) => f(src, src_stride, dst, dst_stride, n),
        }
    }
}

/// Kernel converting elements of `from` into elements of `to`, regardless of
/// casting safety (callers check that with `can_cast`).
pub fn get_cast(from: &DType, to: &DType) -> Result<CastLoop> {
    if !from.is_refcounted() && from.is_equivalent(to) {
        return Ok(copy_loop(from.itemsize()));
    }
    if from.is_native()
        && to.is_native()
        && let Some(f) = numeric::numeric_cast(from.num(), to.num())
    {
        return Ok(CastLoop::direct(f));
    }
    crate::bail!(NotImplemented, "cast from {from:?} to {to:?} is not implemented yet")
}

/// Plain byte copy of elements of `size` bytes.
pub fn copy_loop(size: usize) -> CastLoop {
    unsafe fn copy<const N: usize>(
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        if ss == N as isize && ds == N as isize {
            unsafe { std::ptr::copy(src, dst, n * N) };
            return Ok(());
        }
        for i in 0..n as isize {
            unsafe {
                let v = (src.wrapping_offset(i * ss) as *const [u8; N]).read();
                (dst.wrapping_offset(i * ds) as *mut [u8; N]).write(v);
            }
        }
        Ok(())
    }
    match size {
        1 => CastLoop::direct(copy::<1>),
        2 => CastLoop::direct(copy::<2>),
        4 => CastLoop::direct(copy::<4>),
        8 => CastLoop::direct(copy::<8>),
        16 => CastLoop::direct(copy::<16>),
        _ => CastLoop::from_closure(move |src, ss, dst, ds, n| {
            for i in 0..n as isize {
                unsafe {
                    std::ptr::copy(src.wrapping_offset(i * ss), dst.wrapping_offset(i * ds), size)
                };
            }
            Ok(())
        }),
    }
}
