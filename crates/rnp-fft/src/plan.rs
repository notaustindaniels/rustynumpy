//! Plans for transforms of any length, and a cache of them.
//!
//! Ported from `pocketfft_c`, `pocketfft_r` and `get_plan` in
//! `numpy/fft/pocketfft/pocketfft_hdronly.h`.

use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use core::alloc::Layout;
use rnp_math::Complex;

use crate::bluestein::Fftblue;
use crate::cfftp::Cfftp;
use crate::error::FftError;
use crate::float::FftFloat;
use crate::rfftp::Rfftp;
use crate::scratch::Scratch;
use crate::simd::{Elem, Level, Mode};
use crate::util::{cost_guess, good_size_cmplx, largest_prime_factor};

/// Either the mixed-radix passes or Bluestein's algorithm.
enum Algorithm<D, T> {
    Direct(D),
    Bluestein(Fftblue<T>),
}

/// Checks `len` and decides whether to use Bluestein's algorithm. `weight` is
/// the cost of a direct transform relative to a complex one.
fn use_bluestein<T: FftFloat>(len: usize, weight: f64) -> Result<bool, FftError> {
    if len == 0 {
        return Err(FftError::ZeroLength);
    }
    // No data of that length can exist. Finding out now keeps the arithmetic
    // below from overflowing.
    Layout::array::<Complex<T>>(len).map_err(|_| FftError::OutOfMemory)?;
    if len < 50 {
        return Ok(false);
    }
    let factor = largest_prime_factor(len);
    if factor.checked_mul(factor).is_some_and(|sq| sq <= len) {
        return Ok(false);
    }
    let direct = weight * cost_guess(len);
    // The last factor is a fudge factor that appears to give good overall
    // performance.
    let bluestein = 2.0 * cost_guess(good_size_cmplx(2 * len - 1)) * 1.5;
    Ok(bluestein < direct)
}

/// Plan for complex transforms of one length.
pub struct CfftPlan<T: FftFloat> {
    len: usize,
    algorithm: Algorithm<Cfftp<T>, T>,
}

/// Plan for transforms of one length between real data and their spectra.
///
/// Spectra are in FFTPACK order, `r0, r1, i1, r2, i2, ...`, ending with a lone
/// real part if the length is even.
pub struct RfftPlan<T: FftFloat> {
    len: usize,
    algorithm: Algorithm<Rfftp<T>, T>,
}

impl<T: FftFloat> CfftPlan<T> {
    /// Plans transforms of `len` points.
    ///
    /// Fails with [`FftError::ZeroLength`] if `len` is zero and with
    /// [`FftError::OutOfMemory`] if there is no memory for the tables.
    pub fn new(len: usize) -> Result<CfftPlan<T>, FftError> {
        let algorithm = if use_bluestein::<T>(len, 1.0)? {
            Algorithm::Bluestein(Fftblue::new(len)?)
        } else {
            Algorithm::Direct(Cfftp::new(len)?)
        };
        Ok(CfftPlan { len, algorithm })
    }

    /// Like [`CfftPlan::new`], but reuses recently made plans. Can be called
    /// from any thread.
    pub fn get(len: usize) -> Result<Arc<CfftPlan<T>>, FftError> {
        T::complex_plans().get(len, CfftPlan::new)
    }

    /// Number of points.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Transforms `c` in place and multiplies the result by `fct`. The exponent
    /// is negative if `forward` and positive otherwise.
    ///
    /// Fails only if there is no memory for work space.
    ///
    /// # Panics
    /// If `c` does not have [`CfftPlan::len`] elements.
    pub fn exec(&self, c: &mut [Complex<T>], fct: T, forward: bool) -> Result<(), FftError> {
        assert_eq!(c.len(), self.len, "data do not have the length of the plan");
        let mut work = Scratch::new(self.work_len())?;
        // SAFETY: the buffers have the right sizes, and the CPU supports the
        // level it was asked for.
        unsafe {
            let data = c.as_mut_ptr().cast::<T>();
            let result = match Level::detect() {
                Level::Baseline => self.run::<T::One0>(data, work.as_mut_ptr(), forward),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => self.run::<T::One2>(data, work.as_mut_ptr(), forward),
            };
            scale_into(result, data, 2 * self.len, fct);
        }
        Ok(())
    }

    /// [`CfftPlan::exec`] with a negative exponent.
    pub fn forward(&self, c: &mut [Complex<T>], fct: T) -> Result<(), FftError> {
        self.exec(c, fct, true)
    }

    /// [`CfftPlan::exec`] with a positive exponent.
    pub fn backward(&self, c: &mut [Complex<T>], fct: T) -> Result<(), FftError> {
        self.exec(c, fct, false)
    }

    /// Elements of work space needed by [`CfftPlan::run`] besides the data.
    pub(crate) fn work_len(&self) -> usize {
        match &self.algorithm {
            Algorithm::Direct(_) => 2 * self.len,
            Algorithm::Bluestein(plan) => plan.work_len(),
        }
    }

    /// Whether [`CfftPlan::run`] leaves the result at the start of `work`.
    pub(crate) fn result_in_work(&self) -> bool {
        match &self.algorithm {
            Algorithm::Direct(plan) => plan.result_in_second(),
            Algorithm::Bluestein(_) => false,
        }
    }

    /// Transforms the data at `data` without scaling. Returns where the result
    /// is, either `data` or `work`.
    ///
    /// # Safety
    /// `data` must be valid for `2 * len` elements and `work`, which must not
    /// overlap it, for `work_len()`. The CPU must support `M::Isa`.
    pub(crate) unsafe fn run<M: Mode<T>>(
        &self,
        data: *mut M::E,
        work: *mut M::E,
        forward: bool,
    ) -> *mut M::E {
        // SAFETY: guaranteed by the caller.
        unsafe {
            match (&self.algorithm, forward) {
                (Algorithm::Direct(plan), true) => plan.passes::<M, true>(data, work),
                (Algorithm::Direct(plan), false) => plan.passes::<M, false>(data, work),
                (Algorithm::Bluestein(plan), true) => plan.fft::<M, true>(data, work),
                (Algorithm::Bluestein(plan), false) => plan.fft::<M, false>(data, work),
            }
        }
    }
}

impl<T: FftFloat> RfftPlan<T> {
    /// Plans transforms of `len` real points.
    ///
    /// Fails with [`FftError::ZeroLength`] if `len` is zero and with
    /// [`FftError::OutOfMemory`] if there is no memory for the tables.
    pub fn new(len: usize) -> Result<RfftPlan<T>, FftError> {
        let algorithm = if use_bluestein::<T>(len, 0.5)? {
            Algorithm::Bluestein(Fftblue::new(len)?)
        } else {
            Algorithm::Direct(Rfftp::new(len)?)
        };
        Ok(RfftPlan { len, algorithm })
    }

    /// Like [`RfftPlan::new`], but reuses recently made plans. Can be called
    /// from any thread.
    pub fn get(len: usize) -> Result<Arc<RfftPlan<T>>, FftError> {
        T::real_plans().get(len, RfftPlan::new)
    }

    /// Number of real points.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Transforms `c` in place and multiplies the result by `fct`: from real
    /// data to a spectrum in FFTPACK order with a negative exponent if
    /// `forward`, and from such a spectrum to real data with a positive
    /// exponent otherwise.
    ///
    /// Fails only if there is no memory for work space.
    ///
    /// # Panics
    /// If `c` does not have [`RfftPlan::len`] elements.
    pub fn exec(&self, c: &mut [T], fct: T, forward: bool) -> Result<(), FftError> {
        assert_eq!(c.len(), self.len, "data do not have the length of the plan");
        let mut work = Scratch::new(self.work_len())?;
        // SAFETY: as in `CfftPlan::exec`.
        unsafe {
            let data = c.as_mut_ptr();
            let result = match Level::detect() {
                Level::Baseline => self.run::<T::One0>(data, work.as_mut_ptr(), forward),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => self.run::<T::One2>(data, work.as_mut_ptr(), forward),
            };
            scale_into(result, data, self.len, fct);
        }
        Ok(())
    }

    /// [`RfftPlan::exec`] from real data to a spectrum.
    pub fn forward(&self, c: &mut [T], fct: T) -> Result<(), FftError> {
        self.exec(c, fct, true)
    }

    /// [`RfftPlan::exec`] from a spectrum to real data.
    pub fn backward(&self, c: &mut [T], fct: T) -> Result<(), FftError> {
        self.exec(c, fct, false)
    }

    /// Elements of work space needed by [`RfftPlan::run`] besides the data.
    pub(crate) fn work_len(&self) -> usize {
        match &self.algorithm {
            Algorithm::Direct(_) => self.len,
            Algorithm::Bluestein(plan) => 2 * self.len + plan.work_len(),
        }
    }

    /// Whether [`RfftPlan::run`] leaves the result at the start of `work`.
    pub(crate) fn result_in_work(&self, forward: bool) -> bool {
        match &self.algorithm {
            Algorithm::Direct(plan) if forward => plan.result_in_second::<true>(),
            Algorithm::Direct(plan) => plan.result_in_second::<false>(),
            Algorithm::Bluestein(_) => false,
        }
    }

    /// Transforms the data at `data` without scaling. Returns where the result
    /// is: `data` or somewhere in `work`.
    ///
    /// # Safety
    /// `data` must be valid for `len` elements and `work`, which must not
    /// overlap it, for `work_len()`. The CPU must support `M::Isa`.
    pub(crate) unsafe fn run<M: Mode<T>>(
        &self,
        data: *mut M::E,
        work: *mut M::E,
        forward: bool,
    ) -> *mut M::E {
        // SAFETY: guaranteed by the caller.
        unsafe {
            match (&self.algorithm, forward) {
                (Algorithm::Direct(plan), true) => plan.passes::<M, true>(data, work),
                (Algorithm::Direct(plan), false) => plan.passes::<M, false>(data, work),
                (Algorithm::Bluestein(plan), _) => plan.fft_real::<M>(data, work, forward),
            }
        }
    }
}

/// `dst[i] = src[i] * fct`, where `src` may be `dst`.
///
/// # Safety
/// Both must be valid for `n` elements and must not overlap partially.
#[inline]
pub(crate) unsafe fn scale_into<F: FftFloat, E: Elem<F>>(
    src: *const E,
    dst: *mut E,
    n: usize,
    fct: F,
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if fct == F::ONE {
            if src != dst.cast_const() {
                core::ptr::copy_nonoverlapping(src, dst, n);
            }
        } else if src == dst.cast_const() {
            for x in core::slice::from_raw_parts_mut(dst, n) {
                *x = x.scale(fct);
            }
        } else {
            let src = core::slice::from_raw_parts(src, n);
            for (i, x) in src.iter().enumerate() {
                *dst.add(i) = x.scale(fct);
            }
        }
    }
}

/// Plans that know their length and how much memory they take.
pub trait CachedPlan {
    /// Number of points.
    fn length(&self) -> usize;
    /// Approximate size in memory.
    fn bytes(&self) -> usize;
}

impl<T: FftFloat> CachedPlan for CfftPlan<T> {
    fn length(&self) -> usize {
        self.len
    }
    fn bytes(&self) -> usize {
        match &self.algorithm {
            Algorithm::Direct(plan) => plan.heap_bytes(),
            Algorithm::Bluestein(plan) => plan.heap_bytes(),
        }
    }
}

impl<T: FftFloat> CachedPlan for RfftPlan<T> {
    fn length(&self) -> usize {
        self.len
    }
    fn bytes(&self) -> usize {
        match &self.algorithm {
            Algorithm::Direct(plan) => plan.heap_bytes(),
            Algorithm::Bluestein(plan) => plan.heap_bytes(),
        }
    }
}

/// Most plans kept per type, as in pocketfft's own suggestion.
const MAX_PLANS: usize = 16;
/// Most memory kept per type. A plan that is bigger than this on its own takes
/// far less time to make than to execute, so nothing is lost by dropping it.
const MAX_BYTES: usize = 32 << 20;

/// Recently used plans, the latest last.
pub struct PlanCache<P> {
    plans: Mutex<Vec<Arc<P>>>,
}

impl<P: CachedPlan> PlanCache<P> {
    /// An empty cache.
    pub const fn new() -> PlanCache<P> {
        PlanCache { plans: Mutex::new(Vec::new()) }
    }

    /// Locks the cache, unless that takes longer than it is worth.
    ///
    /// Never waiting for long also means that a child process forked while
    /// another thread was holding the lock does not hang.
    fn lock(&self) -> Option<MutexGuard<'_, Vec<Arc<P>>>> {
        for attempt in 0..64 {
            match self.plans.try_lock() {
                Ok(guard) => return Some(guard),
                // The list is valid after every single operation on it.
                Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
                Err(TryLockError::WouldBlock) if attempt < 32 => core::hint::spin_loop(),
                Err(TryLockError::WouldBlock) => std::thread::yield_now(),
            }
        }
        None
    }

    fn find(plans: &mut [Arc<P>], len: usize) -> Option<Arc<P>> {
        let index = plans.iter().rposition(|p| p.length() == len)?;
        plans[index..].rotate_left(1);
        plans.last().cloned()
    }

    /// The plan for `len` points, made by `new` if it is not in the cache.
    pub fn get(
        &self,
        len: usize,
        new: impl FnOnce(usize) -> Result<P, FftError>,
    ) -> Result<Arc<P>, FftError> {
        if let Some(found) = self.lock().and_then(|mut plans| Self::find(&mut plans, len)) {
            return Ok(found);
        }
        let plan = Arc::new(new(len)?);
        if plan.bytes() > MAX_BYTES {
            return Ok(plan);
        }
        // Plans are dropped only after the lock is released.
        let mut dropped = Vec::new();
        if let Some(mut plans) = self.lock() {
            // Another thread may have been faster.
            if let Some(found) = Self::find(&mut plans, len) {
                return Ok(found);
            }
            plans.push(plan.clone());
            let mut total: usize = plans.iter().map(|p| p.bytes()).sum();
            while plans.len() > MAX_PLANS || total > MAX_BYTES {
                let oldest = plans.remove(0);
                total -= oldest.bytes();
                dropped.push(oldest);
            }
        }
        Ok(plan)
    }
}
