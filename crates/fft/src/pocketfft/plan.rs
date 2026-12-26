//! Choice of the algorithm and plan cache: `pocketfft_c`, `pocketfft_r` and `get_plan` of
//! `fft/pocketfft/pocketfft_hdronly.h`.

use std::sync::{Arc, Mutex, PoisonError};

use rustynumpy_core::{Result, bail};
use rustynumpy_math::{c64, c128};

use super::blue::FftBlue;
use super::buffer::{Scratch, no_memory};
use super::cfftp::Cfftp;
use super::num::{Cmplx, Real, Value};
use super::rfftp::Rfftp;
use super::util::{cost_guess, good_size_cmplx, largest_prime_factor};

/// No array can be this long; below it, size computations cannot overflow.
const MAX_LENGTH: usize = 1 << 58;

fn check_length(length: usize) -> Result<()> {
    if length == 0 {
        bail!(Runtime, "zero-length FFT requested");
    }
    if length > MAX_LENGTH {
        return Err(no_memory());
    }
    Ok(())
}

/// Whether Bluestein's algorithm is expected to beat the mixed-radix one, whose cost is
/// `weight * cost_guess(length)`.
fn prefers_bluestein(length: usize, weight: f64) -> bool {
    if length < 50 {
        return false;
    }
    let largest = largest_prime_factor(length);
    if largest.checked_mul(largest).is_some_and(|square| square <= length) {
        return false;
    }
    let direct = weight * cost_guess(length);
    // The factor 1.5 is an empirical correction of pocketfft.
    let bluestein = 2.0 * cost_guess(good_size_cmplx(2 * length - 1)) * 1.5;
    bluestein < direct
}

enum ComplexPlan<T> {
    Pack(Cfftp<T>),
    Blue(FftBlue<T>),
}

/// Plan for complex transforms of one length.
///
/// The transforms are not normalised: forward and backward multiply by `length` in total.
pub struct PocketfftC<T: Real> {
    plan: ComplexPlan<T>,
    length: usize,
}

impl<T: Real> PocketfftC<T> {
    /// Fails with a `RuntimeError` if `length` is 0 and with a `MemoryError` if there is no
    /// memory for the tables.
    pub fn new(length: usize) -> Result<Self> {
        check_length(length)?;
        let plan = if prefers_bluestein(length, 1.0) {
            ComplexPlan::Blue(FftBlue::new(length)?)
        } else {
            ComplexPlan::Pack(Cfftp::new(length)?)
        };
        Ok(PocketfftC { plan, length })
    }

    /// Transform `c` in place and multiply it by `fct`. Fails only for lack of memory.
    ///
    /// Panics if `c` has another length than the plan.
    pub fn exec(&self, c: &mut [T::Complex], fct: T, forward: bool) -> Result<()> {
        let mut scratch = Scratch::<Cmplx<T>>::complex::<T>(self.scratch_len())?;
        // SAFETY: `T::Complex` is `num_complex::Complex<T>`, which has the layout of `Cmplx<T>`.
        let c = unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr().cast(), c.len()) };
        self.exec_with(c, &mut scratch, fct, forward);
        Ok(())
    }

    /// Number of complex values [`PocketfftC::exec_with`] needs as scratch space.
    pub(super) fn scratch_len(&self) -> usize {
        match &self.plan {
            ComplexPlan::Pack(_) => self.length,
            ComplexPlan::Blue(blue) => blue.scratch_len(),
        }
    }

    /// `V::LANES` transforms at once.
    pub(super) fn exec_with<V: Value<T>>(
        &self,
        c: &mut [Cmplx<V>],
        scratch: &mut [Cmplx<V>],
        fct: T,
        forward: bool,
    ) {
        match (&self.plan, forward) {
            (ComplexPlan::Pack(plan), true) => plan.exec::<true, V>(c, scratch, fct),
            (ComplexPlan::Pack(plan), false) => plan.exec::<false, V>(c, scratch, fct),
            (ComplexPlan::Blue(plan), true) => plan.exec::<true, V>(c, scratch, fct),
            (ComplexPlan::Blue(plan), false) => plan.exec::<false, V>(c, scratch, fct),
        }
    }
}

enum RealPlan<T> {
    Pack(Rfftp<T>),
    Blue(FftBlue<T>),
}

/// Plan for real transforms of one length.
///
/// Spectra are stored in as many real numbers as the data, in the order
/// `R0, R1, I1, R2, I2, ..`. The last imaginary part, which is 0, is left out if the length
/// is even.
pub struct PocketfftR<T: Real> {
    plan: RealPlan<T>,
    length: usize,
}

impl<T: Real> PocketfftR<T> {
    /// Fails with a `RuntimeError` if `length` is 0 and with a `MemoryError` if there is no
    /// memory for the tables.
    pub fn new(length: usize) -> Result<Self> {
        check_length(length)?;
        let plan = if prefers_bluestein(length, 0.5) {
            RealPlan::Blue(FftBlue::new(length)?)
        } else {
            RealPlan::Pack(Rfftp::new(length)?)
        };
        Ok(PocketfftR { plan, length })
    }

    /// Transform `c` in place and multiply it by `fct`: data to spectrum if `forward`, else
    /// spectrum to data. Fails only for lack of memory.
    ///
    /// Panics if `c` has another length than the plan.
    pub fn exec(&self, c: &mut [T], fct: T, forward: bool) -> Result<()> {
        let mut scratch = Scratch::<T>::new::<T>(self.scratch_len())?;
        self.exec_with(c, &mut scratch, fct, forward);
        Ok(())
    }

    /// Number of values [`PocketfftR::exec_with`] needs as scratch space.
    pub(super) fn scratch_len(&self) -> usize {
        match &self.plan {
            RealPlan::Pack(_) => self.length,
            RealPlan::Blue(blue) => blue.real_scratch_len(),
        }
    }

    /// `V::LANES` transforms at once.
    pub(super) fn exec_with<V: Value<T>>(
        &self,
        c: &mut [V],
        scratch: &mut [V],
        fct: T,
        forward: bool,
    ) {
        match (&self.plan, forward) {
            (RealPlan::Pack(plan), true) => plan.exec::<true, V>(c, scratch, fct),
            (RealPlan::Pack(plan), false) => plan.exec::<false, V>(c, scratch, fct),
            (RealPlan::Blue(plan), true) => plan.exec_real::<true, V>(c, scratch, fct),
            (RealPlan::Blue(plan), false) => plan.exec_real::<false, V>(c, scratch, fct),
        }
    }
}

/// What the cache needs to know about a plan.
pub trait Plan: Sized {
    fn build(length: usize) -> Result<Self>;
    /// Length of the transforms.
    fn length(&self) -> usize;
    /// Size of the tables in bytes.
    fn table_bytes(&self) -> usize;
}

impl<T: Real> Plan for PocketfftC<T> {
    fn build(length: usize) -> Result<Self> {
        Self::new(length)
    }
    fn length(&self) -> usize {
        self.length
    }
    fn table_bytes(&self) -> usize {
        match &self.plan {
            ComplexPlan::Pack(plan) => plan.table_bytes(),
            ComplexPlan::Blue(plan) => plan.table_bytes(),
        }
    }
}

impl<T: Real> Plan for PocketfftR<T> {
    fn build(length: usize) -> Result<Self> {
        Self::new(length)
    }
    fn length(&self) -> usize {
        self.length
    }
    fn table_bytes(&self) -> usize {
        match &self.plan {
            RealPlan::Pack(plan) => plan.table_bytes(),
            RealPlan::Blue(plan) => plan.table_bytes(),
        }
    }
}

/// The most recently used plans of one type.
pub struct PlanCache<P> {
    /// Most recent first.
    plans: Mutex<Vec<Arc<P>>>,
}

/// Number of plans a cache keeps.
const CACHE_SIZE: usize = 16;
/// Larger plans are not kept, so that a single big transform does not occupy memory forever.
const MAX_CACHED_BYTES: usize = 1 << 21;

impl<P: Plan> PlanCache<P> {
    const fn new() -> Self {
        PlanCache { plans: Mutex::new(Vec::new()) }
    }

    fn find(plans: &mut [Arc<P>], length: usize) -> Option<Arc<P>> {
        let at = plans.iter().position(|p| p.length() == length)?;
        plans[..=at].rotate_right(1);
        Some(plans[0].clone())
    }

    /// Plan for transforms of this length, from the cache if possible.
    pub fn get(&self, length: usize) -> Result<Arc<P>> {
        // The list is consistent at every point where a panic is possible.
        let lock = || self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(plan) = Self::find(&mut lock(), length) {
            return Ok(plan);
        }
        // Other threads can use the cache meanwhile.
        let plan = Arc::new(P::build(length)?);
        if plan.table_bytes() <= MAX_CACHED_BYTES {
            let mut plans = lock();
            if let Some(plan) = Self::find(&mut plans, length) {
                return Ok(plan);
            }
            plans.truncate(CACHE_SIZE - 1);
            plans.insert(0, plan.clone());
        }
        Ok(plan)
    }
}

/// Types with plan caches and a public complex type.
pub trait Cached: Sized {
    /// `num_complex::Complex<Self>`.
    type Complex;
    fn complex_plans() -> &'static PlanCache<PocketfftC<Self>>
    where
        Self: Real;
    fn real_plans() -> &'static PlanCache<PocketfftR<Self>>
    where
        Self: Real;
}

macro_rules! cached {
    ($($t:ty, $c:ty);*) => {$(
        impl Cached for $t {
            type Complex = $c;
            fn complex_plans() -> &'static PlanCache<PocketfftC<$t>> {
                static CACHE: PlanCache<PocketfftC<$t>> = PlanCache::new();
                &CACHE
            }
            fn real_plans() -> &'static PlanCache<PocketfftR<$t>> {
                static CACHE: PlanCache<PocketfftR<$t>> = PlanCache::new();
                &CACHE
            }
        }
    )*};
}
cached!(f32, c64; f64, c128);

/// Cached plan for complex transforms. Errors as in [`PocketfftC::new`].
pub fn complex_plan<T: Real>(length: usize) -> Result<Arc<PocketfftC<T>>> {
    T::complex_plans().get(length)
}

/// Cached plan for real transforms. Errors as in [`PocketfftR::new`].
pub fn real_plan<T: Real>(length: usize) -> Result<Arc<PocketfftR<T>>> {
    T::real_plans().get(length)
}
