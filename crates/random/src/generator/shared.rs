//! A bit generator that several owners use (`BitGenerator.lock` in `random/bit_generator.pyx`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rustynumpy_core::error::Result;

use crate::bitgen::{
    BitGenerator, BitGeneratorState, MT19937, PCG64, PCG64DXSM, Philox, SFC64,
    bit_generator_by_name,
};
use crate::common::{FillKernel, Stream};

/// A bit generator behind a lock. Clones share it: what one draws, the others do not get.
///
/// ```
/// use rustynumpy_random::{Generator, PCG64, SharedBitGenerator};
/// let bits = SharedBitGenerator::from(PCG64::new(1)?);
/// let (a, b) = (Generator::new(bits.clone()), Generator::new(bits));
/// let first = (a.random(None)?, b.random(None)?);
/// let rng = Generator::new(PCG64::new(1)?);
/// assert_eq!(first.0.item::<f64>()?, rng.random(None)?.item::<f64>()?);
/// assert_eq!(first.1.item::<f64>()?, rng.random(None)?.item::<f64>()?);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SharedBitGenerator(Arc<Mutex<Box<dyn BitGenerator>>>);

impl SharedBitGenerator {
    /// Use the bit generator directly. Other threads have to wait until the guard is dropped, and
    /// methods of a [`Generator`](super::Generator) with the same bit generator would wait forever
    /// in this one.
    pub fn lock(&self) -> MutexGuard<'_, Box<dyn BitGenerator>> {
        // A draw that panicked leaves a valid state.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The name of its class: `"PCG64"`, for example.
    pub fn name(&self) -> &'static str {
        self.lock().name()
    }

    /// A snapshot of its state.
    pub fn state(&self) -> BitGeneratorState {
        self.lock().state()
    }

    /// Restore a snapshot. Fails with a `ValueError` if it is that of another kind of bit generator.
    pub fn set_state(&self, state: &BitGeneratorState) -> Result<()> {
        self.lock().set_state(state)
    }

    /// Is this the same bit generator, not only an equal one?
    pub fn is_same(&self, other: &SharedBitGenerator) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl From<Box<dyn BitGenerator>> for SharedBitGenerator {
    fn from(bits: Box<dyn BitGenerator>) -> SharedBitGenerator {
        SharedBitGenerator(Arc::new(Mutex::new(bits)))
    }
}
impl From<&SharedBitGenerator> for SharedBitGenerator {
    fn from(bits: &SharedBitGenerator) -> SharedBitGenerator {
        bits.clone()
    }
}
macro_rules! from_bit_generators {
    ($($t:ty)*) => {$(
        impl From<$t> for SharedBitGenerator {
            fn from(bits: $t) -> SharedBitGenerator {
                (Box::new(bits) as Box<dyn BitGenerator>).into()
            }
        }
    )*};
}
from_bit_generators!(MT19937 PCG64 PCG64DXSM Philox SFC64);

/// A new bit generator with a saved state.
impl TryFrom<&BitGeneratorState> for SharedBitGenerator {
    type Error = rustynumpy_core::Error;
    fn try_from(state: &BitGeneratorState) -> Result<SharedBitGenerator> {
        let mut bits = bit_generator_by_name(state.bit_generator(), 0)?;
        bits.set_state(state)?;
        bits.set_seed_seq(None);
        Ok(bits.into())
    }
}

impl Stream for SharedBitGenerator {
    type Bits = dyn BitGenerator;

    fn locked<R>(&self, body: impl FnOnce(&mut dyn BitGenerator) -> Result<R>) -> Result<R> {
        body(&mut **self.lock())
    }

    fn fill<T, K: FillKernel<T>>(&self, kernel: K, out: &mut [T]) -> Result<()> {
        let mut bits = self.lock();
        let bits = &mut **bits;
        macro_rules! for_type {
            ($($t:ty)*) => {
                $(if let Some(bits) = bits.downcast_mut::<$t>() {
                    if out.len() < 256 {
                        kernel.run(bits, out);
                    } else {
                        // The compiler can keep the state of a local copy in registers.
                        let mut copy = bits.clone();
                        kernel.run(&mut copy, out);
                        *bits = copy;
                    }
                    return Ok(());
                })*
            };
        }
        // One loop for each type, in which the calls are inlined.
        for_type!(PCG64 MT19937 PCG64DXSM Philox SFC64);
        kernel.run(bits, out);
        Ok(())
    }
}
