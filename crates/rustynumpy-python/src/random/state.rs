//! What `Generator` and `RandomState` consist of, and how they lend it out.

use super::{bitgens, class_name, with_lock};
use crate::prelude::*;
use crate::support::{Collect, Field, Instance, detach_if};
use pyo3::exceptions::PyValueError;
use rustynumpy_core::random_kernels::CBitGen;
use rustynumpy_core::random_kernels::distributions::BinomialCache;
use rustynumpy_core::random_kernels::legacy::AugBitGen;
use std::cell::Cell;

/// The fields of an instance.
pub struct State {
    /// The attribute `_bit_generator`, which can be replaced.
    bit_generator: Field,
    lock: Field,
    /// The bit generator that `bitgen` belongs to, which keeps it alive.
    owner: Field,
    /// Missing until `__init__` has run, or if the bit generator does not work.
    bitgen: Cell<Option<CBitGen>>,
    /// What `binomial` and `multinomial` remember.
    binomial: Cell<BinomialCache>,
    /// Whether there is a spare normal variate, and this variate. Only
    /// `RandomState` uses it.
    gauss: Cell<(i32, f64)>,
}

impl Collect for State {
    fn fields(&self) -> SmallVec<[&Field; 8]> {
        SmallVec::from_slice(&[&self.bit_generator, &self.lock, &self.owner])
    }
}

/// The state of an instance of `Generator` or `RandomState`.
pub fn state<'a>(slf: &'a Obj<'_>) -> &'a State {
    // SAFETY: only called for instances of the two classes, which have this
    // layout.
    unsafe { Instance::value(slf) }
}

pub fn new<'py>(cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    // SAFETY: the type has this layout.
    unsafe { Instance::create(cls, State::empty(cls.py())) }
}

impl State {
    fn empty(py: Python<'_>) -> Self {
        State {
            bit_generator: Field::none(py),
            lock: Field::none(py),
            owner: Field::none(py),
            bitgen: Cell::new(None),
            binomial: Cell::new(BinomialCache::default()),
            gauss: Cell::new((0, 0.0)),
        }
    }

    /// Cython's distribution wrappers pass the lock separately. Their
    /// caller owns the raw state throughout the call, even without the GIL.
    pub(super) fn borrowed(lock: Obj<'_>) -> Self {
        let state = Self::empty(lock.py());
        state.lock.set(lock);
        state
    }

    /// Starts to use a bit generator. `problem` is the message for objects that
    /// are none.
    pub fn attach(&self, bit_generator: &Obj<'_>, problem: &'static str) -> PyResult<()> {
        let py = bit_generator.py();
        self.bit_generator.set(bit_generator.clone());
        let capsule = bit_generator.getattr(intern!(py, "capsule"))?;
        if !bitgens::is_capsule(&capsule) {
            return Err(PyValueError::new_err(problem));
        }
        let owner = match bitgens::is_capsule_of(&capsule, bit_generator) {
            true => bit_generator.clone(),
            false => PyTuple::new(py, [bit_generator, &capsule])?.into_any(),
        };
        // The old bit generator must not be used any more when it goes.
        self.bitgen.set(bitgens::from_capsule(&capsule));
        self.owner.set(owner);
        self.lock.set(bit_generator.getattr(intern!(py, "lock"))?);
        Ok(())
    }

    pub fn bit_generator<'py>(&self, py: Python<'py>) -> Obj<'py> {
        self.bit_generator.get(py)
    }

    pub fn lock<'py>(&self, py: Python<'py>) -> Obj<'py> {
        self.lock.get(py)
    }

    pub fn gauss(&self) -> (i32, f64) {
        self.gauss.get()
    }

    pub fn set_gauss(&self, has_gauss: i32, gauss: f64) {
        self.gauss.set((has_gauss, gauss));
    }

    fn bitgen(&self) -> PyResult<CBitGen> {
        self.bitgen.get().ok_or_else(|| {
            PyValueError::new_err("The bit generator does not provide random numbers.")
        })
    }
}

/// Where random numbers come from: a bit generator together with everything
/// else that has to be kept from one draw to the next.
pub trait Source {
    /// The state while numbers are drawn. It is a copy, so that it can be used
    /// while other threads run Python code.
    type Rng;

    fn state(&self) -> &State;

    /// Takes the state. Called with the lock held.
    fn begin(&self) -> PyResult<Self::Rng>;

    /// Puts the state back.
    fn end(&self, _rng: Self::Rng) {}
}

/// For distributions that need nothing but the bit generator.
pub struct Plain<'a>(pub &'a State);

impl Source for Plain<'_> {
    type Rng = CBitGen;

    fn state(&self) -> &State {
        self.0
    }

    fn begin(&self) -> PyResult<CBitGen> {
        self.0.bitgen()
    }
}

/// For the binomial distribution, whose set-up is kept for the next draw.
pub struct Cached<'a>(pub &'a State);

impl Source for Cached<'_> {
    type Rng = (CBitGen, BinomialCache);

    fn state(&self) -> &State {
        self.0
    }

    fn begin(&self) -> PyResult<Self::Rng> {
        Ok((self.0.bitgen()?, self.0.binomial.get()))
    }

    fn end(&self, (_, cache): Self::Rng) {
        self.0.binomial.set(cache);
    }
}

/// For the distributions of `RandomState` that use normal variates, which come
/// in pairs.
pub struct Paired<'a>(pub &'a State);

impl Source for Paired<'_> {
    type Rng = AugBitGen<CBitGen>;

    fn state(&self) -> &State {
        self.0
    }

    fn begin(&self) -> PyResult<Self::Rng> {
        let (has_gauss, gauss) = self.0.gauss();
        Ok(AugBitGen {
            has_gauss,
            gauss,
            bit_generator: self.0.bitgen()?,
        })
    }

    fn end(&self, rng: Self::Rng) {
        self.0.set_gauss(rng.has_gauss, rng.gauss);
    }
}

/// Runs `f` with exclusive access to a source, like `with self.lock:`. If
/// `detach` is true, other Python threads can run meanwhile
/// (`with self.lock, nogil:`).
pub fn session<S: Source, T>(
    py: Python<'_>,
    source: &S,
    detach: bool,
    f: impl FnOnce(&mut S::Rng) -> T,
) -> PyResult<T> {
    let state = source.state();
    with_lock(&state.lock(py), || {
        let mut rng = source.begin()?;
        // Another thread could replace the bit generator.
        let _owner = state.owner.get(py);
        let result = detach_if(py, detach, || f(&mut rng));
        source.end(rng);
        Ok(result)
    })
}

/// `with self.lock:` for code that calls Python. `f` gets the bit generator.
pub fn locked<T>(
    py: Python<'_>,
    state: &State,
    f: impl FnOnce(&mut CBitGen) -> PyResult<T>,
) -> PyResult<T> {
    with_lock(&state.lock(py), || {
        let _owner = state.owner.get(py);
        f(&mut state.bitgen()?)
    })
}

/// `f'{self.__class__.__name__}({self.bit_generator.__class__.__name__})'`
pub fn str<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let bit_generator = state(slf).bit_generator(py);
    let text = format!(
        "{}({})",
        class_name(slf)?.str()?,
        class_name(&bit_generator)?.str()?
    );
    Ok(PyString::new(py, &text).into_any())
}

/// `f'{self} at 0x{id(self):X}'`
pub fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let text = format!("{} at 0x{:X}", slf.str()?, slf.as_ptr() as usize);
    Ok(PyString::new(slf.py(), &text).into_any())
}

pub fn get_bit_generator<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(state(slf).bit_generator(slf.py()))
}

pub fn set_bit_generator<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let none = slf.py().None().into_bound(slf.py());
    state(slf).bit_generator.set(value.unwrap_or(&none).clone());
    Ok(())
}
