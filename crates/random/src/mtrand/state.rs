//! `RandomState.get_state` and `RandomState.set_state`.

use rustynumpy_core::bail;
use rustynumpy_core::error::Result;
use rustynumpy_core::warnings::{Category, warn};

use super::RandomState;
use crate::bitgen::{BitGeneratorState, Mt19937State};

/// The state of a [`RandomState`], a dictionary in NumPy.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// The state of the bit generator.
    pub bit_generator: BitGeneratorState,
    /// Is there a normal variate for the next call? 0 means no.
    pub has_gauss: i32,
    /// That variate, or 0.
    pub gauss: f64,
}

/// The state as a tuple, for an `MT19937` only: the name `"MT19937"`, its 624 words, the position in
/// them, `has_gauss` and `gauss`.
pub type LegacyState = (String, Vec<u32>, usize, i32, f64);

/// What [`RandomState::get_state`] returns and [`RandomState::set_state`] takes.
///
/// ```
/// use rustynumpy_random::RandomState;
/// use rustynumpy_random::mtrand::SavedState;
/// let rng = RandomState::new(5)?;
/// let saved = rng.get_state(true)?;
/// let SavedState::Tuple((name, key, pos, has_gauss, _)) = &saved else { panic!() };
/// assert_eq!((&name[..], key.len(), *pos, *has_gauss), ("MT19937", 624, 624, 0));
///
/// let first = rng.random_sample(3)?.to_vec::<f64>()?;
/// rng.set_state(saved)?;
/// assert_eq!(rng.random_sample(3)?.to_vec::<f64>()?, first);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum SavedState {
    /// The form of older versions of NumPy.
    Tuple(LegacyState),
    /// The form for all bit generators.
    Dict(State),
}

impl From<LegacyState> for SavedState {
    fn from(state: LegacyState) -> SavedState {
        SavedState::Tuple(state)
    }
}
/// Without a normal variate that is left over.
impl From<(String, Vec<u32>, usize)> for SavedState {
    fn from((name, key, pos): (String, Vec<u32>, usize)) -> SavedState {
        SavedState::Tuple((name, key, pos, 0, 0.0))
    }
}
impl From<State> for SavedState {
    fn from(state: State) -> SavedState {
        SavedState::Dict(state)
    }
}
/// Without a normal variate that is left over.
impl From<BitGeneratorState> for SavedState {
    fn from(bit_generator: BitGeneratorState) -> SavedState {
        SavedState::Dict(State { bit_generator, has_gauss: 0, gauss: 0.0 })
    }
}
impl From<&SavedState> for SavedState {
    fn from(state: &SavedState) -> SavedState {
        state.clone()
    }
}

impl RandomState {
    /// A snapshot of the state: as a tuple with `legacy`, the default of NumPy, and else as a
    /// [`State`].
    ///
    /// If the bit generator is no `MT19937`, `legacy` leads to a `RuntimeWarning` and is ignored.
    pub fn get_state(&self, legacy: bool) -> Result<SavedState> {
        let (state, is_mt19937) = {
            let inner = self.lock();
            let bit_generator = inner.bits.state();
            let state = State { bit_generator, has_gauss: inner.has_gauss, gauss: inner.gauss };
            (state, inner.has_mt19937())
        };
        if !legacy {
            return Ok(SavedState::Dict(state));
        }
        let BitGeneratorState::MT19937(Mt19937State { key, pos }) = &state.bit_generator else {
            warn(
                Category::Runtime,
                "get_state and legacy can only be used with the MT19937 BitGenerator. To silence \
                 this warning, set `legacy` to False.",
            )?;
            return Ok(SavedState::Dict(state));
        };
        if !is_mt19937 {
            bail!(
                Value,
                "legacy can only be True when the underlying bitgenerator is an instance of \
                 MT19937."
            );
        }
        let name = state.bit_generator.bit_generator().to_owned();
        Ok(SavedState::Tuple((name, key.to_vec(), *pos, state.has_gauss, state.gauss)))
    }

    /// Restore a state that [`get_state`](RandomState::get_state) has returned in either form.
    ///
    /// Fails with a `ValueError` for the state of another type of bit generator. As in NumPy, the
    /// normal variate that is left over is replaced nevertheless.
    pub fn set_state(&self, state: impl Into<SavedState>) -> Result<()> {
        let state = state.into();
        if let SavedState::Tuple((name, ..)) = &state
            && name != "MT19937"
        {
            bail!(Value, "set_state can only be used with legacy MT19937 state instances.");
        }
        let mut inner = self.lock();
        (inner.has_gauss, inner.gauss) = match &state {
            SavedState::Dict(state) => (state.has_gauss, state.gauss),
            SavedState::Tuple((.., has_gauss, gauss)) => (*has_gauss, *gauss),
        };
        match state {
            SavedState::Dict(state) => inner.bits.set_state(&state.bit_generator),
            SavedState::Tuple((_, key, pos, ..)) => {
                let set = |state| inner.bits.set_state(&BitGeneratorState::MT19937(state));
                if !matches!(inner.bits.state(), BitGeneratorState::MT19937(_)) {
                    // Any state of an `MT19937` fails here, and before the words are looked at.
                    return set(Mt19937State::new(&[0; 624], 0)?);
                }
                let pos = isize::try_from(pos).unwrap_or(isize::MAX);
                set(Mt19937State::new(&key, pos)?)
            }
        }
    }
}
