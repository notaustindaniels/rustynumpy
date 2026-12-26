//! The state of bit generators as nested dictionaries (`state` in `random/_mt19937.pyx`,
//! `random/_pcg64.pyx`, `random/_philox.pyx` and `random/_sfc64.pyx`).

use num_bigint::BigInt;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::{bail, err};

use crate::bitgen::{BitGeneratorState, Mt19937State, Pcg64State, PhiloxState, Sfc64State};

/// A value in the dictionary that `BitGenerator.state` returns in Python.
///
/// ```
/// use rustynumpy_random::bitgen::{BitGenerator, BitGeneratorState, PCG64};
/// use rustynumpy_random::generator::StateValue;
/// let state = PCG64::new(12345)?.state();
/// let tree = StateValue::from(&state);
/// assert_eq!(tree.get("bit_generator")?, &StateValue::Text("PCG64".into()));
/// assert_eq!(tree.get("has_uint32")?, &StateValue::Integer(0.into()));
/// assert_eq!(BitGeneratorState::try_from(&tree)?, state);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateValue {
    /// A string.
    Text(String),
    /// An integer.
    Integer(BigInt),
    /// An array of `uint32`.
    Words32(Vec<u32>),
    /// An array of `uint64`.
    Words64(Vec<u64>),
    /// A dictionary in the order of NumPy.
    Dict(Vec<(String, StateValue)>),
}

impl StateValue {
    fn dict<const N: usize>(items: [(&str, StateValue); N]) -> StateValue {
        StateValue::Dict(items.into_iter().map(|(key, value)| (key.to_owned(), value)).collect())
    }

    /// The value of a key. A `TypeError` if this is no dictionary, and a `ValueError` if the key is
    /// missing.
    pub fn get(&self, key: &str) -> Result<&StateValue> {
        let StateValue::Dict(items) = self else { bail!(Type, "state must be a dict") };
        match items.iter().find(|(name, _)| name == key) {
            Some((_, value)) => Ok(value),
            None => Err(err!(Value, "the state has no key '{key}'")),
        }
    }

    fn integer<T: for<'a> TryFrom<&'a BigInt>>(&self, key: &str) -> Result<T> {
        let StateValue::Integer(value) = self.get(key)? else {
            bail!(Type, "'{key}' must be an integer");
        };
        T::try_from(value).map_err(|_| err!(Overflow, "'{key}' is out of range: {value}"))
    }

    fn words<const N: usize>(&self, key: &str) -> Result<[u64; N]> {
        let StateValue::Words64(words) = self.get(key)? else {
            bail!(Type, "'{key}' must be an array of uint64");
        };
        <[u64; N]>::try_from(&words[..])
            .map_err(|_| err!(Value, "'{key}' must have {N} elements, but has {}", words.len()))
    }
}

impl From<&BitGeneratorState> for StateValue {
    fn from(state: &BitGeneratorState) -> StateValue {
        let integer = |value: u128| StateValue::Integer(value.into());
        let words = |words: &[u64]| StateValue::Words64(words.to_vec());
        let name = ("bit_generator", StateValue::Text(state.bit_generator().to_owned()));
        let has = |has_uint32: i32| ("has_uint32", StateValue::Integer(has_uint32.into()));
        match state {
            BitGeneratorState::MT19937(Mt19937State { key, pos }) => {
                let key = StateValue::Words32(key.to_vec());
                let pos = integer(*pos as u128);
                StateValue::dict([name, ("state", StateValue::dict([("key", key), ("pos", pos)]))])
            }
            BitGeneratorState::PCG64(state) | BitGeneratorState::PCG64DXSM(state) => {
                let (lcg, inc) = (integer(state.state), integer(state.inc));
                StateValue::dict([
                    name,
                    ("state", StateValue::dict([("state", lcg), ("inc", inc)])),
                    has(state.has_uint32),
                    ("uinteger", integer(state.uinteger.into())),
                ])
            }
            BitGeneratorState::Philox(state) => {
                let inner = [("counter", words(&state.counter)), ("key", words(&state.key))];
                StateValue::dict([
                    name,
                    ("state", StateValue::dict(inner)),
                    ("buffer", words(&state.buffer)),
                    ("buffer_pos", integer(state.buffer_pos as u128)),
                    has(state.has_uint32),
                    ("uinteger", integer(state.uinteger.into())),
                ])
            }
            BitGeneratorState::SFC64(state) => StateValue::dict([
                name,
                ("state", StateValue::dict([("state", words(&state.state))])),
                has(state.has_uint32),
                ("uinteger", integer(state.uinteger.into())),
            ]),
        }
    }
}

/// Fails with a `TypeError`, `ValueError` or `OverflowError` for something else than the state of
/// one of the five bit generators.
impl TryFrom<&StateValue> for BitGeneratorState {
    type Error = Error;

    fn try_from(tree: &StateValue) -> Result<BitGeneratorState> {
        let StateValue::Text(name) = tree.get("bit_generator")? else {
            bail!(Type, "'bit_generator' must be a string");
        };
        let state = tree.get("state")?;
        let buffered = || Ok::<_, Error>((tree.integer("has_uint32")?, tree.integer("uinteger")?));
        Ok(match &name[..] {
            "MT19937" => {
                let StateValue::Words32(key) = state.get("key")? else {
                    bail!(Type, "'key' must be an array of uint32");
                };
                BitGeneratorState::MT19937(Mt19937State::new(key, state.integer("pos")?)?)
            }
            "PCG64" | "PCG64DXSM" => {
                let (lcg, inc) = (state.integer("state")?, state.integer("inc")?);
                let (has_uint32, uinteger) = buffered()?;
                let state = Pcg64State { state: lcg, inc, has_uint32, uinteger };
                match &name[..] {
                    "PCG64" => BitGeneratorState::PCG64(state),
                    _ => BitGeneratorState::PCG64DXSM(state),
                }
            }
            "Philox" => {
                let (counter, key) = (state.words("counter")?, state.words("key")?);
                let (buffer, buffer_pos) = (tree.words("buffer")?, tree.integer("buffer_pos")?);
                let (has_uint32, uinteger) = buffered()?;
                BitGeneratorState::Philox(PhiloxState {
                    counter,
                    key,
                    buffer,
                    buffer_pos,
                    has_uint32,
                    uinteger,
                })
            }
            "SFC64" => {
                let state = state.words("state")?;
                let (has_uint32, uinteger) = buffered()?;
                BitGeneratorState::SFC64(Sfc64State { state, has_uint32, uinteger })
            }
            _ => bail!(Value, "{name} is not a known BitGenerator module."),
        })
    }
}
