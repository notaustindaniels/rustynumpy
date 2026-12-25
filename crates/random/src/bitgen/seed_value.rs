//! Arguments that seed generators and their conversion to words (`_coerce_to_uint32_array` in
//! `bit_generator.pyx`, `int_to_array` in `_common.pyx`).

use std::fmt;
use std::sync::Arc;

use num_bigint::{BigInt, BigUint, Sign};
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::element::Element;
use rustynumpy_core::pytext;
use rustynumpy_core::{DType, NdArray, Result, bail};

use super::seed_sequence::{ISeedSequence, SeedSequence};

/// Entropy for a [`SeedSequence`]: an integer of any size, a string holding one, or a
/// sequence of these.
///
/// Converts from every Rust integer, `BigInt`, `BigUint`, strings, and vectors, arrays,
/// slices and iterators of them. Floating point numbers, which NumPy rejects at run
/// time, have no conversion. A string is only valid inside a sequence, as in NumPy.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SeedValue {
    /// A non-negative integer; negative ones are rejected when the value is used.
    Int(BigInt),
    /// Decimal digits, or hexadecimal digits after `0x`.
    Str(String),
    /// A sequence. It must not contain another sequence.
    Seq(Vec<SeedValue>),
}

impl SeedValue {
    /// The elements of an array of integers or strings as entropy, like passing an
    /// `ndarray` to `np.random.SeedSequence`.
    ///
    /// Fails with a `TypeError` unless the array is one-dimensional and holds integers or
    /// strings (or is empty). Object arrays are refused: convert their elements instead.
    pub fn from_array(a: &NdArray) -> Result<SeedValue> {
        let num = a.dtype().num();
        // Byte-swapped arrays take the general path.
        let is_uint32 = *a.dtype() == DType::U32;
        match a.shape() {
            // NumPy hands uint32 arrays to `concatenate`, which has its own words.
            [] if is_uint32 => {
                bail!(Value, "zero-dimensional arrays cannot be concatenated")
            }
            [] => bail!(Type, "len() of unsized object"),
            [0, ..] if !is_uint32 => return Ok(SeedValue::Seq(Vec::new())),
            [_] => {}
            shape if is_uint32 => bail!(
                Value,
                "all the input arrays must have same number of dimensions, but the array at \
                 index 0 has {} dimension(s) and the array at index 1 has 1 dimension(s)",
                shape.len()
            ),
            _ => bail!(Type, "SeedSequence does not accept nested sequences."),
        }
        match num {
            _ if num.is_unsigned() => Ok(a.to_vec::<u64>()?.into()),
            _ if num.is_signed() => Ok(a.to_vec::<i64>()?.into()),
            _ if num.is_float() || num.is_complex() => bail!(Type, "seed must be integer"),
            TypeNum::Unicode => string_elements(a),
            TypeNum::Bool => bail!(Type, "object of type 'numpy.bool' has no len()"),
            TypeNum::DateTime => bail!(Type, "object of type 'numpy.datetime64' has no len()"),
            // Elements of these types have a length.
            TypeNum::String | TypeNum::Void => {
                bail!(Type, "SeedSequence does not accept nested sequences.")
            }
            _ => bail!(Type, "seed must be an array of integers, not of {:?}", a.dtype()),
        }
    }
}

/// The elements of a one-dimensional `str_` array, without their padding.
fn string_elements(a: &NdArray) -> Result<SeedValue> {
    let (n_chars, swapped) = (a.itemsize() / 4, a.dtype().is_swapped());
    let element = |i: usize| -> Result<String> {
        let start = a.ptr_at(&[i])?;
        let mut chars: Vec<u32> = (0..n_chars)
            // SAFETY: `ptr_at` checked the index and an element is `n_chars` words long.
            .map(|k| unsafe { u32::read(start.add(4 * k)) })
            .map(|c| if swapped { c.swap_bytes() } else { c })
            .collect();
        chars.truncate(chars.iter().rposition(|&c| c != 0).map_or(0, |last| last + 1));
        let text = chars.into_iter();
        Ok(text.map(|c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)).collect())
    };
    (0..a.size()).map(|i| element(i).map(SeedValue::Str)).collect::<Result<_>>().map(SeedValue::Seq)
}

fn write_items(items: &[SeedValue], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "{item}")?;
    }
    Ok(())
}

/// Python's `repr`, with sequences written as lists.
impl fmt::Display for SeedValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SeedValue::Int(v) => write!(f, "{v}"),
            SeedValue::Str(s) => f.write_str(&pytext::repr_str(&code_points(s))),
            SeedValue::Seq(items) => {
                f.write_str("[")?;
                write_items(items, f)?;
                f.write_str("]")
            }
        }
    }
}

/// Writes a slice of values as the `repr` of a Python tuple.
pub(super) struct TupleRepr<'a>(pub &'a [SeedValue]);

impl fmt::Display for TupleRepr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(")?;
        write_items(self.0, f)?;
        f.write_str(if self.0.len() == 1 { ",)" } else { ")" })
    }
}

fn code_points(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

/// Split a seed into 32-bit words, least significant word first.
///
/// Every integer of a sequence contributes at least one word, so `[1, 2]` gives two
/// words whatever the integer type was. Fails with a `ValueError` for negative integers
/// and malformed strings and with a `TypeError` for nested sequences.
pub fn coerce_to_uint32_array(value: &SeedValue) -> Result<Vec<u32>> {
    match value {
        SeedValue::Int(v) => int_to_words(v),
        SeedValue::Str(s) => {
            let base = if s.starts_with("0x") {
                16
            } else if s.starts_with(|c: char| c.is_ascii_digit()) {
                10
            } else {
                bail!(Value, "unrecognized seed string");
            };
            int_to_words(&pytext::int_from_str(&code_points(s), base)?)
        }
        SeedValue::Seq(items) => coerce_items(items),
    }
}

pub(super) fn coerce_items(items: &[SeedValue]) -> Result<Vec<u32>> {
    let mut words = Vec::with_capacity(items.len());
    for item in items {
        match item {
            SeedValue::Seq(_) => bail!(Type, "SeedSequence does not accept nested sequences."),
            SeedValue::Int(v) => match u32::try_from(v) {
                Ok(word) => words.push(word),
                Err(_) => words.extend(int_to_words(v)?),
            },
            SeedValue::Str(_) => words.extend(coerce_to_uint32_array(item)?),
        }
    }
    Ok(words)
}

fn int_to_words(v: &BigInt) -> Result<Vec<u32>> {
    let (sign, words) = v.to_u32_digits();
    match sign {
        Sign::Minus => bail!(Value, "expected non-negative integer"),
        Sign::NoSign => Ok(vec![0]),
        Sign::Plus => Ok(words),
    }
}

/// How to seed a bit generator.
///
/// Converts from everything [`SeedValue`] converts from and from seed sequences, which are
/// shared, not copied: spawning from the generator also counts for the original.
/// `None` and `()` ask for fresh entropy from the operating system.
#[derive(Clone, Debug, Default)]
pub enum Seed {
    /// Fresh, unpredictable entropy.
    #[default]
    Os,
    /// Entropy for a new [`SeedSequence`].
    Entropy(SeedValue),
    /// Use this seed sequence.
    Sequence(Arc<dyn ISeedSequence>),
}

impl Seed {
    /// The seed sequence this argument stands for.
    pub fn into_sequence(self) -> Result<Arc<dyn ISeedSequence>> {
        Ok(match self {
            Seed::Os => Arc::new(SeedSequence::from_os()?),
            Seed::Entropy(value) => Arc::new(SeedSequence::new(value)?),
            Seed::Sequence(sequence) => sequence,
        })
    }
}

/// An unsigned integer of a fixed number of bits, given as one integer or as its 64-bit
/// words from the least significant one: the `key` and `counter` of
/// [`Philox`](super::Philox).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WideInt {
    Int(BigInt),
    Words(Vec<u64>),
}

impl WideInt {
    /// Convert to exactly `N` words. `name` is the argument named in error messages.
    pub(super) fn to_words<const N: usize>(&self, name: &str) -> Result<[u64; N]> {
        match self {
            WideInt::Int(v) => {
                let (sign, digits) = v.to_u64_digits();
                if sign == Sign::Minus || digits.len() > N {
                    bail!(Value, "{name} must be positive and less than 2**{}.", N * 64);
                }
                Ok(std::array::from_fn(|i| digits.get(i).copied().unwrap_or(0)))
            }
            WideInt::Words(words) => <[u64; N]>::try_from(&words[..]).map_err(|_| {
                rustynumpy_core::err!(Value, "{name} must have {N} elements when using array form")
            }),
        }
    }
}

/// `value` modulo `2**(64 * N)` in two's complement, least significant word first.
pub(super) fn wrap_int<const N: usize>(value: &BigInt) -> [u64; N] {
    let mut digits = value.iter_u64_digits();
    let mut words: [u64; N] = std::array::from_fn(|_| digits.next().unwrap_or(0));
    if value.sign() == Sign::Minus {
        let mut carry = true;
        for word in &mut words {
            (*word, carry) = (!*word).overflowing_add(carry as u64);
        }
    }
    words
}

macro_rules! from_integers {
    ($($t:ty),*) => {$(
        impl From<$t> for SeedValue {
            fn from(v: $t) -> SeedValue {
                SeedValue::Int(v.into())
            }
        }
        impl From<$t> for WideInt {
            fn from(v: $t) -> WideInt {
                WideInt::Int(v.into())
            }
        }
    )*};
}
from_integers!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, BigInt, BigUint);

impl From<&str> for SeedValue {
    fn from(s: &str) -> SeedValue {
        SeedValue::Str(s.to_owned())
    }
}
impl From<String> for SeedValue {
    fn from(s: String) -> SeedValue {
        SeedValue::Str(s)
    }
}
impl<T: Into<SeedValue>> FromIterator<T> for SeedValue {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> SeedValue {
        SeedValue::Seq(items.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<SeedValue>> From<Vec<T>> for SeedValue {
    fn from(items: Vec<T>) -> SeedValue {
        items.into_iter().collect()
    }
}
impl<T: Into<SeedValue>, const N: usize> From<[T; N]> for SeedValue {
    fn from(items: [T; N]) -> SeedValue {
        items.into_iter().collect()
    }
}
impl<T: Into<SeedValue> + Clone> From<&[T]> for SeedValue {
    fn from(items: &[T]) -> SeedValue {
        items.iter().cloned().collect()
    }
}

impl From<Vec<u64>> for WideInt {
    fn from(words: Vec<u64>) -> WideInt {
        WideInt::Words(words)
    }
}
impl From<&[u64]> for WideInt {
    fn from(words: &[u64]) -> WideInt {
        WideInt::Words(words.to_vec())
    }
}
impl<const N: usize> From<[u64; N]> for WideInt {
    fn from(words: [u64; N]) -> WideInt {
        WideInt::Words(words.to_vec())
    }
}

macro_rules! from_seed_values {
    ($([$($bound:tt)*] $t:ty),* $(,)?) => {$(
        impl<$($bound)*> From<$t> for Seed {
            fn from(v: $t) -> Seed {
                Seed::Entropy(v.into())
            }
        }
    )*};
}
from_seed_values!(
    [] u8, [] u16, [] u32, [] u64, [] u128, [] usize, [] i8, [] i16, [] i32, [] i64, [] i128,
    [] isize, [] BigInt, [] BigUint, [] SeedValue, [] &str, [] String,
    [T: Into<SeedValue>] Vec<T>,
    [T: Into<SeedValue>, const N: usize] [T; N],
    [T: Into<SeedValue> + Clone] &[T],
);

impl From<()> for Seed {
    fn from(_: ()) -> Seed {
        Seed::Os
    }
}
impl From<Option<SeedValue>> for Seed {
    fn from(v: Option<SeedValue>) -> Seed {
        v.map_or(Seed::Os, Seed::Entropy)
    }
}
impl From<SeedSequence> for Seed {
    fn from(s: SeedSequence) -> Seed {
        Seed::Sequence(Arc::new(s))
    }
}
impl<T: ISeedSequence> From<Arc<T>> for Seed {
    fn from(s: Arc<T>) -> Seed {
        Seed::Sequence(s)
    }
}
impl From<Arc<dyn ISeedSequence>> for Seed {
    fn from(s: Arc<dyn ISeedSequence>) -> Seed {
        Seed::Sequence(s)
    }
}
