//! `SeedSequence`: turns arbitrary entropy into well mixed initial states.
//!
//! Ported from `numpy/random/bit_generator.pyx`, which derives from Melissa
//! O'Neill's `randutils::seed_seq_fe` (MIT licence, Copyright (c) 2015 Melissa
//! E. O'Neill, Copyright (c) 2019 NumPy Developers).

use crate::error::{RandomError, Result};

/// Default number of 32-bit words in the entropy pool.
pub const DEFAULT_POOL_SIZE: usize = 4;

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;

#[inline]
fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    // The multiplier is modified as we go along, so it is input and output.
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

/// Mixes assembled entropy into a zeroed `pool`
/// (`SeedSequence.mix_entropy`).
pub fn mix_entropy(pool: &mut [u32], entropy: &[u32]) {
    let mut hash_const = INIT_A;

    // Add in the entropy up to the pool size. If the pool is bigger than the
    // entropy, keep running the hash out.
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hash_const);
    }

    // Mix all bits together so late bits can affect earlier bits.
    for i_src in 0..pool.len() {
        for i_dst in 0..pool.len() {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hash_const));
            }
        }
    }

    // Add any remaining entropy, mixing each new word with each pool word.
    for &word in entropy.iter().skip(pool.len()) {
        for slot in pool.iter_mut() {
            *slot = mix(*slot, hashmix(word, &mut hash_const));
        }
    }
}

/// Joins the run entropy and the spawn key into the words that
/// [`mix_entropy`] consumes (`SeedSequence.get_assembled_entropy`).
pub fn assemble_entropy(entropy: &[u32], spawn_key: &[u32], pool_size: usize) -> Vec<u32> {
    let mut words = entropy.to_vec();
    if !spawn_key.is_empty() && words.len() < pool_size {
        // Fill the entropy out to the pool size to avoid a conflict with spawn
        // keys (gh-16539). Unspawned sequences with little entropy keep their
        // original streams, so this only happens with a spawn key.
        words.resize(pool_size, 0);
    }
    words.extend_from_slice(spawn_key);
    words
}

/// The endless stream of words that `generate_state` hashes out of a pool.
struct StateWords<'a> {
    pool: std::iter::Cycle<std::slice::Iter<'a, u32>>,
    hash_const: u32,
}

impl StateWords<'_> {
    fn new(pool: &[u32]) -> StateWords<'_> {
        StateWords {
            pool: pool.iter().cycle(),
            hash_const: INIT_B,
        }
    }

    #[inline]
    fn next(&mut self) -> u32 {
        // An empty pool cannot be built through `SeedSequence`.
        let mut value = self.pool.next().copied().unwrap_or(0) ^ self.hash_const;
        self.hash_const = self.hash_const.wrapping_mul(MULT_B);
        value = value.wrapping_mul(self.hash_const);
        value ^ (value >> XSHIFT)
    }
}

/// Fills `out` with seed words derived from an entropy pool
/// (`SeedSequence.generate_state(n, np.uint32)`).
pub fn generate_state_u32(pool: &[u32], out: &mut [u32]) {
    let mut words = StateWords::new(pool);
    for slot in out {
        *slot = words.next();
    }
}

/// Fills `out` with seed words derived from an entropy pool
/// (`SeedSequence.generate_state(n, np.uint64)`). Every value combines two
/// 32-bit words, the low one first, whatever the machine's byte order.
pub fn generate_state_u64(pool: &[u32], out: &mut [u64]) {
    let mut words = StateWords::new(pool);
    for slot in out {
        let low = words.next() as u64;
        let high = words.next() as u64;
        *slot = high << 32 | low;
    }
}

/// Splits an integer given as little-endian bytes into 32-bit words, lowest
/// first and without leading zero words; zero is one zero word.
///
/// This is how NumPy interprets a Python integer of any size.
pub fn words_from_le_bytes(bytes: &[u8]) -> Vec<u32> {
    let mut words: Vec<u32> = bytes
        .chunks(4)
        .map(|chunk| {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(word)
        })
        .collect();
    let used = words.iter().rposition(|&w| w != 0).map_or(1, |i| i + 1);
    words.resize(used, 0);
    words
}

/// Interprets a seed given as text, as `SeedSequence` does with strings inside
/// a sequence: hexadecimal after `"0x"`, decimal otherwise.
///
/// Accepts the ASCII subset of what Python's `int` does, including single
/// underscores between digits and trailing white space. Python's own limit on
/// the number of decimal digits (`sys.set_int_max_str_digits`) does not apply.
pub fn entropy_from_str(text: &str) -> Result<Vec<u32>> {
    let (base, digits) = match text.strip_prefix("0x") {
        // A separator is allowed right after the prefix.
        Some(rest) => (16, rest.strip_prefix('_').unwrap_or(rest)),
        None if text.starts_with(|c: char| c.is_ascii_digit()) => (10, text),
        None => return Err(RandomError::value("unrecognized seed string")),
    };
    let invalid = || {
        let quoted: String = python_repr(text).chars().take(200).collect();
        RandomError::value(format!(
            "invalid literal for int() with base {base}: {quoted}"
        ))
    };
    // White space as in C, which includes the vertical tab.
    let digits = digits.trim_end_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let mut words = vec![0u32];
    for group in digits.split('_') {
        if group.is_empty() {
            return Err(invalid());
        }
        for c in group.chars() {
            let mut carry = c.to_digit(base).ok_or_else(invalid)?;
            for word in &mut words {
                let t = *word as u64 * base as u64 + carry as u64;
                *word = t as u32;
                carry = (t >> 32) as u32;
            }
            if carry != 0 {
                words.push(carry);
            }
        }
    }
    Ok(words)
}

/// Quotes text like Python's `repr`, except that characters outside ASCII are
/// always kept.
fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\\' => out.push_str("\\\\"),
            _ if c == quote => out.extend(['\\', c]),
            _ if c.is_ascii_control() => out.push_str(&format!("\\x{:02x}", c as u32)),
            _ => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `n_words` words of fresh, unpredictable entropy from the operating system.
pub fn os_entropy(n_words: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; n_words * 4];
    if !fill_from_os(&mut bytes) {
        // The standard library seeds this hasher from the operating system and
        // never hands out the same key twice in a thread.
        use std::hash::{BuildHasher, RandomState};
        for (i, chunk) in bytes.chunks_mut(8).enumerate() {
            let word = RandomState::new().hash_one(i).to_ne_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }
    let (words, _) = bytes.as_chunks();
    words.iter().map(|&word| u32::from_ne_bytes(word)).collect()
}

#[cfg(unix)]
fn fill_from_os(buf: &mut [u8]) -> bool {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .is_ok()
}

#[cfg(not(unix))]
fn fill_from_os(_buf: &mut [u8]) -> bool {
    false
}

/// Seed material: non-negative integers and sequences of them.
///
/// An integer contributes its 32-bit words, lowest first and without leading
/// zeros, so `5u32` and `5u64` are the same seed. A sequence contributes the
/// words of its elements one after the other. NumPy treats Python integers and
/// lists the same way. For integers wider than 128 bits, pass their words, see
/// [`words_from_le_bytes`].
///
/// # Panics
/// Signed integers are accepted so that plain literals work; a negative value
/// panics.
pub trait Entropy {
    /// Appends the 32-bit words of `self` to `words`.
    fn append_words(&self, words: &mut Vec<u32>);

    /// The 32-bit words of `self`.
    fn to_words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        self.append_words(&mut words);
        words
    }
}

macro_rules! unsigned_entropy {
    ($($t:ty)*) => {$(
        impl Entropy for $t {
            fn append_words(&self, words: &mut Vec<u32>) {
                let mut rest = *self as u128;
                words.push(rest as u32);
                rest >>= 32;
                while rest != 0 {
                    words.push(rest as u32);
                    rest >>= 32;
                }
            }
        }
    )*};
}

macro_rules! signed_entropy {
    ($($t:ty)*) => {$(
        impl Entropy for $t {
            fn append_words(&self, words: &mut Vec<u32>) {
                assert!(*self >= 0, "expected non-negative integer");
                self.unsigned_abs().append_words(words);
            }
        }
    )*};
}

unsigned_entropy!(u8 u16 u32 u64 u128 usize);
signed_entropy!(i8 i16 i32 i64 i128 isize);

impl<T: Entropy> Entropy for [T] {
    fn append_words(&self, words: &mut Vec<u32>) {
        for item in self {
            item.append_words(words);
        }
    }
}

impl<T: Entropy, const N: usize> Entropy for [T; N] {
    fn append_words(&self, words: &mut Vec<u32>) {
        self.as_slice().append_words(words);
    }
}

impl<T: Entropy> Entropy for Vec<T> {
    fn append_words(&self, words: &mut Vec<u32>) {
        self.as_slice().append_words(words);
    }
}

impl<T: Entropy + ?Sized> Entropy for &T {
    fn append_words(&self, words: &mut Vec<u32>) {
        (**self).append_words(words);
    }
}

/// Everything that can seed a bit generator: [`Entropy`], a [`SeedSequence`],
/// or `()` for fresh entropy from the operating system.
pub trait IntoSeedSequence {
    /// Converts the seed.
    fn into_seed_sequence(self) -> SeedSequence;
}

impl<T: Entropy> IntoSeedSequence for T {
    fn into_seed_sequence(self) -> SeedSequence {
        SeedSequence::build(self.to_words(), Vec::new(), DEFAULT_POOL_SIZE, 0)
    }
}

impl IntoSeedSequence for () {
    fn into_seed_sequence(self) -> SeedSequence {
        SeedSequence::from_os_entropy()
    }
}

impl IntoSeedSequence for SeedSequence {
    fn into_seed_sequence(self) -> SeedSequence {
        self
    }
}

impl IntoSeedSequence for &SeedSequence {
    fn into_seed_sequence(self) -> SeedSequence {
        self.clone()
    }
}

/// Mixes sources of entropy in a reproducible way to set the initial state of
/// independent and very probably non-overlapping bit generators.
///
/// Equivalent to `numpy.random.SeedSequence`:
///
/// ```
/// use rnp_random::SeedSequence;
///
/// let mut seq = SeedSequence::new(42);
/// assert_eq!(seq.generate_state_u32(2), [3444837047, 2669555309]);
/// let children = seq.spawn(2).unwrap();
/// assert_eq!(children[1].spawn_key(), [1]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence {
    entropy: Vec<u32>,
    spawn_key: Vec<u32>,
    pool_size: usize,
    pool: Vec<u32>,
    n_children_spawned: u32,
}

impl SeedSequence {
    /// A sequence with the default pool size and no spawn key.
    pub fn new(seed: impl IntoSeedSequence) -> SeedSequence {
        seed.into_seed_sequence()
    }

    /// A sequence with every parameter of the Python constructor.
    ///
    /// Fails if `pool_size` is less than [`DEFAULT_POOL_SIZE`].
    pub fn with_options(
        entropy: impl Entropy,
        spawn_key: impl Entropy,
        pool_size: usize,
        n_children_spawned: u32,
    ) -> Result<SeedSequence> {
        if pool_size < DEFAULT_POOL_SIZE {
            return Err(RandomError::value(format!(
                "The size of the entropy pool should be at least {DEFAULT_POOL_SIZE}"
            )));
        }
        Ok(SeedSequence::build(
            entropy.to_words(),
            spawn_key.to_words(),
            pool_size,
            n_children_spawned,
        ))
    }

    /// A sequence seeded with fresh entropy from the operating system.
    pub fn from_os_entropy() -> SeedSequence {
        let mut words = os_entropy(DEFAULT_POOL_SIZE);
        // Same words as if the entropy were passed around as one integer.
        while words.len() > 1 && words.last() == Some(&0) {
            words.pop();
        }
        words.into_seed_sequence()
    }

    fn build(
        entropy: Vec<u32>,
        spawn_key: Vec<u32>,
        pool_size: usize,
        n_children_spawned: u32,
    ) -> SeedSequence {
        let mut pool = vec![0; pool_size];
        mix_entropy(
            &mut pool,
            &assemble_entropy(&entropy, &spawn_key, pool_size),
        );
        SeedSequence {
            entropy,
            spawn_key,
            pool_size,
            pool,
            n_children_spawned,
        }
    }

    /// The words of the entropy this sequence was created with.
    pub fn entropy(&self) -> &[u32] {
        &self.entropy
    }

    /// The words of the spawn key: the position of this sequence in the tree
    /// made by [`spawn`](SeedSequence::spawn).
    pub fn spawn_key(&self) -> &[u32] {
        &self.spawn_key
    }

    /// Number of words in the entropy pool.
    pub fn pool_size(&self) -> usize {
        self.pool_size
    }

    /// The mixed entropy pool.
    pub fn pool(&self) -> &[u32] {
        &self.pool
    }

    /// Number of children spawned so far.
    pub fn n_children_spawned(&self) -> u32 {
        self.n_children_spawned
    }

    /// `n_words` 32-bit words for seeding a bit generator.
    pub fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        let mut state = vec![0; n_words];
        generate_state_u32(&self.pool, &mut state);
        state
    }

    /// `n_words` 64-bit words for seeding a bit generator.
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let mut state = vec![0; n_words];
        generate_state_u64(&self.pool, &mut state);
        state
    }

    /// Creates `n_children` independent sequences by extending the spawn key.
    ///
    /// Later calls continue counting, so children never repeat. Fails when the
    /// total number of children no longer fits 32 bits. (NumPy counts with a
    /// 32-bit variable, which wraps around then, so its loop never ends.)
    pub fn spawn(&mut self, n_children: usize) -> Result<Vec<SeedSequence>> {
        let first = self.n_children_spawned;
        let end = u32::try_from(n_children)
            .ok()
            .and_then(|n| first.checked_add(n))
            .ok_or_else(|| RandomError::overflow("value too large to convert to uint32_t"))?;
        self.n_children_spawned = end;
        Ok((first..end)
            .map(|i| {
                let mut key = self.spawn_key.clone();
                key.push(i);
                SeedSequence::build(self.entropy.clone(), key, self.pool_size, 0)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From `test_seed_sequence.py`; the values come from the C++ reference
    /// implementation.
    #[test]
    fn reference_data() {
        let cases: [([u32; 4], [u32; 4], [u64; 2]); 10] = [
            (
                [3735928559, 195939070, 229505742, 305419896],
                [3914649087, 576849849, 3593928901, 2229911004],
                [2477551240072187391, 9577394838764454085],
            ),
            (
                [3668361503, 4165561550, 1661411377, 3634257570],
                [2240804226, 3691353228, 1365957195, 2654016646],
                [15854241394484835714, 11398914698975566411],
            ),
            (
                [164546577, 4166754639, 1765190214, 1303880213],
                [3562296087, 3191708229, 1147942216, 3726991905],
                [13708282465491374871, 16007308345579681096],
            ),
            (
                [446610472, 3941463886, 522937693, 1882353782],
                [1403443605, 3591372999, 1291086759, 441919183],
                [15424829579845884309, 1898028439751125927],
            ),
            (
                [1864922766, 1719732118, 3882010307, 1776744564],
                [1086200464, 2191331643, 560336446, 3658716651],
                [9411697742461147792, 15714068361935982142],
            ),
            (
                [4141682960, 3310988675, 553637289, 902896340],
                [3249937430, 2346751812, 847844327, 2996632307],
                [10079222287618677782, 12870437757549876199],
            ),
            (
                [1134851934, 2352871630, 3699409824, 2648159817],
                [2584285912, 4034195531, 3523502488, 169742686],
                [17326737873898640088, 729039288628699544],
            ),
            (
                [1240956131, 3107113773, 1283198141, 1924506131],
                [959045797, 3875435559, 1886309314, 359682705],
                [16644868984619524261, 1544825456798124994],
            ),
            (
                [2669565031, 579818610, 3042504477, 2774880435],
                [3978441347, 432478529, 3223635119, 138903045],
                [1857481142255628931, 596584038813451439],
            ),
            (
                [2766103236, 2883057919, 4029656435, 862374500],
                [296367413, 4262059219, 13109864, 3283683422],
                [18305404959516669237, 14103312907920476776],
            ),
        ];
        for (seed, expected, expected64) in cases {
            let seq = SeedSequence::new(seed);
            assert_eq!(seq.generate_state_u32(4), expected);
            assert_eq!(seq.generate_state_u64(2), expected64);
        }
    }

    #[test]
    fn zero_padding() {
        let expected = [3444837047, 2669555309, 2046530742, 3581440988];
        assert_eq!(SeedSequence::new(42).generate_state_u32(4), expected);
        assert_ne!(
            SeedSequence::new(42u64 << 32).generate_state_u32(4),
            expected
        );
        // gh-16539: implicit zeros must not collide with a spawn key.
        let child = SeedSequence::with_options(42, [0], DEFAULT_POOL_SIZE, 0).unwrap();
        assert_ne!(child.generate_state_u32(4), expected);
    }

    #[test]
    fn entropy_words() {
        assert_eq!(0u64.to_words(), [0]);
        assert_eq!(5i32.to_words(), 5u128.to_words());
        assert_eq!((1u64 << 32).to_words(), [0, 1]);
        assert_eq!(
            [12345u64, 0x10deadbeef, 67890, 0xdeadbeef].to_words(),
            [12345, 3735928559, 16, 67890, 3735928559]
        );
        assert_eq!(words_from_le_bytes(&[]), [0]);
        assert_eq!(words_from_le_bytes(&[0, 0, 0, 0, 0]), [0]);
        assert_eq!(words_from_le_bytes(&[1, 0, 0, 0, 2]), [1, 2]);
        assert_eq!(
            entropy_from_str("1234567890123456789012345678901234567890").unwrap(),
            [3460238034, 2898026390, 3235640248, 2697535605, 3]
        );
        assert_eq!(entropy_from_str("0x12345").unwrap(), [74565]);
        assert_eq!(entropy_from_str("0x_1_2345 ").unwrap(), [74565]);
        assert_eq!(entropy_from_str("0012\t\x0b\n").unwrap(), [12]);
        for (text, message) in [
            ("", "unrecognized seed string"),
            ("-1", "unrecognized seed string"),
            ("0x", "invalid literal for int() with base 16: '0x'"),
            ("12a", "invalid literal for int() with base 10: '12a'"),
            ("1__2", "invalid literal for int() with base 10: '1__2'"),
            // Quoted like Python's repr.
            ("1'2", "invalid literal for int() with base 10: \"1'2\""),
            ("1'\"2", "invalid literal for int() with base 10: '1\\'\"2'"),
            (
                "4\t\\\x01",
                "invalid literal for int() with base 10: '4\\t\\\\\\x01'",
            ),
        ] {
            assert_eq!(entropy_from_str(text).unwrap_err().message(), message);
        }
    }

    #[test]
    #[should_panic(expected = "expected non-negative integer")]
    fn negative_seed() {
        SeedSequence::new(-1);
    }

    #[test]
    fn spawning_counts_children() {
        let mut seq = SeedSequence::with_options([1, 2, 3], [7], 8, 0).unwrap();
        let first = seq.spawn(2).unwrap();
        let second = seq.spawn(1).unwrap();
        assert_eq!(seq.n_children_spawned(), 3);
        assert_eq!(first[0].spawn_key(), [7, 0]);
        assert_eq!(second[0].spawn_key(), [7, 2]);
        assert_eq!(second[0].pool_size(), 8);
        assert_eq!(second[0].n_children_spawned(), 0);

        let mut full = SeedSequence::with_options(1, [0u32; 0], 4, u32::MAX).unwrap();
        assert!(full.spawn(0).unwrap().is_empty());
        let err = full.spawn(1).unwrap_err();
        assert_eq!(err.message(), "value too large to convert to uint32_t");
        assert_eq!(full.n_children_spawned(), u32::MAX);
    }

    #[test]
    fn pool_size_is_checked() {
        let err = SeedSequence::with_options(1, [0u32; 0], 3, 0).unwrap_err();
        assert_eq!(
            err.message(),
            "The size of the entropy pool should be at least 4"
        );
    }

    #[test]
    fn os_entropy_differs() {
        assert_eq!(os_entropy(5).len(), 5);
        assert_ne!(SeedSequence::new(()).pool(), SeedSequence::new(()).pool());
    }
}
