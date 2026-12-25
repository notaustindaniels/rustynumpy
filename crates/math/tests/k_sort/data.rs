//! The recipe for test data in tools/golden/gen_k_sort.py.

const GOLDEN: u64 = 0x9E3779B97F4A7C15;

pub fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

pub fn noise(n: usize, seed: u64) -> Vec<u64> {
    (1..=n as u64).map(|i| mix(i.wrapping_mul(GOLDEN).wrapping_add(seed))).collect()
}

pub fn combine(h: u64, value: u64) -> u64 {
    h.wrapping_mul(0x100000001B3).wrapping_add(value).wrapping_add(1)
}

/// Order-dependent hash of memory.
pub fn digest(bytes: &[u8]) -> u64 {
    let mut sum = 0u64;
    for (i, chunk) in bytes.chunks(8).enumerate() {
        let mut word = [0; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let place = (i as u64 + 1).wrapping_mul(GOLDEN);
        sum = sum.wrapping_add(mix(u64::from_le_bytes(word).wrapping_add(place)));
    }
    sum
}

pub fn digest_of<T: Copy>(v: &[T]) -> u64 {
    digest(bytes_of(v))
}

pub fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only used for types without padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// Reinterpret bytes as numbers.
pub fn typed<T: Copy>(bytes: &[u8]) -> Vec<T> {
    assert_eq!(bytes.len() % size_of::<T>(), 0);
    bytes
        .chunks_exact(size_of::<T>())
        // SAFETY: only used for number types, which accept all bits.
        .map(|b| unsafe { b.as_ptr().cast::<T>().read_unaligned() })
        .collect()
}

pub const PATTERNS: [&str; 11] = [
    "random", "special", "sorted", "reversed", "constant", "few", "organ", "sawtooth", "roll",
    "nearly", "killer",
];

pub fn ranks(pattern: &str, n: usize, seed: u64) -> Vec<i64> {
    let r = noise(n, seed);
    let from = |f: &dyn Fn(usize) -> usize| (0..n).map(|i| f(i) as i64).collect();
    match pattern {
        "random" | "special" => r.iter().map(|&x| x as i64).collect(),
        "sorted" => from(&|i| i),
        "reversed" => from(&|i| n - i),
        "constant" => from(&|_| 7),
        "few" => from(&|i| (r[i] % 5) as usize),
        "organ" => from(&|i| i.min(n - i)),
        "sawtooth" => from(&|i| i % 17),
        "roll" => from(&|i| (i + n / 2) % n),
        "nearly" => from(&|i| if r[i].is_multiple_of(20) { (r[i] >> 8) as usize % n } else { i }),
        "killer" => {
            let mut d: Vec<i64> = from(&|i| i);
            let mut len = n;
            while len > 3 {
                d.swap(len / 2, len - 2);
                len -= 2;
            }
            d
        }
        _ => panic!("{pattern}"),
    }
}

const SPECIAL_16: [u16; 13] =
    [0, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7BFF, 0xFBFF, 1, 0x8001, 0x3C00, 0xBC00, 0x7E01];
const SPECIAL_32: [u32; 13] = [
    0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F7FFFFF, 0xFF7FFFFF, 1,
    0x80000001, 0x3F800000, 0xBF800000, 0x7FC00001,
];
const SPECIAL_64: [u64; 13] = [
    0,
    0x8000000000000000,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000000,
    0xFFF8000000000000,
    0x7FEFFFFFFFFFFFFF,
    0xFFEFFFFFFFFFFFFF,
    1,
    0x8000000000000001,
    0x3FF0000000000000,
    0xBFF0000000000000,
    0x7FF8000000000001,
];

fn float_bits(size: usize, pattern: &str, x: i64) -> u64 {
    let special = (x as u64 % 13) as usize;
    match (pattern, size) {
        ("random", _) => x as u64,
        ("special", 2) => SPECIAL_16[special] as u64,
        ("special", 4) => SPECIAL_32[special] as u64,
        ("special", _) => SPECIAL_64[special],
        (_, 2) => x as u16 as u64,
        (_, 4) => (x as f32).to_bits() as u64,
        _ => (x as f64).to_bits(),
    }
}

/// Item size of a dtype of the records.
pub fn item_size(dtype: &str) -> usize {
    let digits = dtype.trim_matches(|c: char| !c.is_ascii_digit());
    match dtype.as_bytes()[0] {
        b'?' => 1,
        b'U' => 4 * digits.parse::<usize>().unwrap(),
        _ => digits.parse().unwrap(),
    }
}

/// The memory of an array of `n` items.
pub fn build(dtype: &str, pattern: &str, n: usize, seed: u64) -> Vec<u8> {
    let x = ranks(pattern, n, seed);
    let size = item_size(dtype);
    let kind = dtype.as_bytes()[0];
    let noisy = matches!(pattern, "random" | "special");
    let mut out = Vec::with_capacity(n * size);
    match kind {
        b'f' => {
            for &x in &x {
                out.extend_from_slice(&float_bits(size, pattern, x).to_le_bytes()[..size]);
            }
        }
        b'c' => {
            let half = size / 2;
            let other = noise(n, seed + 1);
            for i in 0..n {
                let (re, im) = if noisy {
                    (x[if i % 4 == 1 { i - 1 } else { i }], other[i] as i64)
                } else {
                    (x[i] >> 2, x[i] & 3)
                };
                out.extend_from_slice(&float_bits(half, pattern, re).to_le_bytes()[..half]);
                out.extend_from_slice(&float_bits(half, pattern, im).to_le_bytes()[..half]);
            }
        }
        b'S' | b'U' => {
            let chars = if kind == b'U' { size / 4 } else { size };
            for &x in &x {
                for j in 0..chars {
                    let k = (chars - 1 - j) as u32;
                    let c = if noisy {
                        mix((x as u64).wrapping_add(j as u64)) % 7 * 40
                    } else if k < 8 {
                        x as u64 / 200u64.pow(k) % 200
                    } else {
                        0
                    };
                    if kind == b'U' {
                        out.extend_from_slice(&(c as u32 * 1000).to_le_bytes());
                    } else {
                        out.push(c as u8);
                    }
                }
            }
        }
        _ => {
            let bits = 8 * size as u32;
            let (low, high) = match kind {
                b'?' => (0, 1),
                b'u' => (0, u64::MAX >> (64 - bits)),
                _ => ((i64::MIN >> (64 - bits)) as u64, (i64::MAX >> (64 - bits)) as u64),
            };
            let table = [low, high, 0, 1, high.wrapping_sub(1), low.wrapping_add(1)];
            for &x in &x {
                let mut x = x as u64;
                if pattern == "special" {
                    x = if x % 8 < 6 { table[(x % 8) as usize] } else { x >> 8 };
                }
                if kind == b'?' {
                    x %= 2;
                }
                out.extend_from_slice(&x.to_le_bytes()[..size]);
            }
        }
    }
    out
}
