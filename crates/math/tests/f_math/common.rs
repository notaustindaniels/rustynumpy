//! Input generators shared with `gen_math.py`, digests, and comparison of results.

use std::fmt::Debug;

use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::real::Real;
use rustynumpy_math::{c64, c128, f16};
use rustynumpy_testkit::raw::{self, Checker, Raw, Ulp, Value};

/// Results are stored as one CRC-32 per this many elements.
pub const BLOCK: usize = 256;

/// False if flags are emulated: then arithmetic does not set them, only `raise` does.
pub const HARDWARE_FLAGS: bool =
    cfg!(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)));

/// SplitMix64, `splitmix(seed, n)` in Python.
pub fn splitmix(seed: u64, n: usize) -> Vec<u64> {
    (1..=n as u64)
        .map(|i| {
            let mut z = seed.wrapping_add(i.wrapping_mul(0x9E3779B97F4A7C15));
            z = (z ^ z >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ z >> 27).wrapping_mul(0x94D049BB133111EB);
            z ^ z >> 31
        })
        .collect()
}

/// Numbers that can be rebuilt from bits and hashed.
pub trait Number: Copy + Debug + Raw {
    /// Little-endian bytes, with one bit pattern for all NaNs.
    fn canonical(self) -> Vec<u8>;
    /// Largest distance of the components in units in the last place.
    fn distance(self, other: Self) -> u64;
    /// True if the difference is up to 512 units in the last place of 1 or, if that is larger, of
    /// `other` as a whole.
    fn is_near(self, _other: Self) -> bool {
        false
    }
}

/// Functions whose formula subtracts results of the C library. If those are not the ones of
/// NumPy, the difference is limited (by about the logarithm of the
/// result for powers), but not in units of a result close to 0.
const CANCELLING: [&str; 6] = ["logaddexp", "logaddexp2", "expm1", "log1p", "tanh", "pow"];

pub trait Generated: Number + Real + Ulp {
    const BITS: u32;
    const MANT: u32;
    const BIAS: u64;
    const SPREAD: u64;
    fn from_low_bits(bits: u64) -> Self;
    fn from_eighths(n: i64) -> Self;
}

macro_rules! generated {
    ($($t:ident, $u:ident, $mant:literal, $bias:literal, $spread:literal;)*) => {$(
        impl Number for $t {
            fn canonical(self) -> Vec<u8> {
                let x = if self.is_nan() { <$t>::NAN } else { self };
                x.to_le_bytes().to_vec()
            }
            fn distance(self, other: $t) -> u64 {
                self.ulps(other)
            }
            fn is_near(self, other: $t) -> bool {
                let (x, y) = (f64::from(self), f64::from(other));
                (x - y).abs() <= 512.0 * f64::from(<$t>::EPSILON) * y.abs().max(1.0)
            }
        }
        impl Generated for $t {
            const BITS: u32 = $u::BITS;
            const MANT: u32 = $mant;
            const BIAS: u64 = $bias;
            const SPREAD: u64 = $spread;
            fn from_low_bits(bits: u64) -> $t {
                let x = <$t>::from_bits(bits as $u);
                if x.is_nan() { <$t>::NAN } else { x }
            }
            fn from_eighths(n: i64) -> $t {
                <$t>::narrow((n as f32 / 8.0).into())
            }
        }
    )*};
}
generated! {
    f16, u16, 10, 15, 6;
    f32, u32, 23, 127, 12;
    f64, u64, 52, 1023, 20;
}

macro_rules! complex {
    ($($t:ident)*) => {$(
        impl Number for $t {
            fn canonical(self) -> Vec<u8> {
                [self.re.canonical(), self.im.canonical()].concat()
            }
            fn distance(self, other: $t) -> u64 {
                self.re.ulps(other.re).max(self.im.ulps(other.im))
            }
            fn is_near(self, other: $t) -> bool {
                let eps = if size_of::<$t>() == 8 { f32::EPSILON as f64 } else { f64::EPSILON };
                let d = f64::from((self - other).norm());
                d <= 512.0 * eps * f64::from(other.norm()).max(1.0)
            }
        }
    )*};
}
complex!(c64 c128);

impl Number for bool {
    fn canonical(self) -> Vec<u8> {
        vec![self as u8]
    }
    fn distance(self, other: bool) -> u64 {
        if self == other { 0 } else { u64::MAX }
    }
}

/// The function of the same name in Python.
pub fn bulk<T: Generated>(kind: &str, seed: u64, n: usize) -> Vec<T> {
    let mask = |bits: u32| (1u64 << bits) - 1;
    splitmix(seed, n)
        .into_iter()
        .map(|z| match kind {
            "coarse" => T::from_eighths(((z >> 20) % 2049) as i64 - 1024),
            "bits" => T::from_low_bits(z >> (64 - T::BITS)),
            "near" => {
                let exp = (z & 0xFFFF) % (2 * T::SPREAD + 1) + T::BIAS - T::SPREAD;
                let b = z >> (64 - T::BITS);
                T::from_low_bits(b & (1 << (T::BITS - 1) | mask(T::MANT)) | exp << T::MANT)
            }
            _ => panic!("unknown kind {kind}"),
        })
        .collect()
}

/// CRC-32 of zlib.
fn crc32(bytes: impl IntoIterator<Item = u8>) -> u32 {
    let mut crc = !0u32;
    for byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = crc >> 1 ^ 0xEDB8_8320 & (crc & 1).wrapping_neg();
        }
    }
    !crc
}

/// Compares flags with the digest in `record["flags"]`.
pub fn check_flags(c: &mut Checker, record: &Value, flags: &[FpFlags]) {
    if HARDWARE_FLAGS {
        check_digest(c, record, "flags", flags.iter().map(|f| vec![f.bits()]));
    }
}

/// Compares results with the digests stored in `record[key]`.
pub fn check_digest(
    c: &mut Checker,
    record: &Value,
    key: &str,
    data: impl Iterator<Item = Vec<u8>>,
) {
    let what = format!("{} {} {}", record["op"], record["kind"], record["t"]);
    for (i, same) in blocks_equal(record, key, data).into_iter().enumerate() {
        c.check(same, || format!("{what}: {key} differs in elements {}..", i * BLOCK));
    }
}

/// For every block of results whether it has the digest stored in `record[key]`.
pub fn blocks_equal(record: &Value, key: &str, data: impl Iterator<Item = Vec<u8>>) -> Vec<bool> {
    let expected = raw::vec::<u32>(&record[key]);
    let data: Vec<Vec<u8>> = data.collect();
    assert_eq!(expected.len(), data.len().div_ceil(BLOCK), "{}: wrong length", record["op"]);
    let blocks = data.chunks(BLOCK).zip(expected);
    blocks.map(|(block, e)| crc32(block.iter().flatten().copied()) == e).collect()
}

/// Calls `f` for every element and records the errors each call raises.
pub fn run<A, R>(args: impl IntoIterator<Item = A>, f: impl Fn(A) -> R) -> (Vec<R>, Vec<FpFlags>) {
    args.into_iter()
        .map(|a| {
            let a = std::hint::black_box(a);
            fpe::with(|| f(a))
        })
        .unzip()
}

/// Operations whose loops clear the flags in NumPy, because comparing NaN by order is an
/// invalid operation for some CPU instructions. Which ones the compiler chooses differs.
fn clears_flags(op: &str) -> bool {
    matches!(op, "maximum" | "minimum" | "fmax" | "fmin" | "absolute")
}

/// Checks a function of exact arithmetic against its digests.
pub fn check_exact<A, R: Number>(
    c: &mut Checker,
    record: &Value,
    args: impl IntoIterator<Item = A>,
    f: impl Fn(A) -> R,
) {
    let (results, flags) = run(args, f);
    check_digest(c, record, "crc", results.iter().map(|r| r.canonical()));
    let cleared = clears_flags(record["op"].as_str().unwrap());
    let flags: Vec<_> = flags.iter().map(|&f| if cleared { FpFlags::EMPTY } else { f }).collect();
    check_flags(c, record, &flags);
}

/// Checks a function with two results against its digests.
pub fn check_exact2<A, R: Number>(
    c: &mut Checker,
    record: &Value,
    args: impl IntoIterator<Item = A>,
    f: impl Fn(A) -> (R, R),
) {
    let (results, flags) = run(args, f);
    check_digest(c, record, "crc", results.iter().map(|r| r.0.canonical()));
    check_digest(c, record, "crc2", results.iter().map(|r| r.1.canonical()));
    check_flags(c, record, &flags);
}

/// Error of the C library we have to expect: none if it is the one NumPy used.
///
/// glibc has several versions of its functions and picks one by the CPU; those with FMA
/// differ in the last bit from those without. Other libraries differ by a few ULPs.
pub fn libm_ulps() -> u64 {
    #[cfg(all(target_arch = "x86_64", target_env = "gnu", not(miri)))]
    {
        unsafe extern "C" {
            safe fn gnu_get_libc_version() -> *const std::ffi::c_char;
        }
        let recorded = rustynumpy_testkit::golden_records!("math_limits").remove(0);
        // SAFETY: the function returns a static string.
        let version = unsafe { std::ffi::CStr::from_ptr(gnu_get_libc_version()) };
        if recorded["version"].as_str() == version.to_str().ok() && is_x86_feature_detected!("fma")
        {
            return 0;
        }
    }
    4
}

/// Compares results within `ulps`, and the flags in `mask`.
pub fn check_close<T: Number, A: Copy + Debug>(
    c: &mut Checker,
    record: &Value,
    key: &str,
    args: &[A],
    (results, flags): &(Vec<T>, Vec<FpFlags>),
    ulps: u64,
    mask: FpFlags,
) {
    let expected = raw::vec::<T>(&record[key]);
    let op = record["op"].as_str().unwrap();
    c.check(expected.len() == args.len(), || format!("{op}: wrong length"));
    for ((a, r), e) in args.iter().zip(results).zip(expected) {
        let d = r.distance(e);
        let near = || CANCELLING.contains(&op) && libm_ulps() > 0 && r.is_near(e);
        c.check(d <= ulps || near(), || format!("{op}({a:?}) = {r:?}, NumPy {e:?} ({d} ULP)"));
    }
    if record["flags"].is_null() || !HARDWARE_FLAGS {
        return;
    }
    for ((a, f), e) in args.iter().zip(flags).zip(raw::vec::<u8>(&record["flags"])) {
        let (f, e) = (f.bits() & mask.bits(), e & mask.bits());
        c.check(f == e, || {
            let name = FpFlags::from_bits_truncate;
            format!("{op}({a:?}) raised {:?}, NumPy {:?}", name(f), name(e))
        });
    }
}
