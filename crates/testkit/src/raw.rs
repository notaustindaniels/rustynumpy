//! Plain golden records: one JSON object per line, gzip-compressed, written by
//! `golden.write_records`.

use std::fmt::Display;
use std::io::Read;
use std::path::Path;

use rustynumpy_math::{c64, c128, f16};
pub use serde_json::{Value, json};

/// All records of `tests/golden/<topic>.jsonl.gz` of the calling crate:
/// `for case in golden_records!("quicksort") { .. }`.
#[macro_export]
macro_rules! golden_records {
    ($topic:expr) => {
        $crate::raw::records(env!("CARGO_MANIFEST_DIR"), $topic)
    };
}

/// See [`golden_records!`].
pub fn records(manifest_dir: &str, topic: &str) -> Vec<Value> {
    let path = Path::new(manifest_dir).join("tests/golden").join(format!("{topic}.jsonl.gz"));
    let file = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path:?}: {e}"));
    let mut text = String::new();
    flate2::read::GzDecoder::new(&file[..])
        .read_to_string(&mut text)
        .unwrap_or_else(|e| panic!("cannot unpack {path:?}: {e}"));
    let records: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{path:?}: {e}")))
        .collect();
    assert!(!records.is_empty(), "{path:?} has no records");
    records
}

/// Element types `golden.raw` can encode.
pub trait Raw: Copy {
    const CODE: &'static str;
    const SIZE: usize;
    fn from_le(bytes: &[u8]) -> Self;
}

macro_rules! raw_impl {
    ($($t:ty: $code:literal),* $(,)?) => {$(
        impl Raw for $t {
            const CODE: &'static str = $code;
            const SIZE: usize = size_of::<$t>();
            fn from_le(b: &[u8]) -> Self {
                <$t>::from_le_bytes(b.try_into().unwrap())
            }
        }
    )*};
}
raw_impl!(i8: "i1", u8: "u1", i16: "i2", u16: "u2", i32: "i4", u32: "u4", i64: "i8", u64: "u8",
          f16: "f2", f32: "f4", f64: "f8");

impl Raw for bool {
    const CODE: &'static str = "b1";
    const SIZE: usize = 1;
    fn from_le(b: &[u8]) -> Self {
        b[0] != 0
    }
}
impl Raw for c64 {
    const CODE: &'static str = "c8";
    const SIZE: usize = 8;
    fn from_le(b: &[u8]) -> Self {
        c64::new(f32::from_le(&b[..4]), f32::from_le(&b[4..]))
    }
}
impl Raw for c128 {
    const CODE: &'static str = "c16";
    const SIZE: usize = 16;
    fn from_le(b: &[u8]) -> Self {
        c128::new(f64::from_le(&b[..8]), f64::from_le(&b[8..]))
    }
}

/// Type code of a value written by `golden.raw`, for example `"f8"`.
pub fn code(v: &Value) -> &str {
    split(v).0
}

/// Decode a value written by `golden.raw`. Panics if it holds another type.
pub fn vec<T: Raw>(v: &Value) -> Vec<T> {
    let (code, data) = split(v);
    assert_eq!(code, T::CODE, "golden value has another type");
    base64(data).chunks_exact(T::SIZE).map(T::from_le).collect()
}

/// Decode a single number written by `golden.raw`.
pub fn one<T: Raw>(v: &Value) -> T {
    let all = vec::<T>(v);
    assert_eq!(all.len(), 1, "expected one number");
    all[0]
}

/// Decode a value written by `golden.raw_bytes`.
pub fn bytes(v: &Value) -> Vec<u8> {
    let (code, data) = split(v);
    assert_eq!(code, "b", "golden value is not a byte string");
    base64(data)
}

fn split(v: &Value) -> (&str, &str) {
    let text = v.as_str().unwrap_or_else(|| panic!("expected an encoded string, got {v}"));
    text.split_once(':').unwrap_or_else(|| panic!("not an encoded value: {text}"))
}

/// Standard base64 with padding.
pub fn base64(text: &str) -> Vec<u8> {
    let digit = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("invalid base64 character {:?}", c as char),
    };
    let text = text.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    for group in text.chunks(4) {
        let bits = group.iter().fold(0u32, |acc, &c| acc << 6 | digit(c) as u32);
        let bits = bits << (6 * (4 - group.len()));
        out.extend_from_slice(&bits.to_be_bytes()[1..group.len()]);
    }
    out
}

/// Floating point types that can be compared in units in the last place.
pub trait Ulp: Copy {
    /// Distance in representable numbers; 0 for equal bits, for two NaNs, and
    /// `u64::MAX` when only one is a NaN. `-0.0` and `0.0` are 1 apart.
    fn ulps(self, other: Self) -> u64;
}
macro_rules! ulp_impl {
    ($($t:ty, $bits:ty, $signed:ty);*) => {$(
        impl Ulp for $t {
            fn ulps(self, other: Self) -> u64 {
                match (self.is_nan(), other.is_nan()) {
                    (true, true) => return 0,
                    (false, false) => {}
                    _ => return u64::MAX,
                }
                // Map to integers that are ordered like the numbers.
                let key = |v: $t| {
                    let b = v.to_bits() as $signed;
                    (if b < 0 { <$signed>::MIN.wrapping_sub(b).wrapping_sub(1) } else { b }) as i128
                };
                (key(self) - key(other)).unsigned_abs() as u64
            }
        }
    )*};
}
ulp_impl!(f16, u16, i16; f32, u32, i32; f64, u64, i64);

/// Collects mismatches so that a test reports all of them, not only the first.
pub struct Checker {
    topic: String,
    checks: usize,
    failures: Vec<String>,
}

impl Checker {
    pub fn new(topic: impl Into<String>) -> Self {
        Checker { topic: topic.into(), checks: 0, failures: Vec::new() }
    }
    /// Record one comparison; `message` is only evaluated on failure.
    pub fn check<M: Display>(&mut self, ok: bool, message: impl FnOnce() -> M) {
        self.checks += 1;
        if !ok {
            self.failures.push(message().to_string());
        }
    }
    /// Panics if a check failed or if nothing was checked.
    pub fn finish(self) {
        let Checker { topic, checks, failures } = self;
        assert!(checks > 0, "{topic}: nothing was checked");
        if failures.is_empty() {
            println!("{topic}: {checks} checks passed");
            return;
        }
        let shown = failures.iter().take(20).cloned().collect::<Vec<_>>().join("\n  ");
        panic!("{topic}: {} of {checks} checks failed, the first ones:\n  {shown}", failures.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_base64_of_every_length() {
        assert_eq!(base64(""), b"");
        assert_eq!(base64("Zg=="), b"f");
        assert_eq!(base64("Zm8="), b"fo");
        assert_eq!(base64("Zm9v"), b"foo");
        assert_eq!(base64("Zm9vYg=="), b"foob");
        assert_eq!(base64("+/+/"), [0xfb, 0xff, 0xbf]);
    }

    #[test]
    fn ulp_distance() {
        assert_eq!(1.0f64.ulps(1.0), 0);
        assert_eq!(1.0f64.ulps(1.0 + f64::EPSILON), 1);
        assert_eq!(0.0f64.ulps(-0.0), 1);
        assert_eq!(f64::from_bits(1).ulps(-f64::from_bits(1)), 3);
        assert_eq!(f64::NAN.ulps(-f64::NAN), 0);
        assert_eq!(f64::NAN.ulps(1.0), u64::MAX);
        assert_eq!(f32::INFINITY.ulps(f32::MAX), 1);
        assert_eq!(f64::MIN.ulps(f64::MAX), 2 * f64::MAX.to_bits() + 1);
    }

    #[test]
    #[should_panic(expected = "1 of 2 checks failed")]
    fn checker_reports_failures() {
        let mut c = Checker::new("demo");
        c.check(true, || "fine");
        c.check(false, || "broken");
        c.finish();
    }
}
