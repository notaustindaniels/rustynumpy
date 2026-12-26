//! Digests of the results for many reproducible arguments, and the errors raised.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::element::{c64, c128, f16};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::{Operand, Order};
use rustynumpy_math::fpe::FpFlags;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use super::layouts::one;
use super::{same_libc, ufunc, uses_libc};

/// Results are stored as one CRC-32 per this many elements.
const BLOCK: usize = 256;

/// SplitMix64, `splitmix(seed, n)` in Python.
fn splitmix(seed: u64, n: usize) -> Vec<u64> {
    (1..=n as u64)
        .map(|i| {
            let mut z = seed.wrapping_add(i.wrapping_mul(0x9E3779B97F4A7C15));
            z = (z ^ z >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ z >> 27).wrapping_mul(0x94D049BB133111EB);
            z ^ z >> 31
        })
        .collect()
}

/// `inputs` in Python.
pub fn inputs(dtype: char, kind: &str, seed: u64, n: usize) -> NdArray {
    macro_rules! floats {
        ($t:ident, $u:ident, $mant:literal, $bias:literal, $spread:literal) => {{
            let make = |seed| -> Vec<$t> {
                let z = splitmix(seed, n).into_iter().enumerate();
                z.map(|(i, z)| {
                    let eighths = ((z >> 20) % 2049) as i64 - 1024;
                    let b = z >> (64 - $u::BITS);
                    match kind {
                        "every" => $t::from_bits(i as $u),
                        "bits" => $t::from_bits(b as $u),
                        "coarse" => <$t as From64>::from64(eighths as f64 / 8.0),
                        "wide" => <$t as From64>::from64(eighths as f64),
                        "near" => {
                            let exp = (z & 0xFFFF) % (2 * $spread + 1) + $bias - $spread;
                            let keep = 1u64 << ($u::BITS - 1) | ((1 << $mant) - 1);
                            $t::from_bits((b & keep | exp << $mant) as $u)
                        }
                        _ => panic!("unknown kind {kind}"),
                    }
                })
                .collect()
            };
            make
        }};
    }
    macro_rules! integers {
        ($t:ident) => {{
            let small = |z: u64| if kind == "bits" { z } else { z >> 58 << (64 - $t::BITS) };
            let top = |z: u64| (small(z) >> (64 - $t::BITS)) as $t;
            NdArray::from_vec(splitmix(seed, n).into_iter().map(top).collect())
        }};
    }
    match dtype {
        '?' => {
            let bit = |z: u64| (if kind == "bits" { z >> 56 } else { z >> 58 }) & 1 == 1;
            NdArray::from_vec(splitmix(seed, n).into_iter().map(bit).collect())
        }
        'b' => integers!(i8),
        'B' => integers!(u8),
        'h' => integers!(i16),
        'H' => integers!(u16),
        'i' => integers!(i32),
        'I' => integers!(u32),
        'l' | 'q' => integers!(i64),
        'L' | 'Q' => integers!(u64),
        'e' => NdArray::from_vec(floats!(f16, u16, 10, 15, 6)(seed)),
        'f' => NdArray::from_vec(floats!(f32, u32, 23, 127, 12)(seed)),
        'd' => NdArray::from_vec(floats!(f64, u64, 52, 1023, 20)(seed)),
        'F' => {
            let make = floats!(f32, u32, 23, 127, 12);
            let parts = make(seed).into_iter().zip(make(seed + 100));
            NdArray::from_vec(parts.map(|(re, im)| c64::new(re, im)).collect())
        }
        'D' => {
            let make = floats!(f64, u64, 52, 1023, 20);
            let parts = make(seed).into_iter().zip(make(seed + 100));
            NdArray::from_vec(parts.map(|(re, im)| c128::new(re, im)).collect())
        }
        _ => panic!("unknown type {dtype}"),
    }
}

trait From64 {
    fn from64(x: f64) -> Self;
}
impl From64 for f16 {
    fn from64(x: f64) -> f16 {
        f16::from_f64(x)
    }
}
impl From64 for f32 {
    fn from64(x: f64) -> f32 {
        x as f32
    }
}
impl From64 for f64 {
    fn from64(x: f64) -> f64 {
        x
    }
}

/// CRC-32 of zlib.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = crc >> 1 ^ 0xEDB8_8320 & (crc & 1).wrapping_neg();
        }
    }
    !crc
}

/// The elements as bytes, with one bit pattern for all NaNs.
pub fn canonical(a: &NdArray) -> Vec<u8> {
    let mut bytes = a.tobytes(Order::C).unwrap();
    let nans = |bytes: &mut [u8], exponent: u64, nan: u64, size: usize| {
        for x in bytes.chunks_exact_mut(size) {
            let mut wide = [0; 8];
            wide[..size].copy_from_slice(x);
            if u64::from_le_bytes(wide) & (u64::MAX >> (65 - 8 * size)) > exponent {
                x.copy_from_slice(&nan.to_le_bytes()[..size]);
            }
        }
    };
    match a.dtype().char() {
        'e' => nans(&mut bytes, 0x7C00, 0x7E00, 2),
        'f' | 'F' => nans(&mut bytes, 0x7F80_0000, 0x7FC0_0000, 4),
        'd' | 'D' | 'g' | 'G' => nans(&mut bytes, 0x7FF0 << 48, 0x7FF8 << 48, 8),
        _ => {}
    }
    bytes
}

fn check(c: &mut Checker, record: &Value, args: &[NdArray]) {
    let name = record["op"].as_str().unwrap();
    let f = ufunc(name);
    let what = format!("{name} {} {}", record["types"], record["kind"]);
    let mut crc = raw::vec::<u32>(&record["crc"]).into_iter();
    let flags = raw::vec::<u8>(&record["flags"]);
    let opts = UFuncOpts {
        signature: f.signature_from_str(record["types"].as_str().unwrap()).unwrap(),
        ..Default::default()
    };
    let bytes_of = match record["nans"].as_str().unwrap() {
        "kept" => |a: &NdArray| a.tobytes(Order::C).unwrap(),
        _ => canonical,
    };
    let n = record["n"].as_u64().unwrap() as usize;
    for (i, expected) in (0..n).step_by(BLOCK).zip(flags) {
        let slice = |a: &NdArray| {
            let (length, size) = (BLOCK.min(n - i), a.itemsize());
            let start = (i * size) as isize;
            Operand::from(a.view_layout(start, one(length), one(size as isize)).unwrap())
        };
        let inputs: Vec<_> = args.iter().map(slice).collect();
        let (outputs, raised) = f.call_status(&inputs, &opts).unwrap();
        let results = outputs.iter().map(bytes_of).collect::<Vec<_>>();
        for (k, bytes) in results.iter().enumerate() {
            let same = crc32(bytes) == crc.next().unwrap();
            c.check(same, || format!("{what}: result {k} differs in elements {i}.."));
        }
        let expected = FpFlags::from_bits_truncate(expected);
        c.check(raised == expected, || {
            format!("{what}: elements {i}.. raised {raised:?}, NumPy {expected:?}")
        });
    }
}

/// Digests can only be compared if the C library is the one NumPy used.
fn comparable(record: &Value, same_libc: bool) -> bool {
    same_libc || !uses_libc(record["op"].as_str().unwrap())
}

#[test]
fn reproducible_arguments() {
    let same_libc = same_libc();
    let mut c = Checker::new("math_values");
    for record in golden_records!("math_values").iter().skip(1) {
        if !comparable(record, same_libc) {
            continue;
        }
        let (ins, _) = record["types"].as_str().unwrap().split_once("->").unwrap();
        let kind = record["kind"].as_str().unwrap();
        let n = record["n"].as_u64().unwrap() as usize;
        let args: Vec<_> =
            ins.chars().zip(50..).map(|(t, seed)| inputs(t, kind, seed, n)).collect();
        check(&mut c, record, &args);
    }
    c.finish();
}

/// The arguments of `test_umath_accuracy.py`.
#[test]
fn accuracy_arguments() {
    let same_libc = same_libc();
    let mut c = Checker::new("math_validation");
    for record in golden_records!("math_validation") {
        if !comparable(&record, same_libc) {
            continue;
        }
        let x = match raw::code(&record["x"]) {
            "f4" => NdArray::from_vec(raw::vec::<f32>(&record["x"])),
            _ => NdArray::from_vec(raw::vec::<f64>(&record["x"])),
        };
        check(&mut c, &record, &[x]);
    }
    c.finish();
}
