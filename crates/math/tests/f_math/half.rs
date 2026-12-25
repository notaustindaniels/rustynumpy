use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::{f16, half, real};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use super::common::*;

fn every_half() -> impl Iterator<Item = f16> {
    (0..=u16::MAX).map(f16::from_bits)
}

/// Every half, the midpoints between neighbours, and the wide numbers next to those.
fn boundaries<T: Generated>(from_f64: fn(f64) -> T, next: fn(T, f64) -> T) -> Vec<T> {
    let mut out = Vec::new();
    for h in 0..0x7c00u32 {
        let (exp, sig) = ((h >> 10) as i32, (h & 0x3ff) as f64);
        let (value, step) = match exp {
            0 => (sig * 2f64.powi(-24), 2f64.powi(-24)),
            _ => ((1024.0 + sig) * 2f64.powi(exp - 25), 2f64.powi(exp - 25)),
        };
        let mid = from_f64(value + step / 2.0);
        for x in [from_f64(value), next(mid, 0.0), mid, next(mid, f64::INFINITY)] {
            out.extend([x, real::negative(x)]);
        }
    }
    out
}

fn bits(h: &f16) -> Vec<u8> {
    h.to_bits().to_le_bytes().to_vec()
}

/// Conversion to half, one by one and as a slice. NaN payloads count here.
fn check_narrow<T: Copy>(
    c: &mut Checker,
    record: &Value,
    x: Vec<T>,
    f: fn(T) -> f16,
) -> Vec<FpFlags> {
    let (r, flags) = run(x, f);
    check_digest(c, record, "crc", r.iter().map(bits));
    check_digest(c, record, "flags", flags.iter().map(|f| vec![f.bits()]));
    flags
}

fn check_narrow_slice(c: &mut Checker, record: &Value, x: &[f32], flags: &[FpFlags]) {
    let what = record["op"].as_str().unwrap();
    // An odd offset, so that blocks start in the middle of a pattern.
    for (x, flags) in [(x, flags), (&x[3..], &flags[3..])] {
        let mut out = vec![f16::ZERO; x.len()];
        half::f32_to_f16_slice(x, &mut out);
        for (x, r) in x.iter().zip(&out) {
            let e = half::from_f32(*x);
            c.check(r.to_bits() == e.to_bits(), || {
                format!("{what}: slice of {x:?}: {r:?}, not {e:?}")
            });
        }
        // Flags of short slices: whole blocks, a tail, and both.
        for len in [1, 7, 8, 9, 16, 21] {
            for (x, f) in x.chunks(len).zip(flags.chunks(len)).step_by(3) {
                let mut out = [f16::ZERO; 21];
                let raised = fpe::with(|| half::f32_to_f16_slice(x, &mut out[..x.len()])).1;
                let expected = f.iter().fold(FpFlags::EMPTY, |a, &b| a | b);
                c.check(raised == expected, || {
                    format!("{what}: slice {x:?} raised {raised:?}, not {expected:?}")
                });
            }
        }
    }
}

#[test]
fn half_precision() {
    let mut c = Checker::new("half precision");
    for record in &golden_records!("math_half") {
        let op = record["op"].as_str().unwrap();
        match (op, record["t"].as_str()) {
            ("from_half", Some("f4")) => {
                let (r, flags) = run(every_half(), half::to_f32);
                check_digest(&mut c, record, "crc", r.iter().map(|x| x.to_le_bytes().to_vec()));
                c.check(flags.iter().all(|f| f.is_empty()), || "to_f32 raised an error");
                let input: Vec<f16> = every_half().collect();
                for start in [0, 5] {
                    let mut out = vec![0f32; input.len() - start];
                    let raised = fpe::with(|| half::f16_to_f32_slice(&input[start..], &mut out)).1;
                    c.check(raised.is_empty(), || format!("f16_to_f32_slice raised {raised:?}"));
                    let same = out.iter().zip(&r[start..]).all(|(a, b)| a.to_bits() == b.to_bits());
                    c.check(same, || "f16_to_f32_slice differs from to_f32");
                }
            }
            ("from_half", _) => {
                let (r, flags) = run(every_half(), half::to_f64);
                check_digest(&mut c, record, "crc", r.iter().map(|x| x.to_le_bytes().to_vec()));
                c.check(flags.iter().all(|f| f.is_empty()), || "to_f64 raised an error");
            }
            ("integer", Some("i8")) => {
                let x = raw::vec::<i64>(&record["x"]);
                let r = run(x.iter().copied(), half::from_i64);
                check_close(&mut c, record, "r", &x, &r, 0, FpFlags::ALL);
            }
            ("integer", _) => {
                let x = raw::vec::<u64>(&record["x"]);
                let r = run(x.iter().copied(), half::from_u64);
                check_close(&mut c, record, "r", &x, &r, 0, FpFlags::ALL);
            }
            (_, Some("f4")) => {
                let x = match op {
                    "boundaries" => boundaries(|x| x as f32, |x, y| real::nextafter(x, y as f32)),
                    "random_bits" => splitmix(7, 40000)
                        .iter()
                        .map(|z| f32::from_bits((z >> 32) as u32))
                        .collect(),
                    _ => bulk::<f32>("near", 8, 40000),
                };
                let flags = check_narrow(&mut c, record, x.clone(), half::from_f32);
                check_narrow_slice(&mut c, record, &x, &flags);
            }
            (_, Some(_)) => {
                let x = match op {
                    "boundaries" => boundaries(|x| x, real::nextafter),
                    "random_bits" => splitmix(7, 40000).into_iter().map(f64::from_bits).collect(),
                    _ => bulk::<f64>("near", 8, 40000),
                };
                check_narrow(&mut c, record, x, half::from_f64);
            }
            _ => check_function(&mut c, record, op),
        }
    }
    c.finish();
}

fn check_function(c: &mut Checker, record: &Value, op: &str) {
    if super::real::check_binary::<f16>(c, record) {
        return;
    }
    if let Some(f) = super::real::unary::<f16>(op) {
        // With another C library than NumPy's a few results are rounded the other way.
        let elementary = "sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp exp2 \
                          expm1 log log2 log10 log1p cbrt";
        if libm_ulps() > 0 && elementary.split(' ').any(|name| name == op) {
            let results: Vec<_> = every_half().map(|x| f(x).canonical()).collect();
            let blocks = blocks_equal(record, "crc", results.into_iter());
            let failed = blocks.iter().filter(|same| !**same).count();
            return c.check(failed <= 5, || format!("{op}: {failed} blocks of 256 differ"));
        }
        return check_exact(c, record, every_half(), f);
    }
    if let Some(kind) = record["kind"].as_str() {
        let f: fn(f16, f16) -> bool = match op {
            "eq" => half::eq,
            "ne" => half::ne,
            "lt" => half::lt,
            "le" => half::le,
            "gt" => half::gt,
            "ge" => half::ge,
            _ => panic!("unknown operation {op}"),
        };
        let args = super::real::arguments::<f16>(kind);
        return check_digest(c, record, "crc", args.iter().map(|&(x, y)| vec![f(x, y) as u8]));
    }
    let test: fn(f16) -> bool = match op {
        "signbit" => real::signbit,
        "isnan" => real::isnan,
        "isinf" => real::isinf,
        "isfinite" => real::isfinite,
        "modf" => return check_exact2(c, record, every_half(), real::modf),
        "frexp" => {
            let (r, flags) = run(every_half(), real::frexp);
            check_digest(c, record, "crc", r.iter().map(|r| r.0.canonical()));
            check_digest(c, record, "crc2", r.iter().map(|r| r.1.to_le_bytes().to_vec()));
            return check_flags(c, record, &flags);
        }
        _ => panic!("unknown operation {op}"),
    };
    check_digest(c, record, "crc", every_half().map(|h| vec![test(h) as u8]));
}

#[test]
#[should_panic(expected = "slices of different length")]
fn slices_must_have_the_same_length() {
    half::f16_to_f32_slice(&[f16::ONE; 3], &mut [0.0; 2]);
}

#[test]
fn unaligned_memory() {
    let bytes: Vec<u8> = (0..101).map(|i| (i * 37) as u8).collect();
    let mut out = [0u8; 201];
    // SAFETY: 50 halves from byte 1 on, 50 floats from byte 1 on.
    unsafe { half::f16_to_f32_raw(bytes[1..].as_ptr().cast(), out[1..].as_mut_ptr().cast(), 50) };
    for i in 0..50 {
        let h = f16::from_le_bytes([bytes[1 + 2 * i], bytes[2 + 2 * i]]);
        let x = f32::from_le_bytes(out[1 + 4 * i..5 + 4 * i].try_into().unwrap());
        assert_eq!(x.to_bits(), half::to_f32(h).to_bits());
    }
    let mut back = [0u8; 101];
    // SAFETY: as above, in the other direction.
    unsafe { half::f32_to_f16_raw(out[1..].as_ptr().cast(), back[1..].as_mut_ptr().cast(), 50) };
    assert_eq!(back[1..], bytes[1..]);
}

/// The functions with a name of their own agree with the ones checked against NumPy.
#[test]
fn other_functions() {
    for (x, y) in super::real::arguments::<f16>("special") {
        let bits = |(q, r): (f16, f16)| (q.canonical(), r.canonical());
        assert_eq!(bits(half::divmod(x, y)), bits(real::divmod(x, y)), "{x:?} {y:?}");
        assert_eq!(half::iszero(x), half::eq(x, f16::ZERO));
        if !half::isnan(x) && !half::isnan(y) {
            assert_eq!(half::eq_nonan(x, y), half::eq(x, y));
            assert_eq!(half::lt_nonan(x, y), half::lt(x, y));
            assert_eq!(half::le_nonan(x, y), half::le(x, y));
        }
    }
}
