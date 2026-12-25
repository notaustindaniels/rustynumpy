//! `rustynumpy_random::dist` against what NumPy 2.5.3 makes of the same bits
//! (`tools/golden/gen_dist.py`).
//!
//! Everything is compared exactly: NumPy and this port call the same functions of libm. The
//! records come from glibc on a CPU with FMA; where `exp`, `log` or `pow` round differently,
//! a few values differ in the last bit (with NumPy as well).

#[path = "k_dist/sources.rs"]
mod sources;

use rustynumpy_core::error::Result;
use rustynumpy_random::BitSource;
use rustynumpy_random::dist::legacy::{self, SavedGauss};
use rustynumpy_random::dist::{self, Binomial, BoundedBuffer, BoundedInt};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Ulp, Value};
use sources::{Source, Streams};

/// Results of one record: their bits, zero-extended, and a readable form of the first ones.
struct Output {
    bits: Vec<u64>,
    head: String,
}

trait Bits: Raw + std::fmt::Debug {
    fn bits(self) -> u64;
}
macro_rules! bits {
    ($($t:ty: |$x:ident| $bits:expr;)*) => {$(
        impl Bits for $t {
            fn bits(self) -> u64 {
                let $x = self;
                let bits = $bits;
                bits as u64
            }
        }
    )*};
}
bits! {
    bool: |x| x;
    u8: |x| x; u16: |x| x; u32: |x| x; u64: |x| x;
    i8: |x| x as u8; i16: |x| x as u16; i32: |x| x as u32; i64: |x| x;
    f32: |x| if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() };
    f64: |x| if x.is_nan() { 0x7ff8_0000_0000_0000u64 } else { x.to_bits() };
}

fn output<T: Bits>(values: &[T]) -> Output {
    Output {
        bits: values.iter().map(|x| x.bits()).collect(),
        head: format!("{:?}", &values[..values.len().min(3)]),
    }
}

/// `digest` of the generator script.
fn digest(bits: &[u64]) -> String {
    const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
    let (sum, _) = bits.iter().fold((0u64, MULTIPLIER), |(sum, power), &b| {
        (sum.wrapping_add(b.wrapping_mul(power)), power.wrapping_mul(MULTIPLIER))
    });
    format!("{sum:016x}")
}

/// The recorded first results in the form of [`Output`].
fn recorded_head(v: &Value) -> Output {
    match raw::code(v) {
        "f8" => output(&raw::vec::<f64>(v)),
        "f4" => output(&raw::vec::<f32>(v)),
        "b1" => output(&raw::vec::<bool>(v)),
        "i1" => output(&raw::vec::<i8>(v)),
        "u1" => output(&raw::vec::<u8>(v)),
        "i2" => output(&raw::vec::<i16>(v)),
        "u2" => output(&raw::vec::<u16>(v)),
        "i4" => output(&raw::vec::<i32>(v)),
        "u4" => output(&raw::vec::<u32>(v)),
        "i8" => output(&raw::vec::<i64>(v)),
        "u8" => output(&raw::vec::<u64>(v)),
        other => panic!("unexpected type {other}"),
    }
}

fn many<T: Bits>(n: usize, mut draw: impl FnMut() -> T) -> Output {
    output(&(0..n).map(|_| draw()).collect::<Vec<_>>())
}

fn filled<T: Bits + Default>(n: usize, fill: impl FnOnce(&mut [T])) -> Output {
    let mut out = vec![T::default(); n];
    fill(&mut out);
    output(&out)
}

/// Runs one record of `dist`.
fn run<B: BitSource + ?Sized>(
    bits: &mut B,
    name: &str,
    p: &[f64],
    i: &[i64],
    n: usize,
    saved: &mut SavedGauss,
) -> Output {
    let cache = &mut Binomial::new();
    if let Some(name) = name.strip_prefix("bounded.") {
        let (method, kind) = name.split_once('.').unwrap();
        return run_bounded(bits, kind, i[0], i[1], method == "masked", n);
    }
    if let Some(name) = name.strip_prefix("legacy.") {
        return match name {
            "gauss" => many(n, || legacy::gauss(bits, saved)),
            "standard_exponential" => many(n, || legacy::standard_exponential(bits)),
            "exponential" => many(n, || legacy::exponential(bits, p[0])),
            "standard_gamma" => many(n, || legacy::standard_gamma(bits, saved, p[0])),
            "gamma" => many(n, || legacy::gamma(bits, saved, p[0], p[1])),
            "pareto" => many(n, || legacy::pareto(bits, p[0])),
            "weibull" => many(n, || legacy::weibull(bits, p[0])),
            "power" => many(n, || legacy::power(bits, p[0])),
            "rayleigh" => many(n, || legacy::rayleigh(bits, p[0])),
            "chisquare" => many(n, || legacy::chisquare(bits, saved, p[0])),
            "noncentral_chisquare" => {
                many(n, || legacy::noncentral_chisquare(bits, saved, p[0], p[1]))
            }
            "f" => many(n, || legacy::f(bits, saved, p[0], p[1])),
            "noncentral_f" => many(n, || legacy::noncentral_f(bits, saved, p[0], p[1], p[2])),
            "wald" => many(n, || legacy::wald(bits, saved, p[0], p[1])),
            "normal" => many(n, || legacy::normal(bits, saved, p[0], p[1])),
            "lognormal" => many(n, || legacy::lognormal(bits, saved, p[0], p[1])),
            "standard_t" => many(n, || legacy::standard_t(bits, saved, p[0])),
            "standard_cauchy" => many(n, || legacy::standard_cauchy(bits, saved)),
            "beta" => many(n, || legacy::beta(bits, saved, p[0], p[1])),
            "vonmises" => many(n, || legacy::vonmises(bits, p[0], p[1])),
            "binomial" => {
                let mut params = p.iter().zip(i).cycle();
                many(n, || {
                    let (&p, &n) = params.next().unwrap();
                    legacy::binomial(bits, p, n, cache)
                })
            }
            "negative_binomial" => many(n, || legacy::negative_binomial(bits, saved, p[0], p[1])),
            "hypergeometric" => many(n, || legacy::hypergeometric(bits, i[0], i[1], i[2])),
            "zipf" => many(n, || legacy::zipf(bits, p[0])),
            "geometric" => many(n, || legacy::geometric(bits, p[0])),
            "logseries" => many(n, || legacy::logseries(bits, p[0])),
            other => panic!("unknown function legacy.{other}"),
        };
    }
    match name {
        "standard_uniform" => filled(n, |out| dist::standard_uniform_fill(bits, out)),
        "standard_uniform_f32" => filled(n, |out| dist::standard_uniform_fill_f32(bits, out)),
        "standard_normal" => filled(n, |out| dist::standard_normal_fill(bits, out)),
        "standard_normal_f32" => filled(n, |out| dist::standard_normal_fill_f32(bits, out)),
        "standard_exponential" => filled(n, |out| dist::standard_exponential_fill(bits, out)),
        "standard_exponential_f32" => {
            filled(n, |out| dist::standard_exponential_fill_f32(bits, out))
        }
        "standard_exponential_inv" => {
            filled(n, |out| dist::standard_exponential_inv_fill(bits, out))
        }
        "standard_exponential_inv_f32" => {
            filled(n, |out| dist::standard_exponential_inv_fill_f32(bits, out))
        }
        "uniform" => many(n, || dist::uniform(bits, p[0], p[1])),
        "positive_i64" => many(n, || dist::positive_i64(bits)),
        "positive_i32" => many(n, || dist::positive_i32(bits)),
        "standard_gamma" => many(n, || dist::standard_gamma(bits, p[0])),
        "standard_gamma_f32" => many(n, || dist::standard_gamma_f32(bits, p[0] as f32)),
        "gamma" => many(n, || dist::gamma(bits, p[0], p[1])),
        "gamma_f32" => many(n, || dist::gamma_f32(bits, p[0] as f32, p[1] as f32)),
        "normal" => many(n, || dist::normal(bits, p[0], p[1])),
        "exponential" => many(n, || dist::exponential(bits, p[0])),
        "beta" => many(n, || dist::beta(bits, p[0], p[1])),
        "chisquare" => many(n, || dist::chisquare(bits, p[0])),
        "f" => many(n, || dist::f(bits, p[0], p[1])),
        "standard_cauchy" => many(n, || dist::standard_cauchy(bits)),
        "pareto" => many(n, || dist::pareto(bits, p[0])),
        "weibull" => many(n, || dist::weibull(bits, p[0])),
        "power" => many(n, || dist::power(bits, p[0])),
        "laplace" => many(n, || dist::laplace(bits, p[0], p[1])),
        "gumbel" => many(n, || dist::gumbel(bits, p[0], p[1])),
        "logistic" => many(n, || dist::logistic(bits, p[0], p[1])),
        "lognormal" => many(n, || dist::lognormal(bits, p[0], p[1])),
        "rayleigh" => many(n, || dist::rayleigh(bits, p[0])),
        "standard_t" => many(n, || dist::standard_t(bits, p[0])),
        "noncentral_chisquare" => many(n, || dist::noncentral_chisquare(bits, p[0], p[1])),
        "noncentral_f" => many(n, || dist::noncentral_f(bits, p[0], p[1], p[2])),
        "wald" => many(n, || dist::wald(bits, p[0], p[1])),
        "vonmises" => many(n, || dist::vonmises(bits, p[0], p[1])),
        "triangular" => many(n, || dist::triangular(bits, p[0], p[1], p[2])),
        "poisson" => many(n, || dist::poisson(bits, p[0])),
        "negative_binomial" => many(n, || dist::negative_binomial(bits, p[0], p[1])),
        "binomial" => {
            let mut params = p.iter().zip(i).cycle();
            many(n, || {
                let (&p, &n) = params.next().unwrap();
                dist::binomial(bits, p, n, cache)
            })
        }
        "logseries" => many(n, || dist::logseries(bits, p[0])),
        "geometric" => many(n, || dist::geometric(bits, p[0])),
        "zipf" => many(n, || dist::zipf(bits, p[0])),
        "hypergeometric" => many(n, || dist::hypergeometric(bits, i[0], i[1], i[2])),
        "interval" => many(n, || dist::interval(bits, i[0] as u64)),
        "bounded_u64" => many(n, || dist::bounded_u64(bits, i[0] as u64, i[1] as u64, i[2] != 0)),
        other => panic!("unknown function {other}"),
    }
}

macro_rules! with_int_type {
    ($kind:expr, $t:ident => $body:expr) => {
        match $kind {
            "bool" | "b1" => {
                type $t = bool;
                $body
            }
            "int8" | "i1" => {
                type $t = i8;
                $body
            }
            "uint8" | "u1" => {
                type $t = u8;
                $body
            }
            "int16" | "i2" => {
                type $t = i16;
                $body
            }
            "uint16" | "u2" => {
                type $t = u16;
                $body
            }
            "int32" | "i4" => {
                type $t = i32;
                $body
            }
            "uint32" | "u4" => {
                type $t = u32;
                $body
            }
            "int64" | "i8" => {
                type $t = i64;
                $body
            }
            "uint64" | "u8" => {
                type $t = u64;
                $body
            }
            other => panic!("unknown type {other}"),
        }
    };
}

trait FromI64 {
    fn from_i64(v: i64) -> Self;
}
macro_rules! from_i64 {
    ($($t:ty)*) => {$(
        impl FromI64 for $t {
            fn from_i64(v: i64) -> Self {
                v as $t
            }
        }
    )*};
}
from_i64!(i8 u8 i16 u16 i32 u32 i64 u64);
impl FromI64 for bool {
    fn from_i64(v: i64) -> Self {
        v != 0
    }
}

fn run_bounded<B: BitSource + ?Sized>(
    bits: &mut B,
    kind: &str,
    low: i64,
    high: i64,
    masked: bool,
    n: usize,
) -> Output {
    with_int_type!(kind, T => {
        filled(n, |out: &mut [T]| {
            dist::bounded_fill(bits, T::from_i64(low), T::from_i64(high), masked, out);
        })
    })
}

fn floats(record: &Value) -> Vec<f64> {
    record.get("p").map(raw::vec).unwrap_or_default()
}

fn same_gauss(a: SavedGauss, b: SavedGauss) -> bool {
    a.has_gauss == b.has_gauss && a.gauss.bits() == b.gauss.bits()
}

/// Compares the results, the number of raw values used and what is left in buffers.
fn compare(check: &mut Checker, record: &Value, out: &Output, source: &Source, gauss: SavedGauss) {
    let what = || {
        let ints = record.get("i").map(raw::vec::<i64>).unwrap_or_default();
        format!("{} {:?} {ints:?} on {}", record["f"], floats(record), record["src"])
    };
    let head = recorded_head(&record["head"]);
    let same_head = out.bits.starts_with(&head.bits);
    check.check(same_head, || format!("{}: got {} not {}", what(), out.head, head.head));
    check.check(digest(&out.bits) == record["hash"], || format!("{}: later results", what()));
    let expected = (record["used"].as_u64().unwrap(), record.get("buffered").is_some());
    let used = source.used(record);
    check.check(used == expected, || format!("{}: used {used:?} not {expected:?}", what()));
    let expected = record.get("gauss").map(raw::one::<f64>);
    let expected = SavedGauss { has_gauss: expected.is_some(), gauss: expected.unwrap_or(0.0) };
    check.check(same_gauss(gauss, expected), || {
        format!("{}: saved {gauss:?} not {expected:?}", what())
    });
}

/// Replays all records whose function name passes `select`.
fn replay(topic: &str, select: impl Fn(&str) -> bool) {
    let streams = Streams::load();
    let mut check = Checker::new(topic);
    for (index, record) in golden_records!("dist").iter().enumerate() {
        let name = record["f"].as_str().unwrap();
        if !select(name) {
            continue;
        }
        let p = floats(record);
        let i: Vec<i64> = record.get("i").map(raw::vec).unwrap_or_default();
        let n = record["n"].as_u64().unwrap() as usize;
        let mut source = streams.source(record);
        let mut saved = SavedGauss::default();
        // Every other record goes through a trait object.
        let out = if index % 2 == 0 {
            run(&mut source, name, &p, &i, n, &mut saved)
        } else {
            run(&mut source as &mut dyn BitSource, name, &p, &i, n, &mut saved)
        };
        compare(&mut check, record, &out, &source, saved);
    }
    check.finish();
}

const DISCRETE: [&str; 8] = [
    "poisson",
    "negative_binomial",
    "binomial",
    "geometric",
    "logseries",
    "zipf",
    "hypergeometric",
    "interval",
];

#[test]
fn continuous_distributions() {
    replay("continuous", |f| {
        !f.starts_with("legacy.") && !f.starts_with("bounded") && !DISCRETE.contains(&f)
    });
}

#[test]
fn discrete_distributions() {
    replay("discrete", |f| DISCRETE.contains(&f));
}

#[test]
fn legacy_distributions() {
    replay("legacy", |f| f.starts_with("legacy."));
}

#[test]
fn bounded_integers() {
    replay("bounded", |f| f.starts_with("bounded"));
}

/// Records of `dist_misc` whose function name passes `select`.
fn misc(select: impl Fn(&str) -> bool) -> Vec<Value> {
    let mut records = golden_records!("dist_misc");
    records.retain(|r| select(r["f"].as_str().unwrap()));
    records
}

#[test]
fn special_functions() {
    let mut check = Checker::new("special functions");
    for record in misc(|f| matches!(f, "loggam" | "log_factorial" | "kahan_sum")) {
        let expected: Vec<f64> = raw::vec(&record["y"]);
        let (x, y): (Vec<f64>, Vec<f64>) = match record["f"].as_str().unwrap() {
            "loggam" => {
                let x: Vec<f64> = raw::vec(&record["x"]);
                (x.clone(), x.into_iter().map(dist::loggam).collect())
            }
            "log_factorial" => {
                let k: Vec<i64> = raw::vec(&record["x"]);
                let y = k.iter().map(|&k| dist::log_factorial(k)).collect();
                (k.iter().map(|&k| k as f64).collect(), y)
            }
            _ => {
                let x: Vec<f64> = raw::vec(&record["x"]);
                let sum = dist::kahan_sum(&x);
                (vec![x.len() as f64], vec![sum])
            }
        };
        assert_eq!(y.len(), expected.len());
        for ((x, y), e) in x.iter().zip(&y).zip(&expected) {
            check.check(y.ulps(*e) == 0, || format!("{}({x}) = {y} not {e}", record["f"]));
        }
    }
    check.finish();
}

/// The saved variate after 0, 1, 2, .. normals from a state that a user has set.
#[test]
fn saved_gauss() {
    let streams = Streams::load();
    let mut check = Checker::new("saved gauss");
    for record in misc(|f| f == "saved_gauss") {
        let has_gauss: Vec<bool> = raw::vec(&record["has_gauss"]);
        let gauss: Vec<f64> = raw::vec(&record["gauss"]);
        let normals: Vec<f64> = raw::vec(&record["y"]);
        let mut source = streams.source(&record);
        let mut saved = SavedGauss { has_gauss: has_gauss[0], gauss: gauss[0] };
        for (i, normal) in normals.iter().enumerate() {
            let y = legacy::gauss(&mut source, &mut saved);
            let expected = SavedGauss { has_gauss: has_gauss[i + 1], gauss: gauss[i + 1] };
            check.check(y.bits() == normal.bits() && same_gauss(saved, expected), || {
                format!("normal {i} from {}, {}: {y}, {saved:?}", has_gauss[0], gauss[0])
            });
        }
    }
    check.finish();
}

/// One buffer serves a whole array whose limits differ from element to element.
#[test]
fn bounded_integers_with_changing_limits() {
    fn draw<T: BoundedInt + Bits>(source: &mut Source, record: &Value) -> (Vec<T>, Vec<T>) {
        let (low, high): (Vec<T>, Vec<T>) = (raw::vec(&record["low"]), raw::vec(&record["high"]));
        let masked = record["masked"].as_bool().unwrap();
        let mut buffer = BoundedBuffer::new();
        let draw = |(&low, &high): (&T, &T)| dist::bounded(source, &mut buffer, low, high, masked);
        (low.iter().zip(&high).map(draw).collect(), raw::vec(&record["y"]))
    }
    let streams = Streams::load();
    let mut check = Checker::new("changing limits");
    for record in misc(|f| f == "bounded") {
        let kind = raw::code(&record["y"]);
        let mut source = streams.source(&record);
        with_int_type!(kind, T => {
            let (y, expected) = draw::<T>(&mut source, &record);
            check.check(y == expected, || format!("{kind} on {}", record["src"]));
        });
        let expected = (record["used"].as_u64().unwrap(), record["buffered"] == 1);
        check.check(source.used(&record) == expected, || format!("{kind}: bits used"));
    }
    check.finish();
}

#[test]
fn multinomials() {
    let streams = Streams::load();
    let mut check = Checker::new("multinomial");
    for record in misc(|f| f.ends_with("multinomial")) {
        let p = floats(&record);
        let n = record["n"].as_i64().unwrap();
        let expected: Vec<i64> = raw::vec(&record["y"]);
        // Old contents must not matter.
        let mut out = vec![-1; expected.len()];
        let mut source = streams.source(&record);
        let mut cache = Binomial::new();
        for row in out.chunks_exact_mut(p.len()) {
            if record["f"] == "multinomial" {
                dist::multinomial(&mut source, n, row, &p, &mut cache);
            } else {
                legacy::multinomial(&mut source, n, row, &p, &mut cache);
            }
        }
        let what = || format!("{} {n} {p:?} on {}", record["f"], record["src"]);
        check.check(out == expected, || format!("{}: {out:?} not {expected:?}", what()));
        let used = source.used(&record).0;
        check.check(used == record["used"], || format!("{}: used {used}", what()));
    }
    check.finish();
}

#[test]
fn multivariate_hypergeometric() {
    let streams = Streams::load();
    let mut check = Checker::new("multivariate hypergeometric");
    let draw = |source: &mut Source, record: &Value, out: &mut [i64]| -> Result<()> {
        let colors: Vec<i64> = raw::vec(&record["colors"]);
        let nsample = record["nsample"].as_i64().unwrap();
        if record["f"] == "mvhg.count" {
            dist::multivariate_hypergeometric_count(source, &colors, nsample, out)
        } else {
            dist::multivariate_hypergeometric_marginals(source, &colors, nsample, out)
        }
    };
    for record in misc(|f| f.starts_with("mvhg.")) {
        let what = || {
            format!(
                "{} {:?} {}",
                record["f"],
                raw::vec::<i64>(&record["colors"]),
                record["nsample"]
            )
        };
        if let Some(message) = record.get("message") {
            let mut source = Source::Script { words: &[], pos: 0 };
            let mut out = vec![0; raw::vec::<i64>(&record["colors"]).len()];
            let error = draw(&mut source, &record, &mut out).expect_err("NumPy refuses this");
            check.check(error.kind().python_name() == record["error"], || {
                format!("{}: {:?} not {}", what(), error.kind(), record["error"])
            });
            check.check(error.message() == message.as_str().unwrap(), || {
                format!("{}: {} not {message}", what(), error.message())
            });
            continue;
        }
        let expected: Vec<i64> = raw::vec(&record["y"]);
        let mut out = vec![-1; expected.len()];
        let mut source = streams.source(&record);
        draw(&mut source, &record, &mut out).unwrap();
        check.check(out == expected, || format!("{}: {out:?} not {expected:?}", what()));
        let expected = (record["used"].as_u64().unwrap(), record["buffered"] == 1);
        check.check(source.used(&record) == expected, || format!("{}: bits used", what()));
    }
    check.finish();
}

/// Adjacent uniforms on both sides of the limit where a rejection method changes its mind:
/// any difference in the formulas, down to the last bits, shows here.
#[test]
fn rejection_limits() {
    let streams = Streams::load();
    let mut check = Checker::new("rejection limits");
    for record in golden_records!("dist_flips") {
        let name = record["f"].as_str().unwrap();
        let p = floats(&record);
        let i: Vec<i64> = record.get("i").map(raw::vec).unwrap_or_default();
        let at = record["at"].as_u64().unwrap() as usize;
        let mut words = streams.pcg[at..at + 64].to_vec();
        words[0] = raw::one(&record["first"]);
        let expected = recorded_head(&record["out"]);
        for (side, word) in raw::vec::<u64>(&record["words"]).into_iter().enumerate() {
            words[record["index"].as_u64().unwrap() as usize] = word;
            let mut source = Source::Script { words: &words, pos: 0 };
            let out = run(&mut source, name, &p, &i, 1, &mut SavedGauss::default());
            let Source::Script { pos, .. } = source else { unreachable!() };
            check.check(record["used"][side] == pos && out.bits[0] == expected.bits[side], || {
                format!("{name} {p:?} {i:?}, side {side}: {} after {pos}", out.head)
            });
        }
    }
    check.finish();
}

/// Doubles for which NumPy reads outside of a table or never returns.
#[test]
fn bits_that_break_numpy() {
    let double = |x: f64| ((x * 9007199254740992.0) as u64) << 11;
    // 0 / 0 becomes an index into the table of factorials.
    let words = [double(0.0), double(0.5), double(0.75), double(0.5)];
    let mut source = Source::Script { words: &words, pos: 0 };
    assert!((0..=15).contains(&dist::hypergeometric(&mut source, 15, 15, 15)));
    let mut source = Source::Script { words: &words, pos: 0 };
    assert!((0..=15).contains(&legacy::hypergeometric(&mut source, 15, 15, 15)));
    // The partial sums of the geometric series stay below the uniform.
    let mut source = Source::Script { words: &[u64::MAX], pos: 0 };
    assert!(dist::geometric(&mut source, 0.7) > 25);
}

#[test]
#[should_panic(expected = "invalid hypergeometric parameters")]
fn hypergeometric_checks_its_arguments() {
    dist::hypergeometric(&mut Source::Script { words: &[1], pos: 0 }, 3, 4, 8);
}
