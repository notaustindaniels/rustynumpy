//! The format of the files in `../data`.

use rnp_random::{
    BitGen, Mt19937, Pcg64, Pcg64Dxsm, Philox, RandomError, SeedSequence, SeedableBitGen, Sfc64,
};
use std::fmt::Debug;
use std::str::FromStr;

/// Elements separated by commas; `-` stands for none.
pub fn list<T: FromStr<Err: Debug>>(text: &str) -> Vec<T> {
    match text {
        "-" => Vec::new(),
        _ => text.split(',').map(|v| v.parse().unwrap()).collect(),
    }
}

/// A bit generator given by name, with the state after `kind(seed)`.
pub fn bit_generator(kind: &str, seed: u32) -> Box<dyn BitGen> {
    let seed = SeedSequence::new(seed);
    match kind {
        "mt19937" => Box::new(Mt19937::from_seed_sequence(&seed)),
        "pcg64" => Box::new(Pcg64::from_seed_sequence(&seed)),
        "pcg64dxsm" => Box::new(Pcg64Dxsm::from_seed_sequence(&seed)),
        "philox" => Box::new(Philox::from_seed_sequence(&seed)),
        "sfc64" => Box::new(Sfc64::from_seed_sequence(&seed)),
        _ => panic!("unknown bit generator {kind}"),
    }
}

/// The function `digest` of `generate.py`.
pub fn digest(words: impl IntoIterator<Item = u64>) -> String {
    let hash = words.into_iter().fold(0, |h: u64, word| {
        let h = (h ^ word).wrapping_mul(0x9E3779B97F4A7C15);
        h ^ (h >> 32)
    });
    format!("{hash:016x}")
}

/// Everything drawn in a test case.
#[derive(Debug)]
pub enum Drawn {
    Double(Vec<f64>),
    Single(Vec<f32>),
    Integer(Vec<i64>),
    Unsigned(Vec<u64>),
}

impl Drawn {
    fn words(&self) -> Vec<u64> {
        fn double(v: &f64) -> u64 {
            if v.is_nan() {
                0x7ff8 << 48
            } else {
                v.to_bits()
            }
        }
        fn single(v: &f32) -> u64 {
            if v.is_nan() {
                0x7fc0 << 16
            } else {
                v.to_bits().into()
            }
        }
        match self {
            Drawn::Double(v) => v.iter().map(double).collect(),
            Drawn::Single(v) => v.iter().map(single).collect(),
            Drawn::Integer(v) => v.iter().map(|&v| v as u64).collect(),
            Drawn::Unsigned(v) => v.clone(),
        }
    }

    /// Whether the first values are those listed, up to rounding errors.
    fn starts_with(&self, expected: &str, tolerance: f64) -> bool {
        fn close(v: f64, expected: f64, tolerance: f64) -> bool {
            v == expected
                || (v.is_nan() && expected.is_nan())
                || (v - expected).abs() <= tolerance * expected.abs()
        }
        match self {
            Drawn::Double(v) => {
                let mut pairs = v.iter().zip(list::<f64>(expected));
                pairs.all(|(&v, e)| close(v, e, tolerance))
            }
            Drawn::Single(v) => {
                let mut pairs = v.iter().zip(list::<f64>(expected));
                pairs.all(|(&v, e)| close(v.into(), e, 1e-4))
            }
            Drawn::Integer(v) => {
                // Large ones are rounded numbers.
                let mut pairs = v.iter().zip(list::<i64>(expected));
                pairs.all(|(&v, e)| v == e || close(v as f64, e as f64, 1e-9))
            }
            Drawn::Unsigned(v) => v.starts_with(&list(expected)),
        }
    }
}

impl From<Vec<f64>> for Drawn {
    fn from(v: Vec<f64>) -> Drawn {
        Drawn::Double(v)
    }
}

impl From<Vec<f32>> for Drawn {
    fn from(v: Vec<f32>) -> Drawn {
        Drawn::Single(v)
    }
}

impl From<Vec<i64>> for Drawn {
    fn from(v: Vec<i64>) -> Drawn {
        Drawn::Integer(v)
    }
}

/// Compares an outcome with the last fields of a line: `! kind message` for an
/// error, otherwise `exact` or `libm`, the digest and the first values. `tail`
/// describes the state after drawing.
///
/// Results marked `libm` depend on the last bits of the platform's elementary
/// functions. If those are not the ones that NumPy used for the fixtures, only
/// the first values are compared, with a tolerance.
pub fn check(
    line: &str,
    expected: &[&str],
    outcome: Result<Drawn, RandomError>,
    tail: &[u64],
    same_libm: bool,
) {
    let drawn = match (expected, outcome) {
        (["!", kind, ..], Err(error)) => {
            let message = line.split_once(&format!("! {kind} ")).unwrap().1;
            let actual = (format!("{:?}Error", error.kind()), error.message());
            assert_eq!(actual, (kind.to_string(), message), "{line}");
            return;
        }
        (["!", ..], Ok(_)) => panic!("no error in {line}"),
        // Some arguments must fit a C `long`, which has 32 bits on Windows.
        (_, Err(error)) if cfg!(windows) && line.starts_with("RandomState") => {
            let message = error.message();
            let is_too_large =
                message == "lam value too large" || message.contains(" is out of bounds for long,");
            assert!(is_too_large, "{message} in {line}");
            return;
        }
        (_, Err(error)) => panic!("{error} in {line}"),
        (_, Ok(drawn)) => drawn,
    };
    let [kind, hash, first] = expected else {
        panic!("malformed line {line}")
    };
    let tolerance = match line {
        // With such a mean, nearly equal numbers are subtracted.
        _ if line.contains(" wald 100000.0,0.1 ") => 1e-3,
        _ => 1e-9,
    };
    assert!(
        drawn.starts_with(first, tolerance),
        "wrong values in {line}\n{drawn:.17?}"
    );
    if *kind == "exact" || same_libm {
        let words = drawn.words().into_iter().chain(tail.iter().copied());
        assert_eq!(digest(words), *hash, "{line}");
    }
}

/// Whether the elementary functions agree bit by bit with those that NumPy used
/// for the fixtures: the function `math_library` of `generate.py`.
pub fn same_math_library() -> bool {
    let expected = include_str!("../data/distributions.txt").lines().next();
    let mut words = Vec::new();
    for i in 1..1000 {
        let (x, u) = (i as f64 / 64.0, i as f64 / 1000.0);
        let y = [
            (-x).exp(),
            x.ln(),
            (-u).ln_1p(),
            x.exp_m1(),
            x.sin(),
            x.cos(),
            x.tan(),
            u.acos(),
            x.powf(0.3),
            u.powf(7.7),
            std::hint::black_box(2.0f64).powf(x),
        ];
        words.extend(y.map(f64::to_bits));
    }
    for i in 1..1000 {
        let (x, u) = (i as f32 / 64.0, (i as f64 / 1000.0) as f32);
        let y = [
            (-x).exp(),
            x.ln(),
            (-u).ln_1p(),
            x.exp_m1(),
            x.sin(),
            x.cos(),
            x.tan(),
            u.acos(),
            x.powf(0.3),
            u.powf(7.7),
            std::hint::black_box(2.0f32).powf(x),
        ];
        words.extend(y.map(|y| u64::from(y.to_bits())));
    }
    let same = expected == Some(&format!("libm {}", digest(words)));
    if !same {
        eprintln!("another math library: comparing with a tolerance");
    }
    same
}
