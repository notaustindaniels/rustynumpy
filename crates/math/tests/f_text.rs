//! Dragon4 against `np._core.multiarray.dragon4_positional` and `dragon4_scientific`
//! (records from `tools/golden/gen_dragon4.py`).

use rustynumpy_math::dragon4::{
    CutoffMode, DigitMode, Float, Options, TooLarge, TrimMode, digits, positional, scientific,
    try_positional, try_scientific, write_positional, write_scientific,
};
use rustynumpy_math::f16;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 * 8 {
        if i % 8 == 0 {
            table[i / 8] = i as u32 / 8;
        }
        let crc: u32 = table[i / 8];
        table[i / 8] = crc >> 1 ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        i += 1;
    }
    table
};

/// zlib's CRC-32.
fn crc32(bytes: &[u8]) -> u64 {
    let step = |crc: u32, &b: &u8| crc >> 8 ^ CRC_TABLE[(crc as u8 ^ b) as usize];
    !bytes.iter().fold(!0, step) as u64
}

/// Keyword arguments of the NumPy functions; the flag tells which function was called.
fn options(o: &Value) -> (bool, Options) {
    let mut out = Options::default();
    let mut sci = false;
    for (key, v) in o.as_object().unwrap() {
        let int = || v.as_i64().unwrap() as i32;
        match key.as_str() {
            "sci" => sci = int() != 0,
            "unique" if !v.as_bool().unwrap() => out.digit_mode = DigitMode::Exact,
            "unique" => {}
            "fractional" if v.as_bool().unwrap() => out.cutoff_mode = CutoffMode::FractionLength,
            "precision" => out.precision = int(),
            "min_digits" => out.min_digits = int(),
            "sign" => out.sign = v.as_bool().unwrap(),
            "trim" => {
                out.trim = match v.as_str().unwrap() {
                    "k" => TrimMode::None,
                    "0" => TrimMode::LeaveOneZero,
                    "." => TrimMode::Zeros,
                    "-" => TrimMode::DptZeros,
                    t => panic!("unknown trim mode {t}"),
                }
            }
            "pad_left" => out.pad_left = int(),
            "pad_right" => out.pad_right = int(),
            "exp_digits" => out.exp_digits = int(),
            _ => panic!("unknown option {key}"),
        }
    }
    (sci, out)
}

fn numpy<F: Float>(x: F, sci: bool, o: &Options) -> Result<String, TooLarge> {
    if sci { try_scientific(x, o) } else { try_positional(x, o) }
}
fn unlimited<F: Float>(x: F, sci: bool, o: &Options) -> String {
    if sci { scientific(x, o) } else { positional(x, o) }
}

fn replay<F: Float + raw::Raw + std::fmt::Debug>(c: &mut Checker, record: &Value) {
    let (sci, o) = options(&record["o"]);
    let xs: Vec<F> = raw::vec(&record["x"]);
    let results = record["r"].as_array().unwrap();
    assert_eq!(xs.len(), results.len());
    for (x, want) in xs.into_iter().zip(results) {
        let got = numpy(x, sci, &o);
        let ok = match (want, &got) {
            (Value::String(w), Ok(g)) => w == g,
            (Value::Array(w), Ok(g)) => {
                w[0].as_u64() == Some(g.len() as u64) && w[1].as_u64() == Some(crc32(g.as_bytes()))
            }
            (Value::Object(w), Err(e)) => w["error"].as_str() == Some(&e.to_string()),
            _ => false,
        };
        let show = |r: &Result<String, TooLarge>| match r {
            Ok(s) if s.len() > 200 => format!("{} characters", s.len()),
            r => format!("{r:?}"),
        };
        c.check(ok, || format!("{x:?} {}: got {}, want {want}", record["o"], show(&got)));
        // Without the limit nothing changes for results of ordinary size (absurd counts
        // work too, but need gigabytes before trimming).
        if let Ok(g) = got
            && g.len() < 16000
            && o.precision.max(o.min_digits) < i32::MAX
        {
            c.check(unlimited(x, sci, &o) == g, || format!("{x:?} {}: unlimited", record["o"]));
        }
    }
}

#[test]
fn options_and_limits() {
    let mut c = Checker::new("dragon4");
    for record in golden_records!("dragon4") {
        match record["t"].as_str().unwrap() {
            "f2" => replay::<f16>(&mut c, &record),
            "f4" => replay::<f32>(&mut c, &record),
            "f8" => replay::<f64>(&mut c, &record),
            t => panic!("unknown type {t}"),
        }
    }
    c.finish();
}

fn check_digests<F: Float + std::fmt::Debug>(c: &mut Checker, record: &Value, xs: &[F]) {
    let (sci, o) = options(&record["o"]);
    let block = record["block"].as_u64().unwrap() as usize;
    let crcs = record["crc"].as_array().unwrap();
    assert_eq!(xs.len().div_ceil(block), crcs.len());
    for (chunk, want) in xs.chunks(block).zip(crcs) {
        let mut text = String::new();
        for (i, &x) in chunk.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            if sci {
                write_scientific(&mut text, x, &o);
            } else {
                write_positional(&mut text, x, &o);
            }
        }
        c.check(want.as_u64() == Some(crc32(text.as_bytes())), || {
            format!("{} {}: block starting at {:?}", record["set"], record["o"], chunk[0])
        });
    }
}

#[test]
fn digests_of_many_values() {
    let mut c = Checker::new("dragon4_digest");
    let (mut last4, mut last8) = (Vec::<f32>::new(), Vec::<f64>::new());
    for record in golden_records!("dragon4_digest") {
        let double = record["t"] == "f8";
        match record["set"].as_str().unwrap() {
            "all" => {
                let every: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
                check_digests(&mut c, &record, &every);
                continue;
            }
            "bits" if double => last8 = raw::vec(&record["x"]),
            "bits" => last4 = raw::vec(&record["x"]),
            "same" => {}
            "random" => {
                let mut state = 20260u64;
                let random = (0..20000).map(|_| {
                    state =
                        state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    state
                });
                if double {
                    last8 = random.map(f64::from_bits).collect();
                } else {
                    last4 = random.map(|s| f32::from_bits((s >> 32) as u32)).collect();
                }
            }
            s => panic!("unknown set {s}"),
        }
        if double {
            check_digests(&mut c, &record, &last8);
        } else {
            check_digests(&mut c, &record, &last4);
        }
    }
    c.finish();
}

/// Cases of `test_dragon4` in NumPy's `test_scalarprint.py`, whose defaults are those of
/// `np.format_float_positional`.
#[test]
fn numpy_scalarprint_cases() {
    let pos = Options { cutoff_mode: CutoffMode::FractionLength, ..Options::default() };
    let exact = |precision| Options { digit_mode: DigitMode::Exact, precision, ..pos.clone() };
    let total = |o: Options| Options { cutoff_mode: CutoffMode::TotalLength, ..o };

    assert_eq!(positional(1.0f32, &pos), "1.");
    assert_eq!(scientific(-10.234f32, &pos), "-1.0234e+01");
    assert_eq!(positional(10.234f32, &Options { precision: 0, ..pos.clone() }), "10.");
    assert_eq!(scientific(9.8813129168249309e-324, &exact(16)), "9.8813129168249309e-324");
    assert_eq!(scientific(9.9999999999999694e-311, &exact(16)), "9.9999999999999694e-311");
    assert_eq!(positional(std::f32::consts::PI, &exact(25)), "3.1415927410125732421875000");
    assert_eq!(
        positional(std::f64::consts::PI, &exact(50)),
        "3.14159265358979311599796346854418516159057617187500"
    );
    assert_eq!(positional(f32::MAX, &exact(0)), "340282346638528859811704183484516925440.");
    assert_eq!(positional(f32::MAX, &pos), "340282350000000000000000000000000000000.");
    assert_eq!(
        positional(f32::MAX, &Options { min_digits: 4, ..pos.clone() }),
        "340282346638528859811704183484516925440.0000"
    );
    assert_eq!(
        positional(f32::MAX, &total(Options { min_digits: 15, ..pos.clone() })),
        "340282346638529000000000000000000000000."
    );
    // The shortest digits need not be the closest ones (gh-18609).
    let a = -f64::from_bits((1023 - 97) << 52);
    assert_eq!(scientific(a, &pos), "-6.310887241768095e-30");
    assert_eq!(scientific(a, &exact(15)), "-6.310887241768094e-30");
    assert_eq!(scientific(a, &Options { precision: 15, ..pos.clone() }), "-6.310887241768095e-30");
    assert_eq!(
        scientific(a, &Options { min_digits: 16, ..pos.clone() }),
        "-6.3108872417680944e-30"
    );
    assert_eq!(positional(324.0, &total(exact(5))), "324.00");
    let padded = Options { pad_left: 4, pad_right: 4, ..pos.clone() };
    assert_eq!(positional(f16::from_f32(-10.2), &padded), " -10.2   ");
}

/// More digits than NumPy's buffer holds.
#[test]
fn no_limit_on_length() {
    let digits = |s: &str| s.trim_start_matches("0.").trim_end_matches('0').to_owned();
    let o = Options { digit_mode: DigitMode::Exact, precision: 40000, ..Options::default() };
    let third = positional(1.0 / 3.0, &o);
    assert_eq!(third.len(), 40001);
    assert_eq!(digits(&third), "333333333333333314829616256247390992939472198486328125");
    let sci = scientific(1.0 / 3.0, &o);
    assert_eq!(sci.len(), 40006);
    assert!(sci.ends_with("0000e-01"));
    let o = Options { min_digits: 40000, ..Options::default() };
    assert_eq!(positional(0.5, &o).len(), 40002);
    assert_eq!(digits(&positional(0.5, &o)), "5");
    let o = Options { pad_left: 40000, pad_right: 40000, ..Options::default() };
    assert_eq!(positional(0.5, &o).len(), 80001);
    assert_eq!(positional(0.5, &o).trim(), "0.5");
    // Exact digits without a precision: all there are.
    let o = Options { digit_mode: DigitMode::Exact, ..Options::default() };
    assert_eq!(positional(0.1, &o), "0.1000000000000000055511151231257827021181583404541015625");
}

#[test]
fn raw_digits() {
    let mut out = b"x".to_vec();
    let total = |v: f64, n| (v, DigitMode::Exact, CutoffMode::TotalLength, n);
    let fraction = |v: f64, n| (v, DigitMode::Exact, CutoffMode::FractionLength, n);
    let unique = |v: f64| (v, DigitMode::Unique, CutoffMode::TotalLength, -1);
    for ((v, mode, cutoff, precision), text, exponent) in [
        (total(1234.5678, 3), "123", 3),
        (total(0.0996, 2), "10", -1),
        (fraction(0.5, 0), "0", 0),
        (fraction(1.5, 0), "2", 0),
        (fraction(0.96, 1), "1", 0),
        (unique(-5e-324), "5", -324),
        (unique(0.0), "0", 0),
        (unique(f64::MAX), "17976931348623157", 308),
    ] {
        out.truncate(1);
        assert_eq!(digits(v, mode, cutoff, precision, -1, &mut out), Some(exponent), "{v}");
        let got = std::str::from_utf8(&out[1..]).unwrap();
        assert_eq!(got.trim_end_matches('0'), text.trim_end_matches('0'), "{v}");
    }
    out.truncate(1);
    let none = digits(f64::NAN, DigitMode::Unique, CutoffMode::TotalLength, -1, -1, &mut out);
    assert_eq!((none, &out[..]), (None, &b"x"[..]));
}

/// `precision` 0 is no maximum for all digits together. NumPy then writes `min_digits` digits
/// past the end of its buffer; here the limit holds before the text is cut, not only after.
#[test]
fn limit_without_reachable_cutoff() {
    let unlimited = Options { min_digits: i32::MAX - 1, ..Options::default() };
    let zero = Options { precision: 0, ..unlimited.clone() };
    for x in [1.7753004909452593e78, 0.095, 1.0] {
        let text = try_positional(x, &zero).unwrap();
        assert_eq!(text.len(), 16383);
        assert!(text.capacity() < 100_000, "{x}: {}", text.capacity());
        assert_eq!(text, try_positional(x, &unlimited).unwrap(), "{x}");
    }
}
