//! Seeding and bit generators against real NumPy (`tools/golden/gen_bitgen.py`).

use std::collections::HashSet;
use std::fmt::Debug;
use std::sync::Arc;

use rustynumpy_core::dtype::{ByteOrder, DateTimeMeta, DateTimeUnit};
use rustynumpy_core::{DType, Error, ErrorKind, NdArray, Result};
use rustynumpy_random::BitSource;
use rustynumpy_random::bitgen::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

/// Seed values as the generator script encodes them.
fn seed_value(v: &Value) -> SeedValue {
    match v {
        Value::Array(items) => items.iter().map(seed_value).collect(),
        Value::Object(o) => o["str"].as_str().unwrap().into(),
        _ => int(v).into(),
    }
}

fn int(v: &Value) -> BigInt {
    match v {
        Value::String(s) => s.parse().unwrap(),
        v => v.as_i64().unwrap().into(),
    }
}

fn words<const N: usize>(v: &Value) -> [u64; N] {
    let items: Vec<u64> =
        v.as_array().unwrap().iter().map(|x| u64::try_from(int(x)).unwrap()).collect();
    items.try_into().unwrap()
}

/// Checks a result against a recorded value or a recorded exception.
fn compare<T: Debug + PartialEq>(
    c: &mut Checker,
    what: impl Fn() -> String,
    got: Result<T>,
    expected: &Value,
    decode: impl FnOnce(&Value) -> T,
) {
    match (got, expected.get("error")) {
        (Ok(got), None) => {
            let expected = decode(expected);
            c.check(got == expected, || format!("{}: got {got:?}, not {expected:?}", what()));
        }
        (Err(e), Some(name)) => {
            let (kind, message) = (name.as_str().unwrap(), expected["message"].as_str().unwrap());
            c.check(e.kind().python_name() == kind && e.message() == message, || {
                format!("{}: got {e:?}, not {kind}: {message}", what())
            });
        }
        (got, _) => c.check(false, || format!("{}: got {got:?}, not {expected}", what())),
    }
}

fn brief(v: &Value) -> String {
    v.to_string().chars().take(160).collect()
}

fn opts(record: &Value) -> SeedSequenceOpts {
    let mut opts = SeedSequenceOpts::default();
    if let Some(key) = record.get("spawn_key") {
        opts.spawn_key = key.as_array().unwrap().iter().map(seed_value).collect();
    }
    if let Some(n) = record.get("pool_size") {
        opts.pool_size = n.as_u64().unwrap() as usize;
    }
    if let Some(n) = record.get("n_children_spawned") {
        opts.n_children_spawned = n.as_u64().unwrap() as u32;
    }
    opts
}

fn array(record: &Value) -> NdArray {
    let shape: Vec<usize> =
        record["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
    let data = &record["data"];
    macro_rules! decode {
        ($($code:literal => $t:ty),*) => {
            match record["dtype"].as_str().unwrap() {
                $($code => NdArray::from_shape_vec(shape, raw::vec::<$t>(data)).unwrap(),)*
                other => panic!("unknown dtype {other}"),
            }
        };
    }
    decode!("i1" => i8, "u1" => u8, "i2" => i16, "u2" => u16, "i4" => i32, "u4" => u32,
            "i8" => i64, "u8" => u64, "f2" => rustynumpy_core::f16, "f4" => f32, "f8" => f64,
            "c8" => rustynumpy_core::c64, "c16" => rustynumpy_core::c128, "b1" => bool)
}

#[test]
fn seeding() {
    let mut c = Checker::new("seeding");
    let mut kinds = HashSet::new();
    for record in golden_records!("bitgen_seeding") {
        let kind = record["kind"].as_str().unwrap();
        kinds.insert(kind.to_owned());
        let what = || brief(&record);
        let result = &record["result"];
        match kind {
            "sequence" => {
                let sequence =
                    SeedSequence::with_opts(Some(seed_value(&record["entropy"])), &opts(&record));
                if let Ok(s) = &sequence {
                    c.check(SeedSequence::from_state(&s.state()).unwrap().pool() == s.pool(), what);
                    c.check(s.clone().state() == s.state(), what);
                }
                let got = sequence.map(|s| (s.to_string(), s.pool().to_vec(), s));
                let got = got.map(|(repr, pool, s)| {
                    for (n, words) in result["u4"].as_object().unwrap() {
                        let got = s.generate_state_u32(n.parse().unwrap()).unwrap();
                        c.check(got == raw::vec::<u32>(words), || format!("{}: u4", what()));
                    }
                    for (n, words) in result["u8"].as_object().unwrap() {
                        let got = s.generate_state_u64(n.parse().unwrap()).unwrap();
                        c.check(got == raw::vec::<u64>(words), || format!("{}: u8", what()));
                    }
                    (repr, pool)
                });
                compare(&mut c, what, got, result, |v| {
                    (v["repr"].as_str().unwrap().to_owned(), raw::vec(&v["pool"]))
                });
            }
            "coerce" => {
                let got = coerce_to_uint32_array(&seed_value(&record["value"]));
                compare(&mut c, what, got, result, raw::vec);
            }
            "tree" => {
                let opts =
                    SeedSequenceOpts { pool_size: 5, n_children_spawned: 2, ..Default::default() };
                let root = SeedSequence::with_opts(Some(seed_value(&record["entropy"])), &opts);
                let mut nodes = vec![root.unwrap()];
                for step in record["steps"].as_array().unwrap() {
                    let node = step[0].as_u64().unwrap() as usize;
                    let children = nodes[node].spawn(step[1].as_i64().unwrap() as isize).unwrap();
                    let expected = step[2].as_array().unwrap();
                    c.check(children.len() == expected.len(), what);
                    for (child, expected) in children.iter().zip(expected) {
                        let key = SeedValue::Seq(child.spawn_key().to_vec());
                        c.check(key == seed_value(&expected[0]), what);
                        let state = child.generate_state_u32(5).unwrap();
                        c.check(state == raw::vec::<u32>(&expected[1]), what);
                    }
                    nodes.extend(children);
                }
                let counts: Vec<_> = nodes.iter().map(|n| n.n_children_spawned()).collect();
                c.check(serde_eq(&counts, &record["counts"]), what);
            }
            "count" => {
                let n_children_spawned = record["start"].as_u64().unwrap() as u32;
                let opts = SeedSequenceOpts { n_children_spawned, ..Default::default() };
                let s = SeedSequence::with_opts(Some(1.into()), &opts).unwrap();
                let got = s.spawn(record["n"].as_i64().unwrap() as isize);
                let got = got.map(|children| {
                    children.iter().map(|c| SeedValue::Seq(c.spawn_key().to_vec())).collect()
                });
                compare(&mut c, what, got, result, seed_value);
                c.check(s.n_children_spawned() as u64 == record["after"].as_u64().unwrap(), what);
            }
            "state_array" => {
                let dtype = match record["dtype"].as_str().unwrap() {
                    "uint32" => DType::U32,
                    "uint64" => DType::U64,
                    "int32" => DType::I32,
                    "float64" => DType::F64,
                    other => panic!("unknown dtype {other}"),
                };
                let n = record["n"].as_u64().unwrap() as usize;
                let got = SeedSequence::new(5).unwrap().generate_state(n, &dtype);
                let got = got.map(|a| (a.dtype().clone(), a.to_vec::<u64>().unwrap()));
                compare(&mut c, what, got, result, |v| match raw::code(v) {
                    "u4" => (DType::U32, raw::vec::<u32>(v).into_iter().map(u64::from).collect()),
                    _ => (DType::U64, raw::vec(v)),
                });
            }
            "seedless" => {
                let s = SeedlessSeedSequence;
                let spawned = s.spawn(record["n"].as_i64().unwrap() as isize).map(|v| v.len());
                let count = |v: &Value| v.as_u64().unwrap() as usize;
                compare(&mut c, what, spawned, &record["spawn"], count);
                let never = |_: &Value| panic!("seedless sequences have no state");
                let got = s.generate_state_u32(4).map(|_| ());
                compare(&mut c, what, got, &record["state"], never);
                let got = s.generate_state_u64(4).map(|_| ());
                compare(&mut c, what, got, &record["state"], never);
                let generator = PCG64::new(Arc::new(s) as Arc<dyn ISeedSequence>);
                let got = generator.map(|_| ());
                compare(&mut c, what, got, &record["generator"], never);
            }
            "array" => {
                let a = array(&record);
                let got = SeedValue::from_array(&a)
                    .and_then(SeedSequence::new)
                    .and_then(|s| s.generate_state_u32(3));
                compare(&mut c, what, got, &record["sequence"], raw::vec);
                let got = LegacySeed::from_array(&a)
                    .and_then(MT19937::from_legacy_seed)
                    .and_then(|mut m| m.random_raw(3));
                compare(&mut c, what, got, &record["legacy"], raw::vec);
            }
            other => panic!("unknown record {other}"),
        }
    }
    assert_eq!(kinds.len(), 7);
    c.finish();
}

fn serde_eq(got: &[u32], expected: &Value) -> bool {
    let expected = expected.as_array().unwrap();
    got.len() == expected.len()
        && got.iter().zip(expected).all(|(&g, e)| Some(g as u64) == e.as_u64())
}

/// Hash with which the script shortens MT19937 states.
fn fnv(words: &[u32]) -> String {
    words
        .iter()
        .fold(0xCBF29CE484222325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100000001B3))
        .to_string()
}

fn state_matches(state: &BitGeneratorState, expected: &Value) -> bool {
    let u128_of = |name: &str| u128::try_from(int(&expected[name])).unwrap();
    let u64s = |name: &str| raw::vec::<u64>(&expected[name]);
    let half = |has: i32, value: u32| {
        expected["has_uint32"].as_i64() == Some(has as i64)
            && expected["uinteger"].as_u64() == Some(value as u64)
    };
    match state {
        BitGeneratorState::MT19937(s) => {
            let key = expected["key"].as_str().unwrap();
            let same = match key.contains(':') {
                true => raw::vec::<u32>(&expected["key"]) == *s.key,
                false => fnv(&*s.key) == key,
            };
            same && expected["pos"].as_u64() == Some(s.pos as u64)
        }
        BitGeneratorState::PCG64(s) | BitGeneratorState::PCG64DXSM(s) => {
            s.state == u128_of("state") && s.inc == u128_of("inc") && half(s.has_uint32, s.uinteger)
        }
        BitGeneratorState::Philox(s) => {
            u64s("counter") == s.counter
                && u64s("key") == s.key
                && u64s("buffer") == s.buffer
                && expected["buffer_pos"].as_u64() == Some(s.buffer_pos as u64)
                && half(s.has_uint32, s.uinteger)
        }
        BitGeneratorState::SFC64(s) => u64s("state") == s.state && half(s.has_uint32, s.uinteger),
        other => panic!("unknown state {other:?}"),
    }
}

/// Overwrite the fields named in `fields`.
fn edited(state: BitGeneratorState, fields: &Value) -> Result<BitGeneratorState> {
    let mut state = state;
    for (name, v) in fields.as_object().unwrap() {
        let (mut has, mut value) = (None, None);
        match (&mut state, &name[..]) {
            (_, "has_uint32") => has = Some(v.as_i64().unwrap() as i32),
            (_, "uinteger") => value = Some(v.as_u64().unwrap() as u32),
            (BitGeneratorState::MT19937(s), "pos") => {
                *s = Mt19937State::new(&*s.key, isize::try_from(int(v)).unwrap())?;
            }
            (BitGeneratorState::PCG64(s) | BitGeneratorState::PCG64DXSM(s), "state") => {
                s.state = u128::try_from(int(v)).unwrap();
            }
            (BitGeneratorState::PCG64(s) | BitGeneratorState::PCG64DXSM(s), "inc") => {
                s.inc = u128::try_from(int(v)).unwrap();
            }
            (BitGeneratorState::Philox(s), "counter") => s.counter = words(v),
            (BitGeneratorState::Philox(s), "key") => s.key = words(v),
            (BitGeneratorState::Philox(s), "buffer") => s.buffer = words(v),
            (BitGeneratorState::Philox(s), "buffer_pos") => {
                s.buffer_pos = v.as_u64().unwrap() as usize;
            }
            (BitGeneratorState::SFC64(s), "state") => s.state = words(v),
            (_, other) => panic!("unknown field {other}"),
        }
        let (has_uint32, uinteger) = match &mut state {
            BitGeneratorState::PCG64(s) | BitGeneratorState::PCG64DXSM(s) => {
                (&mut s.has_uint32, &mut s.uinteger)
            }
            BitGeneratorState::Philox(s) => (&mut s.has_uint32, &mut s.uinteger),
            BitGeneratorState::SFC64(s) => (&mut s.has_uint32, &mut s.uinteger),
            _ => continue,
        };
        *has_uint32 = has.unwrap_or(*has_uint32);
        *uinteger = value.unwrap_or(*uinteger);
    }
    Ok(state)
}

/// Runs one recorded operation and checks its outcome.
fn replay(
    c: &mut Checker,
    g: &mut Box<dyn BitGenerator>,
    op: &Value,
    expected: &Value,
    what: &dyn Fn() -> String,
) {
    let count = || op[1].as_u64().unwrap() as usize;
    let done = |v: &Value| assert!(v.is_null(), "{v}");
    match op[0].as_str().unwrap() {
        "raw" => {
            // One at a time and in bulk.
            let mut single = g.clone();
            let singles: Vec<u64> = (0..count()).map(|_| single.next_raw()).collect();
            let bulk = g.random_raw(count()).unwrap();
            c.check(singles == bulk && single.state() == g.state(), what);
            c.check(bulk == raw::vec::<u64>(expected), what);
        }
        "u64" => {
            let got: Vec<u64> = (0..count()).map(|_| g.next_u64()).collect();
            c.check(got == raw::vec::<u64>(expected), what);
        }
        "u32" => {
            let got: Vec<u32> = (0..count()).map(|_| g.next_u32()).collect();
            c.check(got == raw::vec::<u32>(expected), what);
        }
        "double" => {
            let got: Vec<u64> = (0..count()).map(|_| g.next_double().to_bits()).collect();
            let expected: Vec<u64> = raw::vec(expected).into_iter().map(f64::to_bits).collect();
            c.check(got == expected, what);
        }
        "state" => {
            let state = g.state();
            c.check(state_matches(&state, expected), || format!("{}: {state:?}", what()));
            // A round trip through another generator of the same kind changes nothing.
            let mut other = bit_generator_by_name(g.name(), 123).unwrap();
            other.next_u32();
            other.set_state(&state).unwrap();
            c.check(other.state() == state && state.bit_generator() == g.name(), what);
            c.check(other.next_double() == g.clone().next_double(), what);
        }
        "jumped" => {
            let got = g.jumped(int(&op[1]));
            if let Ok(next) = &got {
                let sequence = |g: &dyn BitGenerator| {
                    g.seed_seq().unwrap().downcast_ref::<SeedSequence>().unwrap().state()
                };
                if g.seed_seq().is_some() {
                    c.check(sequence(&**g) != sequence(&**next), what);
                }
            }
            compare(c, what, got.map(|next| *g = next), expected, done);
        }
        "advance" => compare(c, what, g.advance(int(&op[1])), expected, done),
        "spawn" => {
            let got = g.spawn(op[1].as_i64().unwrap() as isize).map(|mut children| {
                let n = children.len();
                if let Some(last) = children.pop() {
                    *g = last;
                }
                n
            });
            compare(c, what, got, expected, |v| v.as_u64().unwrap() as usize);
        }
        "legacy" => {
            let seed = match &op[1] {
                Value::Array(items) => LegacySeed::Array(
                    items.iter().map(|v| i64::try_from(int(v)).unwrap()).collect(),
                ),
                v => LegacySeed::Int(int(v)),
            };
            let got = g.downcast_mut::<MT19937>().unwrap().legacy_seeding(seed);
            compare(c, what, got, expected, done);
        }
        "set" => {
            let got = edited(g.state(), &op[1]).and_then(|s| g.set_state(&s));
            compare(c, what, got, expected, done);
        }
        "foreign" => {
            let other = bit_generator_by_name(op[1].as_str().unwrap(), 1).unwrap();
            compare(c, what, g.set_state(&other.state()), expected, done);
        }
        other => panic!("unknown operation {other}"),
    }
}

fn wide(v: &Value) -> Option<WideInt> {
    match v {
        Value::Null => None,
        Value::Array(items) => {
            let items: Vec<u64> = items.iter().map(|x| u64::try_from(int(x)).unwrap()).collect();
            Some(items.into())
        }
        v => Some(int(v).into()),
    }
}

#[test]
fn streams() {
    let mut c = Checker::new("streams");
    let mut kinds = HashSet::new();
    for record in golden_records!("bitgen_streams") {
        let kind = record["kind"].as_str().unwrap();
        kinds.insert(kind.to_owned());
        let name = record.get("generator").map(|v| v.as_str().unwrap()).unwrap_or("");
        let what = || brief(&record);
        match kind {
            "testset" => {
                let mut g = bit_generator_by_name(name, int(&record["seed"])).unwrap();
                let expected: Vec<u64> = match raw::code(&record["raw"]) {
                    "u4" => raw::vec::<u32>(&record["raw"]).into_iter().map(u64::from).collect(),
                    _ => raw::vec(&record["raw"]),
                };
                c.check(g.random_raw(1000).unwrap() == expected, what);
            }
            "run" => {
                let seed = &record["seed"];
                let seed: Seed = match seed.get("entropy") {
                    Some(entropy) => {
                        SeedSequence::with_opts(Some(seed_value(entropy)), &opts(seed))
                            .unwrap()
                            .into()
                    }
                    None => seed_value(seed).into(),
                };
                let mut g = bit_generator_by_name(name, seed).unwrap();
                let ops = record["ops"].as_array().unwrap();
                let results = record["results"].as_array().unwrap();
                assert_eq!(ops.len(), results.len());
                for (i, (op, expected)) in ops.iter().zip(results).enumerate() {
                    let what =
                        || format!("{name} seed {} step {i} {}", brief(&record["seed"]), brief(op));
                    replay(&mut c, &mut g, op, expected, &what);
                }
            }
            "bad_seed" => {
                let got = bit_generator_by_name(name, seed_value(&record["seed"])).map(|_| ());
                compare(&mut c, what, got, &record["result"], |_| ());
            }
            "philox" => {
                let opts = PhiloxOpts {
                    seed: match &record["seed"] {
                        Value::Null => Seed::Os,
                        v => seed_value(v).into(),
                    },
                    counter: wide(&record["counter"]),
                    key: wide(&record["key"]),
                };
                let result = &record["result"];
                match Philox::with_opts(&opts) {
                    Ok(mut p) if result.get("error").is_none() => {
                        let seeded = Some(p.seed_seq().is_some());
                        c.check(seeded == result["seeded"].as_bool(), what);
                        c.check(state_matches(&p.state(), &result["state"]), what);
                        c.check(p.random_raw(6).unwrap() == raw::vec::<u64>(&result["raw"]), what);
                        let count = |v: &Value| v.as_u64().unwrap() as usize;
                        let spawned = p.spawn(1).map(|v| v.len());
                        compare(&mut c, what, spawned, &result["spawn"], count);
                        let spawned = p.spawn(-1).map(|v| v.len());
                        compare(&mut c, what, spawned, &result["spawn_negative"], count);
                    }
                    got => compare(&mut c, what, got.map(|_| ()), result, |_| ()),
                }
            }
            "benchmark" => {
                let mut g = PCG64::new(1).unwrap();
                compare(&mut c, what, g.benchmark(1, "int32"), &record["result"], |_| ());
                let mut same = g.clone();
                g.benchmark(3, "uint64").unwrap();
                g.benchmark(2, "double").unwrap();
                same.random_raw(5).unwrap();
                c.check(g.state() == same.state(), what);
            }
            "by_name" => {
                let got = bit_generator_by_name("foo", 1).map(|_| ());
                compare(&mut c, what, got, &record["result"], |_| ());
            }
            other => panic!("unknown record {other}"),
        }
    }
    assert_eq!(kinds.len(), 6);
    c.finish();
}

fn all(seed: u64) -> Vec<Box<dyn BitGenerator>> {
    ["MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"]
        .map(|name| bit_generator_by_name(name, seed).unwrap())
        .into()
}

#[test]
fn seed_arguments_convert() {
    let expected = PCG64::new(5).unwrap().state();
    let same = [
        PCG64::new(5u8),
        PCG64::new(5i128),
        PCG64::new(BigUint::from(5u8)),
        PCG64::new(Some(SeedValue::from(5))),
        PCG64::new([5]),
        PCG64::new(vec![5u64]),
        PCG64::new(&[5u32][..]),
        PCG64::new(["5"]),
        PCG64::new(SeedSequence::new(5).unwrap()),
        PCG64::new(Arc::new(SeedSequence::new(5).unwrap())),
    ];
    for g in same {
        assert_eq!(g.unwrap().state(), expected);
    }
    let range: SeedValue = (0..10).collect();
    assert_eq!(coerce_to_uint32_array(&range).unwrap(), (0..10).collect::<Vec<u32>>());
}

#[test]
fn unseeded_generators_differ() {
    let mut seen = HashSet::new();
    for _ in 0..20 {
        for g in [PCG64::new(None).unwrap(), PCG64::new(()).unwrap()] {
            assert!(seen.insert(g.state()));
        }
        assert!(seen.insert(MT19937::from_legacy_seed(()).unwrap().state()));
        assert!(seen.insert(Philox::new(Seed::Os).unwrap().state()));
    }
    // The whole pool is filled with entropy, which is kept for reproduction.
    let opts = SeedSequenceOpts { pool_size: 64, ..Default::default() };
    let s = SeedSequence::with_opts(None, &opts).unwrap();
    let words = coerce_to_uint32_array(s.entropy()).unwrap();
    let ones: u32 = words.iter().map(|w| w.count_ones()).sum();
    assert!((900..1150).contains(&ones), "{ones} of 2048 bits are set");
    let again = SeedSequence::with_opts(Some(s.entropy().clone()), &opts).unwrap();
    assert_eq!(again.pool(), s.pool());
}

#[test]
fn operating_system_entropy_fills_every_byte() {
    for len in [0, 1, 255, 256, 257, 100_000] {
        let mut seen = vec![0u8; len];
        for _ in 0..8 {
            let mut buf = vec![0u8; len];
            fill_os_random(&mut buf).unwrap();
            seen.iter_mut().zip(&buf).for_each(|(s, b)| *s |= b);
        }
        // Each byte stays zero with probability 2^-64.
        assert!(seen.iter().all(|&b| b != 0));
    }
}

#[test]
fn legacy_reseeding_from_the_system_keeps_the_position() {
    let mut m = MT19937::new(1).unwrap();
    m.random_raw(10).unwrap();
    let BitGeneratorState::MT19937(before) = m.state() else { panic!() };
    m.legacy_seeding(LegacySeed::Os).unwrap();
    let BitGeneratorState::MT19937(after) = m.state() else { panic!() };
    assert_eq!((before.pos, after.pos), (9, 9));
    assert_ne!(before.key, after.key);
    assert_eq!(after.key[0], 0x8000_0000);
    assert!(m.seed_seq().is_none());
}

#[test]
fn failed_legacy_seeding_changes_nothing() {
    let mut m = MT19937::new(1).unwrap();
    let before = m.state();
    for seed in [LegacySeed::Int((-1).into()), vec![].into(), [1, 1 << 32].into()] {
        assert_eq!(m.legacy_seeding(seed).unwrap_err().kind(), ErrorKind::Value);
        assert_eq!(m.state(), before);
        assert!(m.seed_seq().is_some());
    }
}

/// NumPy accepts these positions and then reads outside of its state.
#[test]
fn impossible_positions_are_rejected() {
    let mut m = MT19937::new(1).unwrap();
    let BitGeneratorState::MT19937(mut state) = m.state() else { panic!() };
    for pos in [-1, 625, isize::MAX, isize::MIN] {
        assert_eq!(Mt19937State::new(&*state.key, pos).unwrap_err().kind(), ErrorKind::Value);
    }
    for pos in [625, usize::MAX] {
        state.pos = pos;
        assert_error(
            m.set_state(&BitGeneratorState::MT19937(state.clone())),
            ErrorKind::Value,
            &format!("state position must be between 0 and 624, not {pos}"),
        );
    }
    let e = Mt19937State::new(&[0, 1, 2, 3, 4], 3).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Index);
    assert_eq!(e.message(), "index 5 is out of bounds for axis 0 with size 5");
}

#[test]
fn philox_key_and_counter_reproduce_a_generator() {
    let mut p = Philox::new(0xdeadbeafu32).unwrap();
    p.random_raw(8).unwrap();
    let BitGeneratorState::Philox(state) = p.state() else { panic!() };
    let mut keyed = Philox::from_key_and_counter(state.key, state.counter).unwrap();
    assert_eq!(keyed.random_raw(20).unwrap(), p.random_raw(20).unwrap());
}

#[test]
fn clones_and_children_share_the_seed_sequence() {
    let s = Arc::new(SeedSequence::new(9).unwrap());
    let g = PCG64::new(s.clone()).unwrap();
    let copy = g.clone();
    let boxed: Box<dyn BitGenerator> = Box::new(g.clone());
    let keys = |g: &dyn BitGenerator| {
        let s = g.seed_seq().unwrap().downcast_ref::<SeedSequence>().unwrap();
        s.spawn_key().to_vec()
    };
    assert_eq!(keys(&g.spawn(2).unwrap()[1]), [1.into()]);
    assert_eq!(keys(&copy.spawn(1).unwrap()[0]), [2.into()]);
    assert_eq!(keys(&*boxed.spawn(1).unwrap()[0]), [3.into()]);
    assert_eq!(s.n_children_spawned(), 4);
    assert_eq!(s.spawn(1).unwrap()[0].spawn_key(), [4.into()]);
    // Cloning the sequence itself separates the counters.
    let apart = (*s).clone();
    apart.spawn(3).unwrap();
    assert_eq!((s.n_children_spawned(), apart.n_children_spawned()), (5, 8));
}

#[test]
fn concurrent_spawning_never_repeats_a_key() {
    let s = SeedSequence::new(1).unwrap();
    let keys: Vec<SeedValue> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| (0..50).flat_map(|_| s.spawn(3).unwrap()).collect::<Vec<_>>()))
            .collect();
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .map(|c| c.spawn_key()[0].clone())
            .collect()
    });
    assert_eq!(keys.len(), 600);
    assert_eq!(keys.iter().collect::<HashSet<_>>().len(), 600);
}

/// The end of the counter, where NumPy loops forever.
#[test]
fn spawning_too_many_children_fails() {
    let opts = SeedSequenceOpts { n_children_spawned: u32::MAX - 1, ..Default::default() };
    let s = SeedSequence::with_opts(Some(1.into()), &opts).unwrap();
    for n in [2, isize::MAX] {
        let e = s.spawn(n).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Overflow);
        assert_eq!(e.message(), "value too large to convert to uint32_t");
    }
    assert_eq!(s.spawn(1).unwrap()[0].spawn_key(), [(u32::MAX - 1).into()]);
}

#[derive(Debug)]
struct ZeroSeed;
impl ISeedSequence for ZeroSeed {
    fn generate_state_u32(&self, n_words: usize) -> Result<Vec<u32>> {
        Ok(vec![0; n_words])
    }
    fn generate_state_u64(&self, n_words: usize) -> Result<Vec<u64>> {
        Ok(vec![0; n_words])
    }
}

#[test]
fn foreign_seed_sequences_work_but_need_not_spawn() {
    let check = |e: Error| {
        assert_eq!(e.kind(), ErrorKind::Type);
        assert_eq!(e.message(), "The underlying SeedSequence does not implement spawning.");
    };
    let zero: Arc<dyn ISeedSequence> = Arc::new(ZeroSeed);
    let g = SFC64::new(zero.clone()).unwrap();
    check(g.spawn(5).unwrap_err());
    let mut g: Box<dyn BitGenerator> = Box::new(MT19937::new(zero).unwrap());
    check(g.spawn(5).unwrap_err());
    assert_eq!(g.spawn(-1).unwrap_err().message(), "n_children must be non-negative");
    g.set_seed_seq(None);
    check(g.spawn(5).unwrap_err());
    g.set_seed_seq(Some(Arc::new(SeedSequence::new(3).unwrap())));
    assert_eq!(g.spawn(5).unwrap().len(), 5);
}

#[test]
fn inherent_methods_agree_with_the_trait() {
    macro_rules! check {
        ($($t:ident),*) => {$(
            let mut g = $t::new(17).unwrap();
            g.next_u32();
            let mut boxed: Box<dyn BitGenerator> = Box::new(g.clone());
            assert!(boxed.downcast_ref::<$t>().is_some());
            assert_eq!(g.jumped(3).unwrap().state(), boxed.jumped(3.into()).unwrap().state());
            g.advance(-7i64).unwrap();
            boxed.advance((-7).into()).unwrap();
            assert_eq!(g.state(), boxed.state());
        )*};
    }
    check!(PCG64, PCG64DXSM, Philox);
    let m = MT19937::new(17).unwrap();
    let boxed: Box<dyn BitGenerator> = Box::new(m.clone());
    assert!(boxed.downcast_ref::<PCG64>().is_none());
    assert_eq!(m.jumped(1).unwrap().state(), boxed.jumped(1.into()).unwrap().state());
}

#[test]
fn boxed_generators_are_bit_sources() {
    fn draw<S: BitSource>(mut s: S) -> (u64, u32, f64, u64) {
        (s.next_u64(), s.next_u32(), s.next_double(), s.next_raw())
    }
    for g in all(4) {
        let direct = match g.name() {
            "MT19937" => draw(MT19937::new(4).unwrap()),
            "PCG64" => draw(PCG64::new(4).unwrap()),
            "PCG64DXSM" => draw(PCG64DXSM::new(4).unwrap()),
            "Philox" => draw(Philox::new(4).unwrap()),
            _ => draw(SFC64::new(4).unwrap()),
        };
        assert_eq!(draw(g), direct);
    }
}

/// Returns the words 0, 1, 2, ... and `extra` more (or fewer) than it was asked for.
#[derive(Debug)]
struct Counting {
    extra: isize,
}
impl ISeedSequence for Counting {
    fn generate_state_u32(&self, n_words: usize) -> Result<Vec<u32>> {
        Ok((0..n_words.checked_add_signed(self.extra).unwrap() as u32).collect())
    }
    fn generate_state_u64(&self, n_words: usize) -> Result<Vec<u64>> {
        Ok((0..n_words.checked_add_signed(self.extra).unwrap() as u64).collect())
    }
}

/// Expected values from NumPy, given a Python class that does the same.
#[test]
fn foreign_seed_sequences_may_return_another_number_of_words() {
    let expected = [
        ("MT19937", [172365438, 2568598530], 623),
        ("PCG64", [14733510835414097549, 10449015111193111144], 3),
        ("PCG64DXSM", [1085518373542121420, 11874758038401892483], 3),
        ("Philox", [15003734204198539638, 13859618513508960101], 1),
        ("SFC64", [941097903540532502, 8069299623175644837], 2),
    ];
    for (name, outputs, short) in expected {
        for extra in [0, 3] {
            let mut g = bit_generator_by_name(name, Arc::new(Counting { extra })).unwrap();
            assert_eq!(g.random_raw(2).unwrap(), outputs, "{name}");
        }
        // NumPy reads outside of the array for some of the generators.
        let e = bit_generator_by_name(name, Arc::new(Counting { extra: -1 })).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Index);
        let message = format!("index {short} is out of bounds for axis 0 with size {short}");
        assert_eq!(e.message(), message, "{name}");
    }
}

fn assert_error<T: Debug>(got: Result<T>, kind: ErrorKind, message: &str) {
    let e = got.unwrap_err();
    assert_eq!((e.kind(), &*e.message()), (kind, message));
}

#[test]
fn impossible_sizes_are_errors() {
    let too_big = "array is too big; `arr.size * arr.dtype.itemsize` is larger than the \
                   maximum possible size.";
    for mut g in all(1) {
        let before = g.state();
        assert_error(g.random_raw(1 << 63), ErrorKind::Value, "Maximum allowed dimension exceeded");
        assert_error(g.random_raw(1 << 60), ErrorKind::Value, too_big);
        assert_error(
            g.random_raw((1 << 60) - 1),
            ErrorKind::Memory,
            "Unable to allocate 8.00 EiB for an array with shape (1152921504606846975,) and \
             data type uint64",
        );
        assert_eq!(g.state(), before);

        for n in [1 << 31, isize::MAX, -(1 << 31) - 1] {
            assert_error(g.spawn(n), ErrorKind::Overflow, "value too large to convert to int");
        }
        assert_error(g.spawn(-(1 << 31)), ErrorKind::Value, "n_children must be non-negative");
    }
    assert_error(
        Philox::from_key_and_counter(1, 0).unwrap().spawn(1 << 31),
        ErrorKind::Overflow,
        "value too large to convert to int",
    );
    assert_error(SeedlessSeedSequence.spawn(1 << 62), ErrorKind::Memory, "");

    let s = SeedSequence::new(1).unwrap();
    for (n, message) in [(1 << 62, "Maximum allowed dimension exceeded"), (1 << 60, too_big)] {
        assert_error(s.generate_state_u64(n), ErrorKind::Value, message);
    }
    let opts = SeedSequenceOpts { pool_size: 1 << 61, ..Default::default() };
    assert_error(SeedSequence::with_opts(Some(1.into()), &opts), ErrorKind::Value, too_big);
}

/// The memory of `words` as an array of `n` elements of another type.
fn reinterpret(words: Vec<u32>, dtype: DType, shape: &[usize]) -> NdArray {
    let bytes = words.len() * 4;
    let a = NdArray::from_vec(words);
    assert_eq!(shape.iter().product::<usize>() * dtype.itemsize(), bytes);
    let mut stride = dtype.itemsize() as isize;
    let mut strides: Vec<isize> = Vec::new();
    for &n in shape.iter().rev() {
        strides.insert(0, stride);
        stride *= n as isize;
    }
    // SAFETY: the elements cover exactly the memory of `a` and have no references.
    unsafe {
        a.view_raw(
            a.data_ptr(),
            dtype,
            shape.iter().copied().collect(),
            strides.into_iter().collect(),
        )
    }
}

/// Expected values from `np.random.SeedSequence(array).pool`.
#[test]
fn seeds_from_arrays_of_other_types() {
    let pool = |a: &NdArray| {
        SeedValue::from_array(a).and_then(SeedSequence::new).map(|s| s.pool().to_vec())
    };
    let nested = "SeedSequence does not accept nested sequences.";

    let text = |items: [&str; 3]| -> Vec<u32> {
        items.iter().flat_map(|s| s.chars().map(u32::from).chain([0; 4]).take(4)).collect()
    };
    let swap = |words: Vec<u32>| words.into_iter().map(u32::swap_bytes).collect::<Vec<_>>();
    let native = DType::str_(4);
    let swapped = native.with_byteorder(ByteOrder::Swapped);
    let good = text(["1", "0x10", "12 "]);
    let bad = text(["7", "", "x"]);
    for (good, bad, dtype) in
        [(good.clone(), bad.clone(), native), (swap(good), swap(bad), swapped)]
    {
        let good = reinterpret(good, dtype.clone(), &[3]);
        assert_eq!(pool(&good).unwrap(), [1371962122, 1419463856, 3596318530, 1027911543]);
        let bad = reinterpret(bad, dtype, &[3]);
        assert_error(pool(&bad), ErrorKind::Value, "unrecognized seed string");
    }

    let swapped = DType::U32.with_byteorder(ByteOrder::Swapped);
    let a = reinterpret(vec![1, 2], swapped.clone(), &[1, 2]);
    assert_error(pool(&a), ErrorKind::Type, nested);
    let a = reinterpret(vec![5], swapped, &[]);
    assert_error(pool(&a), ErrorKind::Type, "len() of unsized object");
    for dtype in [DType::bytes(4), DType::void(4)] {
        assert_error(pool(&reinterpret(vec![1, 2], dtype, &[2])), ErrorKind::Type, nested);
    }
    let dates = DType::datetime(DateTimeMeta::new(DateTimeUnit::S, 1));
    assert_error(
        pool(&reinterpret(vec![1, 2], dates, &[1])),
        ErrorKind::Type,
        "object of type 'numpy.datetime64' has no len()",
    );

    let legacy = |a: &NdArray| LegacySeed::from_array(a);
    for shape in [&[1][..], &[2]] {
        let a = reinterpret(vec![1; shape[0]], DType::bytes(4), shape);
        assert_eq!(legacy(&a).unwrap_err().kind(), ErrorKind::Type);
    }
    let swapped = DType::U64.with_byteorder(ByteOrder::Swapped);
    assert_error(
        legacy(&reinterpret(vec![1; 4], swapped, &[2])),
        ErrorKind::Type,
        "Cannot cast array data from dtype('>u8') to dtype('int64') according to the rule 'safe'",
    );
}
