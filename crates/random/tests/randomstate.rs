//! `numpy.random.RandomState` and the functions of `numpy.random` against real NumPy, and what only
//! exists in Rust.

use std::sync::{Arc, Mutex, PoisonError};

use num_bigint::BigInt;
use rustynumpy_core::args::{Dims, Order};
use rustynumpy_core::error::ErrorKind;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::{DType, NdArray, Result, s};
use rustynumpy_random::bitgen::{BitGenerator, LegacySeed, bit_generator_by_name};
use rustynumpy_random::mtrand::{
    self, CheckValid, ChoiceOpts, IntoLegacySeed, MultivariateNormalOpts, RandintOpts,
    RandomIntegersOpts, SavedState, Size, State,
};
use rustynumpy_random::{
    BitGeneratorState, Generator, MT19937, PCG64, Philox, RandomState, SFC64, SharedBitGenerator,
};
use rustynumpy_testkit::raw::{self, Checker};
use rustynumpy_testkit::{Arg, Case, Outcome, Tol, Value, golden, golden_records, unknown};

fn generator(bits: &str, seed: u64) -> RandomState {
    match bits {
        "MT19937" => RandomState::new(seed),
        _ => RandomState::new(bit_generator_by_name(bits, seed).unwrap()),
    }
    .unwrap()
}

/// The state with the bits of the normal variate, so that NaN is equal to itself.
fn snapshot(rng: &RandomState) -> (BitGeneratorState, i32, u64) {
    let state = dict(rng);
    (state.bit_generator, state.has_gauss, state.gauss.to_bits())
}

fn dict(rng: &RandomState) -> State {
    match rng.get_state(false).unwrap() {
        SavedState::Dict(state) => state,
        other => panic!("{other:?}"),
    }
}

/// `result` with the normal variate that is left over and the next raw value.
fn with_state(result: Value, rng: &RandomState) -> Outcome {
    let State { has_gauss, gauss, .. } = dict(rng);
    let next = rng.bit_generator().lock().next_raw();
    Value::Tuple(vec![result, has_gauss.into(), gauss.into(), next.into()])
}

/// The generator that a case starts with.
fn prepared(case: &Case) -> RandomState {
    let rng = generator(&case.kwarg("bits").str(), case.kwarg("seed").u64());
    if case.kwarg_or("gauss", false, Arg::bool) {
        rng.standard_normal(None).unwrap();
    }
    rng
}

fn size(case: &Case) -> Size {
    let dims = case.opt_kwarg("size").and_then(|size| {
        size.opt(|size| match size.value() {
            Value::Int(_) => Dims::from_slice(&[size.usize()]),
            _ => Dims::from_vec(size.shape()),
        })
    });
    Size::from(dims)
}

macro_rules! on_state {
    ($rng:ident $name:ident $args:tt) => {
        $rng.$name $args
    };
}
/// The function of the module instead of the method. It has its state from `with_global`.
macro_rules! on_module {
    ($rng:ident $name:ident $args:tt) => {{
        let _ = $rng;
        mtrand::$name $args
    }};
}

/// Methods whose arguments are parameters and the size.
macro_rules! variates {
    ($call:ident $rng:ident $case:ident; $($name:ident($($i:literal)*))*) => {
        match $case.op() {
            $(stringify!($name) => {
                let result = $call!($rng $name ($($case.arg($i).operand(),)* size($case)));
                Some(result?)
            })*
            _ => None,
        }
    };
}

macro_rules! dispatcher {
    ($name:ident $call:ident) => {
        fn $name(case: &Case, rng: &RandomState) -> Result<Value> {
            if let Some(result) = variates! {
                $call rng case;
                beta(0 1) exponential(0) standard_exponential() normal(0 1) standard_gamma(0)
                gamma(0 1) f(0 1) noncentral_f(0 1 2) chisquare(0) noncentral_chisquare(0 1)
                standard_cauchy() standard_t(0) vonmises(0 1) pareto(0) weibull(0) power(0)
                laplace(0 1) gumbel(0 1) logistic(0 1) lognormal(0 1) rayleigh(0) wald(0 1)
                triangular(0 1 2) uniform(0 1) poisson(0) zipf(0) geometric(0) logseries(0)
                negative_binomial(0 1) hypergeometric(0 1 2) binomial(0 1) multinomial(0 1)
                dirichlet(0) random_sample() random() standard_normal()
            } {
                return Ok(result.into());
            }
            let p = |i: usize| case.arg(i).operand();
            let size = size(case);
            // The dimensions are arguments of their own.
            let shape = || match case.num_args() {
                0 => Size::from(None),
                n => (0..n).map(|i| case.arg(i).usize()).collect::<Vec<_>>().into(),
            };
            Ok(match case.op() {
                "rand" => $call!(rng rand (shape()))?.into(),
                "randn" => $call!(rng randn (shape()))?.into(),
                // The class has no function of this name in the module.
                "tomaxint" => rng.tomaxint(size)?.into(),
                "randint" => {
                    let high = case.arg(1).opt(Arg::operand);
                    let dtype = case.opt_kwarg("dtype").map(Arg::dtype);
                    match high {
                        Some(high) if dtype.is_none() => {
                            $call!(rng randint (p(0), high, size))?.into()
                        }
                        high => {
                            let opts = RandintOpts { high, size, dtype, ..Default::default() };
                            $call!(rng randint_with (p(0), &opts))?.into()
                        }
                    }
                }
                "random_integers" if case.num_args() == 2 => {
                    $call!(rng random_integers (p(0), p(1), size))?.into()
                }
                "random_integers" => {
                    let opts = RandomIntegersOpts { size, ..Default::default() };
                    $call!(rng random_integers_with (p(0), &opts))?.into()
                }
                "choice" => {
                    let opts = ChoiceOpts {
                        size,
                        replace: case.kwarg_or("replace", true, Arg::bool),
                        p: case.opt_kwarg("p").and_then(Arg::opt_array),
                        ..Default::default()
                    };
                    $call!(rng choice_with (p(0), &opts))?.into()
                }
                "bytes" => Value::bytes($call!(rng bytes (case.arg(0).usize()))?),
                "shuffle" => {
                    $call!(rng shuffle (&case.arg(0).array()))?;
                    Value::None
                }
                "shuffle_slice" => {
                    let mut list: Vec<i64> = (0..case.arg(0).i64()).collect();
                    $call!(rng shuffle_slice (&mut list))?;
                    Value::List(list.into_iter().map(Value::from).collect())
                }
                "permutation" => $call!(rng permutation (p(0)))?.into(),
                "multivariate_normal" => {
                    let check_valid = match case.opt_kwarg("check_valid") {
                        Some(text) => text.str().parse()?,
                        None => CheckValid::default(),
                    };
                    let tol = case.kwarg_or("tol", 1e-8, Arg::f64);
                    let opts =
                        MultivariateNormalOpts { size, check_valid, tol, ..Default::default() };
                    let (mean, cov) = (case.arg(0).array(), case.arg(1).array());
                    $call!(rng multivariate_normal_with (&mean, &cov, &opts))?.into()
                }
                other => return unknown(other),
            })
        }
    };
}
dispatcher!(method on_state);
dispatcher!(function on_module);

/// The tests of functions that use the global state wait for each other.
fn with_global<R>(body: impl FnOnce() -> R) -> R {
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    body()
}

/// Seeds of any type.
enum AnySeed {
    Plain(LegacySeed),
    Array(NdArray),
}

impl IntoLegacySeed for &AnySeed {
    fn into_legacy_seed(self) -> Result<LegacySeed> {
        match self {
            AnySeed::Plain(seed) => Ok(seed.clone()),
            AnySeed::Array(seed) => seed.into_legacy_seed(),
        }
    }
    fn into_seed(self) -> Result<rustynumpy_random::bitgen::Seed> {
        match self {
            AnySeed::Plain(seed) => seed.clone().into_seed(),
            AnySeed::Array(seed) => seed.into_seed(),
        }
    }
}

fn seed(arg: Arg) -> AnySeed {
    match arg.value() {
        Value::Int(seed) => AnySeed::Plain(seed.into()),
        Value::List(_) => {
            let items: Vec<i64> = arg.items().into_iter().map(Arg::i64).collect();
            AnySeed::Plain(items.into())
        }
        // A scalar, which is an integer for NumPy.
        _ if arg.is_numpy_scalar() => AnySeed::Plain(arg.array().item::<i64>().unwrap().into()),
        _ => AnySeed::Array(arg.array()),
    }
}

/// A state in the legacy form without the name.
fn words(state: SavedState) -> Value {
    let SavedState::Tuple((name, key, pos, has_gauss, gauss)) = state else { panic!("{state:?}") };
    assert_eq!(name, "MT19937");
    let key = NdArray::from_vec(key);
    Value::Tuple(vec![key.into(), (pos as i64).into(), has_gauss.into(), gauss.into()])
}

fn flat(first: Value, more: Vec<Value>) -> Value {
    let Value::Tuple(mut items) = first else { panic!() };
    items.extend(more);
    Value::Tuple(items)
}

/// Seeds and states: the same for the methods and the functions of the module.
fn special(case: &Case) -> Option<Result<Outcome>> {
    let run = || -> Result<Outcome> {
        Ok(match case.op() {
            "new" => {
                let rng = RandomState::new(&seed(case.arg(0)))?;
                words(rng.get_state(true)?)
            }
            "seed" => {
                let rng = generator(&case.kwarg_or("bits", "MT19937".into(), Arg::str), 5);
                rng.standard_normal(None)?;
                let before = snapshot(&rng);
                if let Err(error) = rng.seed(&seed(case.arg(0))) {
                    assert_eq!(snapshot(&rng), before, "changed in spite of an error");
                    return Err(error);
                }
                words(rng.get_state(true)?)
            }
            "module_seed" => with_global(|| -> Result<Outcome> {
                let bits = bit_generator_by_name(&case.kwarg("bits").str(), 3)?;
                mtrand::set_bit_generator(bits)?;
                mtrand::standard_normal(None)?;
                mtrand::seed(&seed(case.arg(0)))?;
                Ok((mtrand::standard_normal(3)?, mtrand::random_sample(3)?).into())
            })?,
            "set_state" => {
                let rng = generator(&case.kwarg_or("bits", "MT19937".into(), Arg::str), 5);
                rng.standard_normal(None)?;
                let key = case.arg(1).array().to_vec::<u32>()?;
                let (name, pos) = (case.arg(0).str(), case.arg(2).usize());
                rng.set_state(match case.num_args() {
                    3 => SavedState::from((name, key, pos)),
                    _ => (name, key, pos, case.arg(3).i32(), case.arg(4).f64()).into(),
                })?;
                rng.set_state(rng.get_state(true)?)?;
                rng.set_state(&rng.get_state(false)?)?;
                let state = words(rng.get_state(true)?);
                let more = vec![rng.standard_normal(3)?.into(), rng.random_sample(2)?.into()];
                flat(state, more)
            }
            "get_state" => {
                let bits = case.arg(0).str();
                let rng = generator(&bits, case.arg(1).u64());
                rng.standard_normal(case.arg(2).usize())?;
                let first = Value::from(&bits[..]);
                Value::Tuple(match rng.get_state(case.arg(3).bool())? {
                    SavedState::Dict(State { bit_generator, has_gauss, gauss }) => {
                        assert_eq!(bit_generator, rng.bit_generator().state());
                        vec![first, has_gauss.into(), gauss.into()]
                    }
                    state => vec![first, words(state)],
                })
            }
            "matlib" => with_global(|| -> Result<NdArray> {
                mtrand::set_bit_generator(MT19937::new(0)?)?;
                mtrand::seed(case.kwarg("seed").u64())?;
                let size = match case.arg(1).is_none() {
                    true => Size::from(None),
                    false => case.arg(1).shape().into(),
                };
                match &case.arg(0).str()[..] {
                    "rand" => mtrand::matlib::rand(size),
                    _ => mtrand::matlib::randn(size),
                }
            })?
            .into(),
            other => return unknown(other),
        })
    };
    matches!(case.op(), "new" | "seed" | "module_seed" | "set_state" | "get_state" | "matlib")
        .then(run)
}

fn tolerance(case: &Case) -> Tol {
    match case.op() {
        // The last digits of a singular value decomposition depend on the library.
        "multivariate_normal" => Tol::Close { rtol: 1e-13, atol: 1e-13 },
        _ => Tol::Exact,
    }
}

fn on_method(case: &Case) -> Result<Outcome> {
    if let Some(result) = special(case) {
        return result;
    }
    let rng = prepared(case);
    let before = snapshot(&rng);
    let result = method(case, &rng);
    // NumPy draws the normal variates of `multivariate_normal` before it looks at the matrix.
    if result.is_err() && case.op() != "multivariate_normal" {
        assert_eq!(snapshot(&rng), before, "drawn in spite of an error");
    }
    Ok(with_state(result?, &rng))
}

#[test]
fn methods() {
    golden!("randomstate").tolerance(tolerance).run(on_method);
}

#[test]
#[ignore = "late: needs F-object"]
fn limits_of_any_size() {
    golden!("randomstate_objects").run(on_method);
}

#[test]
fn functions() {
    golden!("randomstate").tolerance(tolerance).run(|case| {
        if let Some(result) = special(case) {
            return result;
        }
        with_global(|| {
            let rng = prepared(case);
            mtrand::set_bit_generator(rng.bit_generator())?;
            mtrand::set_state(rng.get_state(false)?)?;
            let result = function(case, &rng)?;
            // `with_state` reads the variate that is left over from here.
            if case.op() != "tomaxint" {
                rng.set_state(mtrand::get_state(false)?)?;
            }
            Ok(with_state(result, &rng))
        })
    });
}

/// `digest` of the generator script.
fn digest(bits: impl Iterator<Item = u64>) -> String {
    const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
    let (sum, _) = bits.fold((0u64, MULTIPLIER), |(sum, power), b| {
        (sum.wrapping_add(b.wrapping_mul(power)), power.wrapping_mul(MULTIPLIER))
    });
    format!("{sum:016x}")
}

/// The bits of each element, with one representation of NaN.
fn element_bits(a: &NdArray) -> Vec<u64> {
    if a.dtype() == &DType::F64 {
        let bits = |x: f64| if x.is_nan() { f64::NAN } else { x }.to_bits();
        return a.to_vec::<f64>().unwrap().into_iter().map(bits).collect();
    }
    let mask = u64::MAX >> (64 - 8 * a.dtype().itemsize());
    match a.dtype() == &DType::U64 {
        true => a.to_vec::<u64>().unwrap(),
        false => a.to_vec::<i64>().unwrap().into_iter().map(|x| x as u64 & mask).collect(),
    }
}

#[test]
fn streams() {
    let mut check = Checker::new("randomstate_streams");
    for record in golden_records!("randomstate_streams") {
        let field = |name: &str| record[name].as_str().map(str::to_owned);
        let name = field("name").unwrap();
        let rng = generator(&field("bits").unwrap(), record["seed"].as_u64().unwrap());
        let params: Vec<f64> =
            record["params"].as_array().unwrap().iter().map(|p| p.as_f64().unwrap()).collect();
        let dtype = field("dtype").map(|name| name.parse::<DType>().unwrap());
        let draw = |n: usize| -> Result<NdArray> {
            let p = |i: usize| match &name[..] {
                // Numbers of things have to be integers.
                "randint" | "hypergeometric" => Operand::from(params[i] as i64),
                "binomial" if i == 0 => Operand::from(params[i] as i64),
                _ => Operand::from(params[i]),
            };
            macro_rules! variates {
                ($($name:ident($($i:literal)*))*) => {
                    match &name[..] {
                        "randint" => rng.randint_with(p(0), &RandintOpts {
                            high: Some(p(1)),
                            size: n.into(),
                            dtype: dtype.clone(),
                            ..Default::default()
                        }),
                        $(stringify!($name) => rng.$name($(p($i),)* n),)*
                        other => panic!("unknown method {other}"),
                    }
                };
            }
            variates! {
                random_sample() standard_normal() standard_exponential() tomaxint()
                standard_gamma(0) beta(0 1) exponential(0) uniform(0 1) normal(0 1) gamma(0 1)
                f(0 1) noncentral_f(0 1 2) chisquare(0) noncentral_chisquare(0 1) standard_cauchy()
                standard_t(0) vonmises(0 1) pareto(0) weibull(0) power(0) laplace(0 1) gumbel(0 1)
                logistic(0 1) lognormal(0 1) rayleigh(0) wald(0 1) triangular(0 1 2) poisson(0)
                zipf(0) geometric(0) logseries(0) negative_binomial(0 1) binomial(0 1)
                hypergeometric(0 1 2)
            }
        };
        let mut bits = Vec::new();
        for n in [1, 3, 996] {
            bits.extend(element_bits(&draw(n).unwrap()));
        }
        let what = format!("{name}({params:?}, {dtype:?}) of {:?}", field("bits"));
        let head = raw::vec::<u64>(&record["head"]);
        check.check(head == bits[..8], || format!("{what}: {:x?}, not {head:x?}", &bits[..8]));
        check.check(field("hash").unwrap() == digest(bits.into_iter()), || {
            format!("{what}: later results")
        });
        let state = dict(&rng);
        let gauss = raw::vec::<f64>(&record["gauss"])[0];
        check.check(record["has_gauss"].as_i64().unwrap() == i64::from(state.has_gauss), || {
            format!("{what}: is a normal variate left over?")
        });
        check.check(gauss.to_bits() == state.gauss.to_bits(), || {
            format!("{what}: the normal variate that is left over")
        });
        let next = rng.bit_generator().lock().next_raw();
        check.check(field("next").unwrap() == format!("{next:x}"), || {
            format!("{what}: position of the bit generator")
        });
    }
    check.finish();
}

fn floats(a: &NdArray) -> Vec<f64> {
    a.to_vec().unwrap()
}

#[test]
fn one_call_after_the_other() {
    fn is_send_and_sync<T: Send + Sync>() {}
    is_send_and_sync::<RandomState>();

    // Several threads draw whole blocks: each block is a part of the stream. An odd number of
    // normal variates leaves one for the next call, whichever thread makes it.
    let rng = Arc::new(RandomState::new(5).unwrap());
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let rng = rng.clone();
            std::thread::spawn(move || {
                (0..20).map(|_| floats(&rng.standard_normal(33).unwrap())).collect::<Vec<_>>()
            })
        })
        .collect();
    let blocks: Vec<Vec<f64>> = threads.into_iter().flat_map(|t| t.join().unwrap()).collect();
    let expected = floats(&RandomState::new(5).unwrap().standard_normal(80 * 33).unwrap());
    let mut starts: Vec<usize> = blocks
        .iter()
        .map(|block| expected.chunks(33).position(|part| part == block).unwrap())
        .collect();
    starts.sort_unstable();
    assert_eq!(starts, (0..80).collect::<Vec<_>>());
}

#[test]
fn global_state_of_all_threads() {
    with_global(|| {
        mtrand::set_bit_generator(MT19937::new(0).unwrap()).unwrap();
        mtrand::seed(9).unwrap();
        let mut got: Vec<f64> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        (0..50)
                            .flat_map(|_| floats(&mtrand::random(3).unwrap()))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        let mut expected = floats(&RandomState::new(9).unwrap().random(600).unwrap());
        got.sort_by(f64::total_cmp);
        expected.sort_by(f64::total_cmp);
        assert_eq!(got, expected);

        // The aliases.
        let draws: [fn(usize) -> Result<NdArray>; 3] =
            [|n| mtrand::sample(n), |n| mtrand::ranf(n), |n| mtrand::random_sample(n)];
        for draw in draws {
            mtrand::seed([1, 2]).unwrap();
            let expected = RandomState::new([1, 2]).unwrap().random_sample(2).unwrap();
            assert_eq!(floats(&draw(2).unwrap()), floats(&expected));
        }

        // Another bit generator is shared, not copied, and has no normal variate from before.
        mtrand::standard_normal(None).unwrap();
        let bits = SharedBitGenerator::from(PCG64::new(3).unwrap());
        mtrand::set_bit_generator(&bits).unwrap();
        assert!(mtrand::get_bit_generator().unwrap().is_same(&bits));
        assert_eq!(dict(mtrand::global().unwrap()).has_gauss, 0);
        let expected = RandomState::new(PCG64::new(3).unwrap()).unwrap().random(2).unwrap();
        assert_eq!(floats(&mtrand::random(2).unwrap()), floats(&expected));
        // A new seed changes the same bit generator.
        mtrand::seed(4).unwrap();
        assert!(mtrand::get_bit_generator().unwrap().is_same(&bits));
        assert_eq!(bits.state(), PCG64::new(4).unwrap().state());
        // Seeds from the operating system.
        mtrand::seed(None).unwrap();
        let first = bits.state();
        mtrand::seed(()).unwrap();
        assert_ne!(bits.state(), first);
        mtrand::set_bit_generator(MT19937::new(0).unwrap()).unwrap();
    });
}

#[test]
fn seeds() {
    let first = |rng: RandomState| rng.random_sample(None).unwrap().item::<f64>().unwrap();
    let new = |seed: LegacySeed| first(RandomState::new(seed).unwrap());
    let expected = 0.3745401188473625;
    assert_eq!(first(RandomState::new(42).unwrap()), expected);
    assert_eq!(first(RandomState::new(42u64).unwrap()), expected);
    assert_eq!(first(RandomState::new(BigInt::from(42)).unwrap()), expected);
    assert_eq!(new(LegacySeed::Int(42.into())), expected);
    let list = first(RandomState::new([1, 2, 3]).unwrap());
    assert_eq!(first(RandomState::new(vec![1i64, 2, 3]).unwrap()), list);
    assert_eq!(first(RandomState::new(&[1i64, 2, 3][..]).unwrap()), list);
    assert_eq!(first(RandomState::new(&NdArray::from_vec(vec![1u8, 2, 3])).unwrap()), list);
    assert_ne!(first(RandomState::new(()).unwrap()), first(RandomState::new(None).unwrap()));
    // Bit generators.
    let boxed: Box<dyn BitGenerator> = Box::new(SFC64::new(1).unwrap());
    let rng = RandomState::new(boxed).unwrap();
    assert_eq!(rng.to_string(), "RandomState(SFC64)");
    assert_eq!(format!("{rng:?}"), "RandomState(SFC64)");
    let error = rng.seed(1).unwrap_err();
    assert_eq!(error.to_string(), "can only re-seed a MT19937 BitGenerator");
    assert_eq!(error.kind(), ErrorKind::Type);
    let bits = SharedBitGenerator::from(Philox::new(1).unwrap());
    let (a, b) = (RandomState::new(&bits).unwrap(), Generator::new(&bits));
    assert!(a.bit_generator().is_same(b.bit_generator()));
}

#[test]
fn states() {
    let rng = RandomState::new(1).unwrap();
    rng.standard_normal(None).unwrap();
    for legacy in [true, false] {
        let state = rng.get_state(legacy).unwrap();
        let expected = floats(&rng.standard_normal(4).unwrap());
        rng.set_state(&state).unwrap();
        assert_eq!(rng.get_state(legacy).unwrap(), state);
        assert_eq!(floats(&rng.standard_normal(4).unwrap()), expected);
        rng.set_state(state).unwrap();
    }
    // Without the second variate, all are new.
    let State { bit_generator, .. } = dict(&rng);
    let other = RandomState::new(None).unwrap();
    other.set_state(bit_generator).unwrap();
    assert_ne!(dict(&rng).gauss, 0.0);
    assert_eq!((dict(&other).has_gauss, dict(&other).gauss), (0, 0.0));
    // The state of another type is wrong, but the variate changes, as in NumPy.
    let foreign = State { bit_generator: PCG64::new(1).unwrap().state(), has_gauss: 1, gauss: 0.5 };
    let before = other.bit_generator().state();
    assert_eq!(other.set_state(foreign).unwrap_err().kind(), ErrorKind::Value);
    assert_eq!(other.bit_generator().state(), before);
    assert_eq!(other.standard_normal(None).unwrap().item::<f64>().unwrap(), 0.5);
}

/// Every way through memory with a few elements, for Miri: the results do not depend on the layout.
#[test]
fn layouts() {
    let same = |draw: &dyn Fn(&RandomState, &NdArray) -> Result<NdArray>, plain: &NdArray| {
        let gaps = NdArray::zeros((4, 9), plain.dtype()).unwrap().i(s![..;-2, 1..;3]).unwrap();
        gaps.assign(plain).unwrap();
        let columns = plain.copy_order(Order::F).unwrap();
        let expected = draw(&RandomState::new(2).unwrap(), plain).unwrap();
        for other in [gaps, columns] {
            let got = draw(&RandomState::new(2).unwrap(), &other).unwrap();
            assert_eq!(got.shape(), expected.shape());
            let floats = |a: &NdArray| floats(&a.astype(DType::F64).unwrap());
            for (a, b) in floats(&got).into_iter().zip(floats(&expected)) {
                // Miri changes the last digits of functions like `exp` at random.
                assert!(a == b || cfg!(miri) && (a - b).abs() < 1e-12 * b.abs(), "{a} {b}");
            }
        }
    };
    let floats = NdArray::from_shape_vec((2, 3), vec![0.5, 1.0, 2.0, 3.0, 40.0, 0.1]).unwrap();
    let ints = NdArray::from_shape_vec((2, 3), vec![5i64, 1, 2, 30, 4, 7]).unwrap();
    same(&|rng, a| rng.gamma(a, 2.0, None), &floats);
    same(&|rng, a| rng.normal(1.0, a, (2, 2, 3)), &floats);
    same(&|rng, a| rng.uniform(0.0, a, None), &floats);
    same(&|rng, a| rng.randint(0, a, None), &ints);
    same(&|rng, a| rng.hypergeometric(a, 8, 5, None), &ints);
    same(&|rng, a| rng.binomial(a, 0.5, None), &ints);
    for dtype in [DType::I8, DType::U16, DType::U32] {
        let opts = RandintOpts { dtype: Some(dtype), ..Default::default() };
        same(&|rng, a| rng.randint_with(a, &opts), &ints);
    }
    same(&|rng, a| rng.permutation(a), &ints);
    same(&|rng, a| rng.shuffle(a).map(|()| a.clone()), &ints);
    let rng = RandomState::new(3).unwrap();
    for count in [2, 5] {
        let opts = ChoiceOpts { size: count.into(), replace: false, ..Default::default() };
        assert_eq!(rng.choice_with(6, &opts).unwrap().shape(), [count]);
        let p = Some(NdArray::from_vec(vec![0.1, 0.2, 0.3, 0.2, 0.2]));
        assert_eq!(rng.choice_with(5, &ChoiceOpts { p, ..opts }).unwrap().shape(), [count]);
    }
}
