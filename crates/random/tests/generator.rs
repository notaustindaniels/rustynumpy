//! `numpy.random.Generator` against real NumPy, and what only exists in Rust.

use std::sync::Arc;

use rustynumpy_core::args::{Dims, Order};
use rustynumpy_core::error::ErrorKind;
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::{DType, NdArray, Result, s};
use rustynumpy_random::bitgen::{BitGenerator, bit_generator_by_name};
use rustynumpy_random::generator::{
    CheckValid, ChoiceOpts, IntegersOpts, MultivariateHypergeometricOpts, MultivariateNormalMethod,
    MultivariateNormalOpts, PermutedOpts, RandomOpts, Size, StandardExponentialOpts,
    StandardGammaOpts, StandardNormalOpts, StateValue,
};
use rustynumpy_random::{
    BitGeneratorState, Generator, MT19937, PCG64, SeedSequence, SharedBitGenerator, default_rng,
};
use rustynumpy_testkit::raw::{self, Checker};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, golden_records, unknown};

fn generator(bits: &str, seed: u64) -> Generator {
    Generator::new(bit_generator_by_name(bits, seed).unwrap())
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

fn dtype(case: &Case) -> Option<DType> {
    case.opt_kwarg("dtype").and_then(Arg::opt_dtype)
}

fn out(case: &Case) -> Option<NdArray> {
    case.opt_kwarg("out").map(Arg::array)
}

fn text<T: std::str::FromStr>(case: &Case, name: &str, default: T) -> Result<T>
where
    rustynumpy_core::Error: From<T::Err>,
{
    match case.opt_kwarg(name) {
        Some(text) => Ok(text.str().parse()?),
        None => Ok(default),
    }
}

/// The result of a method, and the next raw value.
fn call(case: &Case) -> Result<Outcome> {
    if case.op() == "spawn" {
        let rng = generator(&case.kwarg("bits").str(), case.kwarg("seed").u64());
        let children = rng.spawn(case.kwarg("n").usize())?;
        let made = children.iter().map(|rng| rng.random(3)).collect::<Result<Vec<_>>>()?;
        return Ok(made.into());
    }
    let rng = generator(&case.kwarg("bits").str(), case.kwarg("seed").u64());
    if case.kwarg("half").bool() {
        let opts = IntegersOpts { dtype: Some(DType::U32), ..Default::default() };
        rng.integers_with(1i64 << 32, &opts)?;
    }
    let before = rng.bit_generator().state();
    let result = method(case, &rng);
    // NumPy decomposes the matrix of `multivariate_normal` after it has drawn.
    if result.as_ref().is_err_and(|error| error.kind() != ErrorKind::LinAlg) {
        assert_eq!(rng.bit_generator().state(), before, "drawn in spite of an error");
    }
    let result = result?;
    Ok((result, rng.bit_generator().lock().next_raw()).into())
}

fn method(case: &Case, rng: &Generator) -> Result<Value> {
    let p = |i: usize| case.arg(i).operand();
    let size = size(case);
    macro_rules! variates {
        ($($name:ident($($i:literal)*))*) => {
            match case.op() {
                $(stringify!($name) => Some(rng.$name($(p($i),)* size.clone())?),)*
                _ => None,
            }
        };
    }
    if let Some(result) = variates! {
        beta(0 1) exponential(0) normal(0 1) gamma(0 1) f(0 1) noncentral_f(0 1 2) chisquare(0)
        noncentral_chisquare(0 1) standard_cauchy() standard_t(0) vonmises(0 1) pareto(0)
        weibull(0) power(0) laplace(0 1) gumbel(0 1) logistic(0 1) lognormal(0 1) rayleigh(0)
        wald(0 1) triangular(0 1 2) uniform(0 1) poisson(0) zipf(0) geometric(0) logseries(0)
        negative_binomial(0 1) hypergeometric(0 1 2) binomial(0 1) multinomial(0 1) dirichlet(0)
    } {
        return Ok(result.into());
    }
    let (dtype, out) = (dtype(case), out(case));
    let axis = |default| case.kwarg_or("axis", default, Arg::isize);
    Ok(match case.op() {
        "random" => rng.random_with(&RandomOpts { size, dtype, out, ..Default::default() })?.into(),
        "standard_normal" => {
            let opts = StandardNormalOpts { size, dtype, out, ..Default::default() };
            rng.standard_normal_with(&opts)?.into()
        }
        "standard_exponential" => {
            let method = case.kwarg_or("method", "zig".to_owned(), Arg::str).parse().unwrap();
            let opts = StandardExponentialOpts { size, dtype, method, out, ..Default::default() };
            rng.standard_exponential_with(&opts)?.into()
        }
        "standard_gamma" => {
            let opts = StandardGammaOpts { size, dtype, out, ..Default::default() };
            rng.standard_gamma_with(p(0), &opts)?.into()
        }
        "integers" => {
            let high = case.arg(1).opt(Arg::operand);
            let endpoint = case.kwarg_or("endpoint", false, Arg::bool);
            let opts = IntegersOpts { high, size, dtype, endpoint, ..Default::default() };
            rng.integers_with(p(0), &opts)?.into()
        }
        "choice" => {
            let opts = ChoiceOpts {
                size,
                replace: case.kwarg_or("replace", true, Arg::bool),
                p: case.opt_kwarg("p").map(Arg::array),
                axis: axis(0),
                shuffle: case.kwarg_or("shuffle", true, Arg::bool),
                ..Default::default()
            };
            rng.choice_with(p(0), &opts)?.into()
        }
        "bytes" => Value::bytes(rng.bytes(case.arg(0).usize())?),
        "shuffle" => {
            rng.shuffle(&case.arg(0).array(), axis(0))?;
            Value::None
        }
        "permutation" => rng.permutation(p(0), axis(0))?.into(),
        "permuted" => {
            let axis = case.opt_kwarg("axis").and_then(Arg::opt_isize);
            let opts = PermutedOpts { axis, out, ..Default::default() };
            rng.permuted_with(&case.arg(0).array(), &opts)?.into()
        }
        "multivariate_hypergeometric" => {
            let (colors, nsample) = (p(0), p(1));
            let method = text(case, "method", Default::default())?;
            let opts = MultivariateHypergeometricOpts { size, method, ..Default::default() };
            rng.multivariate_hypergeometric_with(colors, nsample, &opts)?.into()
        }
        "multivariate_normal" => {
            let method = text(case, "method", MultivariateNormalMethod::Svd)?;
            let opts = MultivariateNormalOpts { size, method, ..Default::default() };
            rng.multivariate_normal_with(&case.arg(0).array(), &case.arg(1).array(), &opts)?.into()
        }
        other => return unknown(other),
    })
}

#[test]
fn methods() {
    golden!("generator").run(call);
}

/// The same for arguments that a generator of random calls has made up.
#[test]
fn random_calls() {
    golden!("generator_random").layout().run(call);
}

/// NumPy never returns from the first two calls.
#[test]
fn negative_zero_as_parameter_of_dirichlet() {
    for alpha in [vec![1e-6, -0.0, 1e-4], vec![-0.0, 1e-4], vec![1e-4, -0.0]] {
        let drawn = |alpha: Vec<f64>| {
            let rng = default_rng(5).unwrap();
            rng.dirichlet(NdArray::from_vec(alpha), 50).unwrap().to_vec::<f64>().unwrap()
        };
        let positive = alpha.iter().map(|alpha| alpha + 0.0).collect();
        assert_eq!(drawn(alpha), drawn(positive));
    }
}

/// `np.timedelta64` is a subclass of `np.integer`.
#[test]
#[ignore = "late: needs W-datetime"]
fn permutation_below_a_duration() {
    let n = NdArray::from_elem(6i64).astype("m8[D]").unwrap();
    let order = default_rng(3).unwrap().permutation(&n, 0).unwrap();
    assert_eq!(order.dtype(), n.dtype());
    let numbers = default_rng(3).unwrap().permutation(6, 0).unwrap();
    assert_eq!(
        order.astype(DType::I64).unwrap().to_vec::<i64>().unwrap(),
        numbers.to_vec::<i64>().unwrap()
    );
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("generator_objects").run(call);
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
    match a.dtype().itemsize() {
        8 if a.dtype() == &DType::F64 => {
            let bits = |x: f64| if x.is_nan() { f64::NAN } else { x }.to_bits();
            a.to_vec::<f64>().unwrap().into_iter().map(bits).collect()
        }
        _ if a.dtype() == &DType::F32 => {
            let bits = |x: f32| if x.is_nan() { f32::NAN } else { x }.to_bits().into();
            a.to_vec::<f32>().unwrap().into_iter().map(bits).collect()
        }
        itemsize => {
            let mask = u64::MAX >> (64 - 8 * itemsize);
            let values: Vec<i64> = match a.dtype() == &DType::U64 {
                true => a.to_vec::<u64>().unwrap().into_iter().map(|x| x as i64).collect(),
                false => a.to_vec().unwrap(),
            };
            values.into_iter().map(|x| x as u64 & mask).collect()
        }
    }
}

#[test]
fn streams() {
    let mut check = Checker::new("generator_streams");
    for record in golden_records!("generator_streams") {
        let field = |name: &str| record[name].as_str().map(str::to_owned);
        let name = field("name").unwrap();
        let rng = generator(&field("bits").unwrap(), record["seed"].as_u64().unwrap());
        let params: Vec<f64> =
            record["params"].as_array().unwrap().iter().map(|p| p.as_f64().unwrap()).collect();
        let dtype = field("dtype").map(|name| name.parse::<DType>().unwrap());
        let draw = |n: usize| -> Result<NdArray> {
            let p = |i: usize| match &name[..] {
                // Numbers of things have to be integers.
                "integers" | "hypergeometric" => Operand::from(params[i] as i64),
                "binomial" if i == 0 => Operand::from(params[i] as i64),
                _ => Operand::from(params[i]),
            };
            let (size, dtype) = (Size::from(n), dtype.clone());
            macro_rules! variates {
                ($($name:ident($($i:literal)*))*) => {
                    match &name[..] {
                        "random" => {
                            rng.random_with(&RandomOpts { size, dtype, ..Default::default() })
                        }
                        "standard_normal" => {
                            let opts = StandardNormalOpts { size, dtype, ..Default::default() };
                            rng.standard_normal_with(&opts)
                        }
                        "standard_exponential" => {
                            let method = record["method"].as_str().unwrap().parse().unwrap();
                            rng.standard_exponential_with(&StandardExponentialOpts {
                                size,
                                dtype,
                                method,
                                ..Default::default()
                            })
                        }
                        "standard_gamma" => {
                            let opts = StandardGammaOpts { size, dtype, ..Default::default() };
                            rng.standard_gamma_with(p(0), &opts)
                        }
                        "integers" => rng.integers_with(p(0), &IntegersOpts {
                            high: Some(p(1)),
                            size,
                            dtype,
                            endpoint: record["endpoint"].as_bool().unwrap(),
                            ..Default::default()
                        }),
                        $(stringify!($name) => rng.$name($(p($i),)* size),)*
                        other => panic!("unknown method {other}"),
                    }
                };
            }
            variates! {
                beta(0 1) exponential(0) uniform(0 1) normal(0 1) gamma(0 1) f(0 1)
                noncentral_f(0 1 2) chisquare(0) noncentral_chisquare(0 1) standard_cauchy()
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
fn shared_between_threads() {
    fn is_send_and_sync<T: Send + Sync>() {}
    is_send_and_sync::<Generator>();
    is_send_and_sync::<SharedBitGenerator>();

    let rng = Arc::new(default_rng(5).unwrap());
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let rng = rng.clone();
            std::thread::spawn(move || {
                let mut all = Vec::new();
                for _ in 0..50 {
                    all.extend(floats(&rng.random(10).unwrap()).into_iter().map(f64::to_bits));
                    // Other threads can use what is remembered for this distribution, too.
                    assert!(rng.binomial(40, 0.4, None).unwrap().item::<i64>().unwrap() <= 40);
                }
                all
            })
        })
        .collect();
    let mut all: Vec<u64> = threads.into_iter().flat_map(|t| t.join().unwrap()).collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 2000, "threads got the same numbers");
}

#[test]
fn one_call_after_the_other() {
    // Several threads draw whole blocks: each block is a part of the stream.
    let rng = default_rng(5).unwrap();
    let blocks: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let threads: Vec<_> =
            (0..4).map(|_| scope.spawn(|| floats(&rng.random(500).unwrap()))).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let expected = floats(&default_rng(5).unwrap().random(2000).unwrap());
    let mut starts: Vec<usize> = blocks
        .iter()
        .map(|block| expected.chunks(500).position(|part| part == block).unwrap())
        .collect();
    starts.sort_unstable();
    assert_eq!(starts, [0, 1, 2, 3]);
}

#[test]
fn shared_bit_generator() {
    let bits = SharedBitGenerator::from(MT19937::new(3).unwrap());
    let (a, b) = (Generator::new(&bits), Generator::new(bits.clone()));
    assert!(a.bit_generator().is_same(b.bit_generator()));
    assert!(!a.bit_generator().is_same(&PCG64::new(3).unwrap().into()));
    let alone = Generator::new(MT19937::new(3).unwrap());
    let expected = floats(&alone.random(4).unwrap());
    let mut got = floats(&a.random(1).unwrap());
    got.extend(floats(&b.random(2).unwrap()));
    got.extend(floats(&default_rng(&bits).unwrap().random(1).unwrap()));
    assert_eq!(got, expected);
    // The lock is free after a panic, too.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = bits.lock();
        panic!("while the bit generator is locked");
    }));
    assert!(panicked.is_err());
    assert_eq!(floats(&a.random(1).unwrap()), floats(&alone.random(1).unwrap()));
}

#[test]
fn seeds() {
    let first = |rng: Generator| rng.random(None).unwrap().item::<f64>().unwrap();
    let expected = first(default_rng(42).unwrap());
    assert_eq!(first(default_rng(42u64).unwrap()), expected);
    assert_eq!(first(default_rng(SeedSequence::new(42).unwrap()).unwrap()), expected);
    assert_eq!(first(default_rng(PCG64::new(42).unwrap()).unwrap()), expected);
    let boxed: Box<dyn BitGenerator> = Box::new(PCG64::new(42).unwrap());
    assert_eq!(first(default_rng(boxed).unwrap()), expected);
    assert_eq!(first(default_rng(default_rng(42).unwrap()).unwrap()), expected);
    let error = default_rng(-1).unwrap_err();
    assert_eq!(error.to_string(), "expected non-negative integer");
    // Spawning from a state without a seed sequence is an error.
    let state = PCG64::new(42).unwrap().state();
    let restored = SharedBitGenerator::try_from(&state).unwrap();
    assert!(Generator::new(restored.clone()).spawn(1).is_err());
    assert_eq!(first(Generator::new(restored)), expected);
}

#[test]
fn state_trees() {
    for name in ["PCG64", "MT19937", "PCG64DXSM", "Philox", "SFC64"] {
        let rng = generator(name, 9);
        let opts = IntegersOpts { dtype: Some(DType::U16), ..Default::default() };
        rng.integers_with(7, &opts).unwrap();
        let state = rng.bit_generator().state();
        let tree = StateValue::from(&state);
        assert_eq!(BitGeneratorState::try_from(&tree).unwrap(), state);
        let StateValue::Dict(items) = &tree else { panic!("{tree:?}") };
        assert_eq!(items[0], ("bit_generator".into(), StateValue::Text(name.into())));
        // Every key is needed.
        for i in 0..items.len() {
            let mut items = items.clone();
            items.remove(i);
            let error = BitGeneratorState::try_from(&StateValue::Dict(items)).unwrap_err();
            assert!(error.to_string().starts_with("the state has no key"), "{error}");
        }
    }
    let error = BitGeneratorState::try_from(&StateValue::Integer(1.into())).unwrap_err();
    assert_eq!(error.to_string(), "state must be a dict");
}

#[test]
fn shuffled_slices() {
    for n in [0, 1, 2, 7, 100] {
        let array = NdArray::from_vec((0..n).collect::<Vec<i64>>());
        let mut list: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let (a, b) = (generator("SFC64", n as u64), generator("SFC64", n as u64));
        a.shuffle(&array, 0).unwrap();
        b.shuffle_slice(&mut list).unwrap();
        let array: Vec<String> =
            array.to_vec::<i64>().unwrap().iter().map(i64::to_string).collect();
        assert_eq!(list, array);
        assert_eq!(a.bit_generator().state(), b.bit_generator().state());
    }
}

/// Every way through memory with a few elements, for Miri: the results do not depend on the layout.
#[test]
fn layouts() {
    let same = |draw: &dyn Fn(&Generator, &NdArray) -> Result<NdArray>, plain: &NdArray| {
        let gaps = NdArray::zeros((4, 9), plain.dtype()).unwrap().i(s![..;-2, 1..;3]).unwrap();
        gaps.assign(plain).unwrap();
        let columns = plain.copy_order(Order::F).unwrap();
        let expected = draw(&default_rng(2).unwrap(), plain).unwrap();
        for other in [gaps, columns] {
            let got = draw(&default_rng(2).unwrap(), &other).unwrap();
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
    // Without an axis, `permuted` goes by the order of the memory.
    let columns = ints.copy_order(Order::F).unwrap();
    let mixed = default_rng(2).unwrap().permuted(&columns, None).unwrap();
    assert_eq!(mixed.to_vec::<i64>().unwrap(), [4, 1, 5, 7, 2, 30]);
    same(&|rng, a| rng.gamma(a, 2.0, None), &floats);
    same(&|rng, a| rng.gamma(1.0, a, (2, 2, 3)), &floats);
    same(&|rng, a| rng.uniform(0.0, a, None), &floats);
    same(&|rng, a| rng.standard_gamma(a, None), &floats);
    same(&|rng, a| rng.integers(0, a, None), &ints);
    same(&|rng, a| rng.hypergeometric(a, 8, 5, None), &ints);
    same(&|rng, a| rng.multinomial(a, NdArray::from_vec(vec![0.5, 0.5]), None), &ints);
    let opts = IntegersOpts { dtype: Some(DType::U64), ..Default::default() };
    // Limits that are converted for this type have the order of the memory, as in NumPy.
    assert_eq!(default_rng(1).unwrap().integers_with(&ints, &opts).unwrap().shape(), [2, 3]);
    for dtype in [DType::I8, DType::U16, DType::U32] {
        let opts = IntegersOpts { dtype: Some(dtype), ..Default::default() };
        same(&|rng, a| rng.integers_with(a, &opts), &ints);
    }
    for axis in [0, 1] {
        same(&|rng, a| rng.permutation(a, axis), &ints);
        same(&|rng, a| rng.permuted(a, Some(axis)), &ints);
        same(&|rng, a| rng.shuffle(a, axis).map(|()| a.clone()), &ints);
    }
    let rng = default_rng(3).unwrap();
    for count in [2, 5] {
        let opts = ChoiceOpts { size: count.into(), replace: false, ..Default::default() };
        assert_eq!(rng.choice_with(6, &opts).unwrap().shape(), [count]);
        let p = Some(NdArray::from_vec(vec![0.1, 0.2, 0.3, 0.2, 0.2]));
        assert_eq!(rng.choice_with(5, &ChoiceOpts { p, ..opts }).unwrap().shape(), [count]);
    }
}

/// `a @ b` for lists of rows.
fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let entry = |i: usize, j: usize| (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
    (0..a.len() / n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| entry(i, j)).collect()
}

#[test]
fn normal_in_several_dimensions() {
    let methods = [
        MultivariateNormalMethod::Svd,
        MultivariateNormalMethod::Eigh,
        MultivariateNormalMethod::Cholesky,
    ];
    let matrices: [(usize, &[f64]); 3] = [
        (1, &[4.0]),
        (2, &[2.0, 0.6, 0.6, 1.0]),
        (3, &[2.0, 0.5, -0.3, 0.5, 1.0, 0.1, -0.3, 0.1, 0.5]),
    ];
    for (n, cov) in matrices {
        for method in methods {
            let mean = NdArray::from_vec(vec![0.0; n]);
            let array = NdArray::from_shape_vec((n, n), cov.to_vec()).unwrap();
            let opts = MultivariateNormalOpts {
                size: (3, n).into(),
                method,
                check_valid: CheckValid::Raise,
                ..Default::default()
            };
            let rng = default_rng(8).unwrap();
            let made = rng.multivariate_normal_with(&mean, &array, &opts).unwrap();
            assert_eq!(made.shape(), [3, n, n]);
            // The normal variates are those of `standard_normal`.
            let other = default_rng(8).unwrap();
            let x = floats(&other.standard_normal((3, n, n)).unwrap());
            assert_eq!(rng.bit_generator().state(), other.bit_generator().state());
            // `made == x @ A.T`, so A.T is found with n rows of x, and `A @ A.T` is `cov`.
            let made = floats(&made);
            let factor = solve(&x[..n * n], &made[..n * n], n);
            let transposed: Vec<f64> = (0..n * n).map(|i| factor[i % n * n + i / n]).collect();
            for (got, wanted) in product(&transposed, &factor, n).iter().zip(cov) {
                assert!((got - wanted).abs() < 1e-12, "{method:?}: {got} {wanted}");
            }
            // The same matrix belongs to all rows.
            for (got, wanted) in product(&x, &factor, n).iter().zip(&made) {
                assert!((got - wanted).abs() < 1e-12, "{method:?}: {got} {wanted}");
            }
        }
    }
}

/// `x` with `a @ x == b`, by elimination.
fn solve(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    for k in 0..n {
        let best = (k..n).max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()));
        for j in 0..n {
            a.swap(k * n + j, best.unwrap() * n + j);
            b.swap(k * n + j, best.unwrap() * n + j);
        }
        for i in (0..n).filter(|&i| i != k) {
            let factor = a[i * n + k] / a[k * n + k];
            for j in 0..n {
                a[i * n + j] -= factor * a[k * n + j];
                b[i * n + j] -= factor * b[k * n + j];
            }
        }
    }
    (0..n * n).map(|i| b[i] / a[i / n * n + i / n]).collect()
}

#[test]
fn invalid_covariances() {
    let mean = NdArray::from_vec(vec![1.0, 2.0]);
    let cov = NdArray::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    for method in [MultivariateNormalMethod::Svd, MultivariateNormalMethod::Eigh] {
        let rng = default_rng(1).unwrap();
        let draw = |check_valid, tol| {
            let opts = MultivariateNormalOpts { method, check_valid, tol, ..Default::default() };
            rng.multivariate_normal_with(&mean, &cov, &opts)
        };
        let error = draw(CheckValid::Raise, 1e-8).unwrap_err();
        assert_eq!(error.to_string(), "covariance is not symmetric positive-semidefinite.");
        assert_eq!(draw(CheckValid::Ignore, 1e-8).unwrap().shape(), [2]);
        assert_eq!(draw(CheckValid::Warn, 1e-8).unwrap().shape(), [2]);
        assert!(draw(CheckValid::Raise, 5.0).is_ok());
    }
    for (text, message) in
        [("svd", ""), ("qr", "method must be one of {'eigh', 'svd', 'cholesky'}")]
    {
        let parsed = text.parse::<MultivariateNormalMethod>();
        assert_eq!(parsed.map_or_else(|error| error.to_string(), |_| String::new()), message);
    }
    let error = "no".parse::<CheckValid>().unwrap_err();
    assert_eq!(error.to_string(), "check_valid must equal 'warn', 'raise', or 'ignore'");
    // No dimensions at all, and none of the variates.
    let rng = default_rng(1).unwrap();
    assert_eq!(rng.multivariate_normal(&mean, &cov.clone(), (0, 3)).unwrap().shape(), [0, 3, 2]);
}

#[test]
fn numbers_of_any_size() {
    let rng = default_rng(1).unwrap();
    let limit: num_bigint::BigInt = num_bigint::BigInt::from(1) << 70;
    let high = Operand::Weak(WeakScalar::Int(limit.into()));
    let error = rng.integers(0, high.clone(), None).unwrap_err();
    assert_eq!(error.to_string(), "high is out of bounds for int64");
    let error = rng.choice(high, 1).unwrap_err();
    assert_eq!(error.to_string(), "high is out of bounds for int64");
}
