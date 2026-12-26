//! Integers, permutations, samples and multivariate distributions:
//! `sampling.txt`.

use crate::fixtures::{Drawn, bit_generator, check, list, same_math_library};
use rnp_random::bounded::{BoundedInt, random_bounded_broadcast, to_i128};
use rnp_random::{
    BitGen, ChoiceOptions, CovarianceFactors, ErrorKind, Generator, MvhgMethod, Pcg64, RandomState,
    Result, default_rng,
};

/// The methods that the test cases use, for either class.
trait Sampler {
    const MASKED: bool;
    fn bit_generator(&mut self) -> &mut dyn BitGen;
    fn integers<T: BoundedInt>(&mut self, low: T, high: T, n: usize) -> Result<Vec<T>>;
    fn bytes(&mut self, n: usize) -> Vec<u8>;
    fn permutation(&mut self, n: usize) -> Vec<i64>;
    fn shuffle(&mut self, items: &mut [i64]);
    fn choice(&mut self, pop_size: usize, n: usize, options: ChoiceOptions) -> Result<Vec<i64>>;
    fn multinomial(&mut self, n: i64, pvals: &[f64], rows: usize) -> Result<Vec<i64>>;
    fn dirichlet(&mut self, alpha: &[f64], rows: usize) -> Result<Vec<f64>>;
}

macro_rules! sampler {
    ($class:ident, $integers:ident, $masked:literal, $self:ident => $bitgen:expr) => {
        impl Sampler for $class<Box<dyn BitGen>> {
            const MASKED: bool = $masked;

            fn bit_generator(&mut $self) -> &mut dyn BitGen {
                $bitgen
            }

            fn integers<T: BoundedInt>(&mut self, low: T, high: T, n: usize) -> Result<Vec<T>> {
                self.$integers(low..=high, n)
            }

            fn bytes(&mut self, n: usize) -> Vec<u8> {
                self.bytes(n)
            }

            fn permutation(&mut self, n: usize) -> Vec<i64> {
                self.permutation(n)
            }

            fn shuffle(&mut self, items: &mut [i64]) {
                self.shuffle(items)
            }

            fn choice(&mut self, pop: usize, n: usize, options: ChoiceOptions) -> Result<Vec<i64>> {
                self.choice_indices(pop, n, options)
            }

            fn multinomial(&mut self, n: i64, pvals: &[f64], rows: usize) -> Result<Vec<i64>> {
                self.multinomial(n, pvals, rows)
            }

            fn dirichlet(&mut self, alpha: &[f64], rows: usize) -> Result<Vec<f64>> {
                self.dirichlet(alpha, rows)
            }
        }
    };
}

sampler!(Generator, integers, false, self => self.bit_generator_mut());
sampler!(RandomState, randint, true, self => &mut self.state_mut().bit_generator);

/// The function `weights` of `generate.py`.
fn weights(n: usize) -> Vec<f64> {
    let w: Vec<f64> = (0..n).map(|i| ((i * 7919 + 3) % 101 % 30) as f64).collect();
    let sum: f64 = w.iter().sum();
    w.iter().map(|w| w / sum).collect()
}

fn integers<S: Sampler, T: BoundedInt>(
    rng: &mut S,
    name: &str,
    args: &[&str],
    convert: fn(i128) -> T,
) -> Result<Drawn> {
    let parse = |text: &str| list::<i128>(text).into_iter().map(convert);
    let drawn = if name == "integers" {
        let bounds: Vec<T> = parse(args[1]).collect();
        rng.integers(bounds[0], bounds[1], 1000)?
    } else {
        let bounds: Vec<(T, T)> = parse(args[1]).zip(parse(args[2])).collect();
        let mut drawn = vec![convert(0); 200 * bounds.len()];
        let bounds = bounds.iter().copied().cycle().take(drawn.len());
        random_bounded_broadcast(rng.bit_generator(), bounds, S::MASKED, &mut drawn);
        drawn
    };
    let words = drawn.into_iter().map(to_i128);
    Ok(if T::MIN < convert(0) {
        Drawn::Integer(words.map(|v| v as i64).collect())
    } else {
        Drawn::Unsigned(words.map(|v| v as u64).collect())
    })
}

fn sample<S: Sampler>(rng: &mut S, name: &str, args: &[&str]) -> Result<Drawn> {
    let usize_at = |i: usize| args[i].parse::<usize>().unwrap();
    Ok(match name {
        "integers" | "integers_array" => match args[0] {
            "bool" => integers(rng, name, args, |v| v != 0)?,
            "int8" => integers(rng, name, args, |v| v as i8)?,
            "uint8" => integers(rng, name, args, |v| v as u8)?,
            "int16" => integers(rng, name, args, |v| v as i16)?,
            "uint16" => integers(rng, name, args, |v| v as u16)?,
            "int32" => integers(rng, name, args, |v| v as i32)?,
            "uint32" => integers(rng, name, args, |v| v as u32)?,
            "int64" => integers(rng, name, args, |v| v as i64)?,
            "uint64" => integers(rng, name, args, |v| v as u64)?,
            dtype => panic!("unknown type {dtype}"),
        },
        "bytes" => Drawn::Unsigned(rng.bytes(usize_at(0)).into_iter().map(u64::from).collect()),
        "permutation" => rng.permutation(usize_at(0)).into(),
        "shuffle" => {
            let mut items: Vec<i64> = (0..args[0].parse().unwrap()).collect();
            rng.shuffle(&mut items);
            items.into()
        }
        "choice" => {
            let x = list::<usize>(args[0]);
            let p = (x[3] != 0).then(|| weights(x[0]));
            let options = ChoiceOptions {
                replace: x[2] != 0,
                p: p.as_deref(),
                shuffle: x[4] != 0,
                ..Default::default()
            };
            rng.choice(x[0], x[1], options)?.into()
        }
        "multinomial" => {
            let n = args[0].parse().unwrap();
            rng.multinomial(n, &list(args[1]), usize_at(2))?.into()
        }
        "dirichlet" => rng.dirichlet(&list(args[0]), usize_at(1))?.into(),
        _ => panic!("unknown method {name}"),
    })
}

fn run<S: Sampler>(
    mut rng: S,
    special: impl Fn(&mut S, &str, &[&str]) -> Option<Result<Drawn>>,
    line: &str,
    fields: &[&str],
    same_libm: bool,
) {
    let end = fields
        .iter()
        .position(|f| ["!", "exact", "libm"].contains(f));
    let (call, expected) = fields.split_at(end.unwrap());
    let (name, args) = (call[0], &call[1..]);
    let outcome = special(&mut rng, name, args).unwrap_or_else(|| sample(&mut rng, name, args));
    let tail = [rng.bit_generator().next_raw()];
    check(line, expected, outcome, &tail, same_libm);
}

#[test]
fn sampling() {
    let same_libm = same_math_library();
    let mut lines = 0;
    for line in include_str!("../data/sampling.txt").lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let bitgen = bit_generator(fields[1], fields[2].parse().unwrap());
        if fields[0] == "Generator" {
            let hypergeometric =
                |rng: &mut Generator<Box<dyn BitGen>>, name: &str, args: &[&str]| {
                    (name == "multivariate_hypergeometric").then(|| {
                        let method = match args[2] {
                            "marginals" => MvhgMethod::Marginals,
                            _ => MvhgMethod::Count,
                        };
                        let (nsample, rows) = (args[1].parse().unwrap(), args[3].parse().unwrap());
                        rng.multivariate_hypergeometric(&list(args[0]), nsample, method, rows)
                            .map(Drawn::from)
                    })
                };
            let rng = Generator::new(bitgen);
            run(rng, hypergeometric, line, &fields[3..], same_libm);
        } else {
            let rng = RandomState::new(bitgen);
            run(rng, |_, _, _| None, line, &fields[3..], same_libm);
        }
        lines += 1;
    }
    assert_eq!(lines, 313);
}

#[test]
fn elements_of_a_slice() -> Result<()> {
    let items = ["a", "b", "c", "d"];
    let unequal = ChoiceOptions {
        replace: false,
        p: Some(&[0.5, 0.25, 0.25, 0.0]),
        ..Default::default()
    };

    let mut rng = default_rng(9);
    let drawn = rng.choice(&items, 6, ChoiceOptions::default())?;
    assert_eq!(drawn, ["b", "d", "d", "b", "a", "c"]);
    assert_eq!(rng.choice(&items, 3, unequal)?, ["c", "b", "a"]);
    let one: &str = rng.choice(&["x", "y"], (), ChoiceOptions::default())?;
    assert_eq!(one, "y");
    assert_eq!(rng.permuted(&[1, 2, 3, 4, 5]), [2, 4, 5, 1, 3]);
    // `permutation` of an array.
    assert_eq!(rng.permuted(&[1, 2, 3, 4, 5]), [2, 4, 1, 3, 5]);
    assert_eq!(rng.integers(0..100i32, 3)?, [6, 67, 0]);
    assert_eq!(rng.integers(0..5i64, ())?, 0);

    let mut rng = RandomState::seeded(9)?;
    let drawn = rng.choice(&items, 6, ChoiceOptions::default())?;
    assert_eq!(drawn, ["c", "a", "c", "b", "c", "a"]);
    assert_eq!(rng.choice(&items, 3, unequal)?, ["a", "b", "c"]);
    let one: &str = rng.choice(&["x", "y"], (), ChoiceOptions::default())?;
    assert_eq!(one, "y");
    assert_eq!(rng.permuted(&[1, 2, 3, 4, 5]), [4, 3, 1, 5, 2]);
    assert_eq!(rng.randint(0..100i32, 3)?, [60, 59, 88]);
    Ok(())
}

#[test]
fn choice_of_nothing() {
    let nothing: [u8; 0] = [];
    let options = ChoiceOptions::default();
    assert_eq!(default_rng(1).choice(&nothing, 0, options).unwrap(), []);
    let error = default_rng(1).choice(&nothing, 1, options).unwrap_err();
    assert_eq!(
        error.message(),
        "a cannot be empty unless no samples are taken"
    );
    let mut rng = RandomState::seeded(1).unwrap();
    assert_eq!(rng.choice(&nothing, 0, options).unwrap(), []);
    let error = rng.choice(&nothing, 1, options).unwrap_err();
    assert_eq!(
        error.message(),
        "'a' cannot be empty unless no samples are taken"
    );
}

#[test]
fn empty_ranges() {
    let mut rng = default_rng(1);
    let mut old = RandomState::seeded(1).unwrap();
    // The ranges are empty on purpose.
    let error = rng.integers(5..5i64, ()).unwrap_err();
    assert_eq!(error.message(), "low >= high");
    let (low, high) = (5i64, 4);
    let error = rng.integers(low..=high, ()).unwrap_err();
    assert_eq!(error.message(), "low > high");
    let error = rng.integers(0..0i64, ()).unwrap_err();
    assert_eq!(error.message(), "high <= 0");
    let error = old.randint(5..5i64, ()).unwrap_err();
    assert_eq!(error.message(), "low >= high");
    let error = old.randint(0..0i64, ()).unwrap_err();
    assert_eq!(error.message(), "high <= 0");
    // These two do not look at the range if there is nothing to draw. The other
    // distributions check their parameters all the same.
    assert_eq!(rng.integers(low..high, 0).unwrap(), []);
    assert_eq!(old.randint(low..high, 0).unwrap(), []);
    assert_eq!(*rng.bit_generator(), Pcg64::new(1));
    let error = rng.normal(0.0, -1.0, 0).unwrap_err();
    assert_eq!(error.message(), "scale < 0");
    let error = old.binomial(3, 2.0, 0).unwrap_err();
    assert_eq!(error.message(), "p < 0, p > 1 or p is NaN");
    let error = rng.multinomial(-1, &[0.5, 0.5], 0).unwrap_err();
    assert_eq!(error.message(), "n < 0");
}

#[test]
fn empty_parameters() -> Result<()> {
    let mut rng = default_rng(1);
    let mut old = RandomState::seeded(1)?;
    for method in [MvhgMethod::Marginals, MvhgMethod::Count] {
        assert_eq!(rng.multivariate_hypergeometric(&[], 0, method, 2)?, []);
        let zeros = rng.multivariate_hypergeometric(&[0, 0], 0, method, 2)?;
        assert_eq!(zeros, [0; 4]);
    }
    assert_eq!(rng.dirichlet(&[], 2)?, []);
    assert_eq!(old.dirichlet(&[], 2)?, []);
    assert_eq!(old.multinomial(3, &[], 2)?, []);
    assert_eq!(rng.permutation(0), []);
    let error = rng.multinomial(3, &[], 2).unwrap_err();
    assert_eq!(
        error.message(),
        "pvals must have at least 1 dimension and the last dimension of pvals must be greater than 0."
    );
    let options = ChoiceOptions {
        p: Some(&[]),
        ..Default::default()
    };
    let error = rng.choice_indices(0, 0, options).unwrap_err();
    assert_eq!(
        error.message(),
        "Probabilities do not sum to 1. See Notes section of docstring for more information."
    );
    let error = old.choice_indices(0, 0, options).unwrap_err();
    assert_eq!(error.message(), "probabilities do not sum to 1");
    assert_eq!(*rng.bit_generator(), Pcg64::new(1));
    // NumPy draws a word even for no bytes at all.
    assert_eq!(rng.bytes(0), []);
    assert_ne!(*rng.bit_generator(), Pcg64::new(1));
    Ok(())
}

#[test]
fn too_many_items_to_count() {
    let mut rng = default_rng(1);
    // The method needs eight bytes for each of the 2**59 items.
    let error = rng
        .multivariate_hypergeometric(&[1 << 59], 1, MvhgMethod::Count, 1)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Memory);
    assert_eq!(
        error.message(),
        "Insufficient memory for multivariate_hypergeometric with method='count' and \
         sum(colors)=576460752303423488"
    );
    assert_eq!(*rng.bit_generator(), Pcg64::new(1));
}

#[test]
fn spawned_generators() -> Result<()> {
    let mut parent = default_rng(5);
    let mut children = parent.spawn(2)?;
    children.extend(parent.spawn(1)?);
    let mut grandchildren = children[1].spawn(2)?;
    let key = grandchildren[1].seed_sequence().map(|s| s.spawn_key());
    assert_eq!(key, Some(&[1, 1][..]));
    children.append(&mut grandchildren);
    children.push(parent);
    let first: Vec<f64> = children.iter_mut().map(|rng| rng.random(())).collect();
    assert_eq!(
        first,
        [
            0.4031184756244418,
            0.2531538239071238,
            0.6337294897074003,
            0.8865658807016907,
            0.7434454044736131,
            0.8050029237453802
        ]
    );
    Ok(())
}

#[test]
fn seeding_discards_the_spare_normal() -> Result<()> {
    let mut rng = RandomState::seeded(3)?;
    assert_eq!(rng.state().has_gauss, 0);
    rng.standard_normal(());
    assert_eq!(rng.state().has_gauss, 1);
    rng.seed(3)?;
    assert_eq!(rng.state().has_gauss, 0);
    let expected = RandomState::seeded(3)?.standard_normal(3);
    assert_eq!(rng.standard_normal(3), expected);
    Ok(())
}

/// The sums of products are not computed in the same order as by the BLAS
/// library that NumPy uses, hence the tolerance.
#[test]
fn multivariate_normal() -> Result<()> {
    let mean = [1.0, -2.0, 0.5];
    let cov = [4.0, 1.0, 0.5, 1.0, 3.0, -0.25, 0.5, -0.25, 2.0];
    let svd = CovarianceFactors::Svd {
        u: &[
            -0.8574194631902559,
            0.3696108014971215,
            -0.35807781215706286,
            -0.5017502762166962,
            -0.75504774447908,
            0.422077675165986,
            -0.11436137660505212,
            0.5415632548222876,
            0.8328449534981212,
        ],
        s: &[4.651875760365377, 2.6897944672980354, 1.6583297723365864],
        vh: &[
            -0.8574194631902562,
            -0.5017502762166961,
            -0.11436137660505209,
            0.3696108014971214,
            -0.7550477444790797,
            0.5415632548222875,
            -0.3580778121570629,
            0.42207767516598627,
            0.8328449534981209,
        ],
    };
    let eigh = CovarianceFactors::Eigh {
        w: &[1.6583297723365855, 2.689794467298034, 4.651875760365377],
        v: &[
            -0.3580778121570632,
            -0.3696108014971208,
            -0.8574194631902563,
            0.4220776751659872,
            0.7550477444790794,
            -0.5017502762166957,
            0.8328449534981206,
            -0.5415632548222884,
            -0.11436137660505226,
        ],
    };
    let cholesky = CovarianceFactors::Cholesky {
        l: &[
            2.0,
            0.0,
            0.0,
            0.5,
            1.6583123951777,
            0.0,
            0.25,
            -0.22613350843332272,
            1.3734495390671027,
        ],
    };
    let close = |drawn: &[f64], expected: [f64; 6]| {
        let mut pairs = drawn.iter().zip(expected);
        assert!(
            pairs.all(|(a, b)| (a - b).abs() < 1e-13),
            "{drawn:?} {expected:?}"
        );
    };
    for (factors, expected) in [
        (
            svd,
            [
                1.196282054531765,
                -3.0551304016207634,
                3.0128085647940415,
                2.0062734686689065,
                -1.3654225847674364,
                -0.20440702534289923,
            ],
        ),
        (
            eigh,
            [
                -2.1049004294178753,
                -1.6229835583953331,
                -0.9731361945448043,
                2.3912280798574326,
                -2.0756249987679682,
                0.34743103318297974,
            ],
        ),
        (
            cholesky,
            [
                1.0683855345063684,
                0.27198258403499054,
                1.883156310809037,
                -0.020614153575335026,
                -2.7492800720466946,
                -0.28453145507728783,
            ],
        ),
    ] {
        assert!(factors.is_positive_semidefinite(&cov, 1e-8));
        let drawn = default_rng(11).multivariate_normal(&mean, &factors.factor(), 2);
        close(&drawn, expected);
    }
    let mut rng = RandomState::seeded(11)?;
    close(
        &rng.multivariate_normal(&mean, &svd.legacy_factor(), 2),
        [
            -2.1852374730364637,
            -3.8023619040069923,
            -0.7053029532105826,
            6.049148291091343,
            0.7079107171145784,
            0.804294738692192,
        ],
    );
    Ok(())
}
