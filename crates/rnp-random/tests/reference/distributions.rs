//! Every distribution of `Generator` and `RandomState`: `distributions.txt`.

use crate::fixtures::{Drawn, bit_generator, check, list, same_math_library};
use rnp_random::{BitGen, Generator, RandomState, Result};

/// Calls a method by name with the arguments in the text `args`.
macro_rules! call {
    ($rng:ident, $name:expr, $args:expr, $n:expr;
     plain $($plain:ident)+;
     doubles $($method:ident($($i:literal)+))+;
     $($special:tt)*) => {
        match $name {
            $(stringify!($plain) => $rng.$plain($n).into(),)+
            $(stringify!($method) => {
                let x = list::<f64>($args);
                $rng.$method($(x[$i],)+ $n)?.into()
            })+
            "binomial" => {
                let (trials, p) = $args.split_once(',').unwrap();
                $rng.binomial(trials.parse().unwrap(), p.parse().unwrap(), $n)?.into()
            }
            "hypergeometric" => {
                let x = list::<i64>($args);
                $rng.hypergeometric(x[0], x[1], x[2], $n)?.into()
            }
            $($special)*
            name => panic!("unknown distribution {name}"),
        }
    };
    // The distributions that both classes have in this form.
    ($rng:ident, $name:expr, $args:expr, $n:expr; $($special:tt)*) => {
        call!($rng, $name, $args, $n;
            plain random standard_normal standard_exponential standard_cauchy;
            doubles standard_gamma(0) gamma(0 1) exponential(0) normal(0 1)
                lognormal(0 1) beta(0 1) chisquare(0) f(0 1) pareto(0) weibull(0)
                power(0) laplace(0 1) gumbel(0 1) logistic(0 1) rayleigh(0)
                standard_t(0) noncentral_chisquare(0 1) noncentral_f(0 1 2)
                wald(0 1) vonmises(0 1) triangular(0 1 2) uniform(0 1) poisson(0)
                geometric(0) zipf(0) logseries(0) negative_binomial(0 1);
            $($special)*)
    };
}

fn generator<B: BitGen>(rng: &mut Generator<B>, name: &str, args: &str, n: usize) -> Result<Drawn> {
    Ok(call!(rng, name, args, n;
        "random_f32" => rng.random_f32(n).into(),
        "standard_normal_f32" => rng.standard_normal_f32(n).into(),
        "standard_exponential_f32" => rng.standard_exponential_f32(n).into(),
        "standard_exponential_inv" => rng.standard_exponential_inv(n).into(),
        "standard_exponential_inv_f32" => rng.standard_exponential_inv_f32(n).into(),
        "standard_gamma_f32" => rng.standard_gamma_f32(args.parse().unwrap(), n)?.into(),
    ))
}

fn random_state(rng: &mut RandomState, name: &str, args: &str, n: usize) -> Result<Drawn> {
    Ok(call!(rng, name, args, n;
        "tomaxint" => rng.tomaxint(n).into(),
    ))
}

#[test]
fn distributions() {
    let same_libm = same_math_library();
    let mut lines = 0;
    for line in include_str!("../data/distributions.txt").lines().skip(1) {
        lines += 1;
        // What a double out of range becomes when it is cast to an integer
        // depends on the processor, also in NumPy.
        if cfg!(not(target_arch = "x86_64")) && line.contains("-9223372036854775808") {
            continue;
        }
        let fields: Vec<&str> = line.split(' ').collect();
        let [api, kind, seed, name, args, n, ref expected @ ..] = fields[..] else {
            panic!("malformed line {line}")
        };
        let (seed, n) = (seed.parse().unwrap(), n.parse().unwrap());
        if api == "Generator" {
            let mut rng = Generator::new(bit_generator(kind, seed));
            let outcome = generator(&mut rng, name, args, n);
            let tail = [rng.bit_generator_mut().next_raw()];
            check(line, expected, outcome, &tail, same_libm);
        } else {
            let mut rng = RandomState::seeded(seed).unwrap();
            let outcome = random_state(&mut rng, name, args, n);
            let state = rng.state_mut();
            let tail = [
                state.bit_generator.next_raw(),
                state.has_gauss as u64,
                state.gauss.to_bits(),
            ];
            check(line, expected, outcome, &tail, same_libm);
        }
    }
    assert_eq!(lines, 344);
}
