//! `np.random`: random numbers.

use np::random::{
    CheckValid, Choice, CovarianceMethod, Draw, ExponentialMethod, Generator,
    MultivariateHypergeometric, MultivariateNormal, SampleMethod, default_rng,
};
use rustynumpy as np;

/// The generator that the variable `rng` stands for in Python.
fn generator() -> Generator {
    default_rng(12345).unwrap()
}

// Each number depends on all calls before it, so that these tests also compare the states.

#[test]
fn distributions() {
    let t = test!(distributions);
    let mut rng = generator();
    let a = t.given("a = np.array([0.5, 1.0, 12.5])");
    let b = t.given("b = np.array([[0.25], [50.0]])");
    let z = t.given("z = np.array([1.5, 2.0, 5.0])");
    let p = t.given("p = np.array([0.1, 0.5, 0.95])");
    let n = t.given("n = np.array([5, 12, 200])");

    t.check("rng.beta(1.5, 3.0)", rng.beta(1.5, 3.0, ()));
    t.check("rng.beta(1.5, 3.0, (2, 3))", rng.beta(1.5, 3.0, (2, 3)));
    t.check("rng.beta(a, 3.0)", rng.beta(&a, 3.0, ()));
    t.check("rng.beta(0.5, b)", rng.beta(0.5, &b, ()));
    t.check("rng.beta(0.5, b, (2, 3))", rng.beta(0.5, &b, (2, 3)));

    t.check("rng.exponential(1.5)", rng.exponential(1.5, ()));
    t.check("rng.exponential(1.5, (2, 3))", rng.exponential(1.5, (2, 3)));
    t.check("rng.exponential(a)", rng.exponential(&a, ()));
    t.check("rng.exponential(a, (2, 3))", rng.exponential(&a, (2, 3)));

    t.check("rng.normal(2.0, 1.5)", rng.normal(2.0, 1.5, ()));
    t.check("rng.normal(2.0, 1.5, (2, 3))", rng.normal(2.0, 1.5, (2, 3)));
    t.check("rng.normal(2.0, a)", rng.normal(2.0, &a, ()));
    t.check("rng.normal(b, 0.5)", rng.normal(&b, 0.5, ()));
    t.check("rng.normal(b, 0.5, (2, 3))", rng.normal(&b, 0.5, (2, 3)));

    t.check("rng.gamma(1.5, 2.0)", rng.gamma(1.5, 2.0, ()));
    t.check("rng.gamma(1.5, 2.0, (2, 3))", rng.gamma(1.5, 2.0, (2, 3)));
    t.check("rng.gamma(a, 2.0)", rng.gamma(&a, 2.0, ()));
    t.check("rng.gamma(b, 2.0)", rng.gamma(&b, 2.0, ()));
    t.check("rng.gamma(b, 2.0, (2, 3))", rng.gamma(&b, 2.0, (2, 3)));

    t.check("rng.f(1.5, 3.0)", rng.f(1.5, 3.0, ()));
    t.check("rng.f(1.5, 3.0, (2, 3))", rng.f(1.5, 3.0, (2, 3)));
    t.check("rng.f(a, 3.0)", rng.f(&a, 3.0, ()));
    t.check("rng.f(2.0, b)", rng.f(2.0, &b, ()));
    t.check("rng.f(2.0, b, (2, 3))", rng.f(2.0, &b, (2, 3)));

    t.check(
        "rng.noncentral_f(1.5, 3.0, 2.5)",
        rng.noncentral_f(1.5, 3.0, 2.5, ()),
    );
    t.check(
        "rng.noncentral_f(1.5, 3.0, 2.5, (2, 3))",
        rng.noncentral_f(1.5, 3.0, 2.5, (2, 3)),
    );
    t.check(
        "rng.noncentral_f(a, 3.0, 2.5)",
        rng.noncentral_f(&a, 3.0, 2.5, ()),
    );
    t.check(
        "rng.noncentral_f(2.0, b, a)",
        rng.noncentral_f(2.0, &b, &a, ()),
    );
    t.check(
        "rng.noncentral_f(2.0, b, a, (2, 3))",
        rng.noncentral_f(2.0, &b, &a, (2, 3)),
    );

    t.check("rng.chisquare(1.5)", rng.chisquare(1.5, ()));
    t.check("rng.chisquare(1.5, (2, 3))", rng.chisquare(1.5, (2, 3)));
    t.check("rng.chisquare(a)", rng.chisquare(&a, ()));
    t.check("rng.chisquare(a, (2, 3))", rng.chisquare(&a, (2, 3)));

    t.check(
        "rng.noncentral_chisquare(1.5, 3.0)",
        rng.noncentral_chisquare(1.5, 3.0, ()),
    );
    t.check(
        "rng.noncentral_chisquare(1.5, 3.0, (2, 3))",
        rng.noncentral_chisquare(1.5, 3.0, (2, 3)),
    );
    t.check(
        "rng.noncentral_chisquare(a, 3.0)",
        rng.noncentral_chisquare(&a, 3.0, ()),
    );
    t.check(
        "rng.noncentral_chisquare(0.5, b)",
        rng.noncentral_chisquare(0.5, &b, ()),
    );
    t.check(
        "rng.noncentral_chisquare(0.5, b, (2, 3))",
        rng.noncentral_chisquare(0.5, &b, (2, 3)),
    );

    t.check("rng.standard_cauchy()", rng.standard_cauchy(()));
    t.check("rng.standard_cauchy((2, 3))", rng.standard_cauchy((2, 3)));

    t.check("rng.standard_t(1.5)", rng.standard_t(1.5, ()));
    t.check("rng.standard_t(1.5, (2, 3))", rng.standard_t(1.5, (2, 3)));
    t.check("rng.standard_t(a)", rng.standard_t(&a, ()));
    t.check("rng.standard_t(a, (2, 3))", rng.standard_t(&a, (2, 3)));

    t.check("rng.vonmises(1.0, 1.5)", rng.vonmises(1.0, 1.5, ()));
    t.check(
        "rng.vonmises(1.0, 1.5, (2, 3))",
        rng.vonmises(1.0, 1.5, (2, 3)),
    );
    t.check("rng.vonmises(1.0, a)", rng.vonmises(1.0, &a, ()));
    t.check("rng.vonmises(b, 100.0)", rng.vonmises(&b, 100.0, ()));
    t.check(
        "rng.vonmises(b, 100.0, (2, 3))",
        rng.vonmises(&b, 100.0, (2, 3)),
    );

    t.check("rng.pareto(1.5)", rng.pareto(1.5, ()));
    t.check("rng.pareto(1.5, (2, 3))", rng.pareto(1.5, (2, 3)));
    t.check("rng.pareto(a)", rng.pareto(&a, ()));
    t.check("rng.pareto(a, (2, 3))", rng.pareto(&a, (2, 3)));

    t.check("rng.weibull(1.5)", rng.weibull(1.5, ()));
    t.check("rng.weibull(1.5, (2, 3))", rng.weibull(1.5, (2, 3)));
    t.check("rng.weibull(a)", rng.weibull(&a, ()));
    t.check("rng.weibull(a, (2, 3))", rng.weibull(&a, (2, 3)));

    t.check("rng.power(1.5)", rng.power(1.5, ()));
    t.check("rng.power(1.5, (2, 3))", rng.power(1.5, (2, 3)));
    t.check("rng.power(a)", rng.power(&a, ()));
    t.check("rng.power(a, (2, 3))", rng.power(&a, (2, 3)));

    t.check("rng.laplace(1.0, 1.5)", rng.laplace(1.0, 1.5, ()));
    t.check(
        "rng.laplace(1.0, 1.5, (2, 3))",
        rng.laplace(1.0, 1.5, (2, 3)),
    );
    t.check("rng.laplace(1.0, a)", rng.laplace(1.0, &a, ()));
    t.check("rng.laplace(b, 0.5)", rng.laplace(&b, 0.5, ()));
    t.check("rng.laplace(b, 0.5, (2, 3))", rng.laplace(&b, 0.5, (2, 3)));

    t.check("rng.gumbel(1.0, 1.5)", rng.gumbel(1.0, 1.5, ()));
    t.check("rng.gumbel(1.0, 1.5, (2, 3))", rng.gumbel(1.0, 1.5, (2, 3)));
    t.check("rng.gumbel(1.0, a)", rng.gumbel(1.0, &a, ()));
    t.check("rng.gumbel(b, 0.5)", rng.gumbel(&b, 0.5, ()));
    t.check("rng.gumbel(b, 0.5, (2, 3))", rng.gumbel(&b, 0.5, (2, 3)));

    t.check("rng.logistic(1.0, 1.5)", rng.logistic(1.0, 1.5, ()));
    t.check(
        "rng.logistic(1.0, 1.5, (2, 3))",
        rng.logistic(1.0, 1.5, (2, 3)),
    );
    t.check("rng.logistic(1.0, a)", rng.logistic(1.0, &a, ()));
    t.check("rng.logistic(b, 0.5)", rng.logistic(&b, 0.5, ()));
    t.check(
        "rng.logistic(b, 0.5, (2, 3))",
        rng.logistic(&b, 0.5, (2, 3)),
    );

    t.check("rng.lognormal(1.0, 1.5)", rng.lognormal(1.0, 1.5, ()));
    t.check(
        "rng.lognormal(1.0, 1.5, (2, 3))",
        rng.lognormal(1.0, 1.5, (2, 3)),
    );
    t.check("rng.lognormal(1.0, a)", rng.lognormal(1.0, &a, ()));
    t.check("rng.lognormal(b, 0.5)", rng.lognormal(&b, 0.5, ()));
    t.check(
        "rng.lognormal(b, 0.5, (2, 3))",
        rng.lognormal(&b, 0.5, (2, 3)),
    );

    t.check("rng.rayleigh(1.5)", rng.rayleigh(1.5, ()));
    t.check("rng.rayleigh(1.5, (2, 3))", rng.rayleigh(1.5, (2, 3)));
    t.check("rng.rayleigh(a)", rng.rayleigh(&a, ()));
    t.check("rng.rayleigh(a, (2, 3))", rng.rayleigh(&a, (2, 3)));

    t.check("rng.wald(1.5, 3.0)", rng.wald(1.5, 3.0, ()));
    t.check("rng.wald(1.5, 3.0, (2, 3))", rng.wald(1.5, 3.0, (2, 3)));
    t.check("rng.wald(a, 3.0)", rng.wald(&a, 3.0, ()));
    t.check("rng.wald(2.5, b)", rng.wald(2.5, &b, ()));
    t.check("rng.wald(2.5, b, (2, 3))", rng.wald(2.5, &b, (2, 3)));

    t.check("rng.poisson(1.5)", rng.poisson(1.5, ()));
    t.check("rng.poisson(1.5, (2, 3))", rng.poisson(1.5, (2, 3)));
    t.check("rng.poisson(a)", rng.poisson(&a, ()));
    t.check("rng.poisson(a, (2, 3))", rng.poisson(&a, (2, 3)));

    t.check("rng.zipf(2.5)", rng.zipf(2.5, ()));
    t.check("rng.zipf(2.5, (2, 3))", rng.zipf(2.5, (2, 3)));
    t.check("rng.zipf(z)", rng.zipf(&z, ()));
    t.check("rng.zipf(z, (2, 3))", rng.zipf(&z, (2, 3)));

    t.check("rng.geometric(0.3)", rng.geometric(0.3, ()));
    t.check("rng.geometric(0.3, (2, 3))", rng.geometric(0.3, (2, 3)));
    t.check("rng.geometric(p)", rng.geometric(&p, ()));
    t.check("rng.geometric(p, (2, 3))", rng.geometric(&p, (2, 3)));

    t.check("rng.logseries(0.3)", rng.logseries(0.3, ()));
    t.check("rng.logseries(0.3, (2, 3))", rng.logseries(0.3, (2, 3)));
    t.check("rng.logseries(p)", rng.logseries(&p, ()));
    t.check("rng.logseries(p, (2, 3))", rng.logseries(&p, (2, 3)));

    t.check("rng.binomial(20, 0.3)", rng.binomial(20, 0.3, ()));
    t.check(
        "rng.binomial(20, 0.3, (2, 3))",
        rng.binomial(20, 0.3, (2, 3)),
    );
    t.check("rng.binomial(20, p)", rng.binomial(20, &p, ()));
    t.check("rng.binomial(n, 0.3)", rng.binomial(&n, 0.3, ()));
    t.check("rng.binomial(n, p)", rng.binomial(&n, &p, ()));
    t.check("rng.binomial(n, p, (2, 3))", rng.binomial(&n, &p, (2, 3)));

    t.check(
        "rng.negative_binomial(1.5, 0.4)",
        rng.negative_binomial(1.5, 0.4, ()),
    );
    t.check(
        "rng.negative_binomial(1.5, 0.4, (2, 3))",
        rng.negative_binomial(1.5, 0.4, (2, 3)),
    );
    t.check(
        "rng.negative_binomial(a, 0.4)",
        rng.negative_binomial(&a, 0.4, ()),
    );
    t.check(
        "rng.negative_binomial(n, p)",
        rng.negative_binomial(&n, &p, ()),
    );
    t.check(
        "rng.negative_binomial(n, p, (2, 3))",
        rng.negative_binomial(&n, &p, (2, 3)),
    );

    t.check(
        "rng.hypergeometric(25, 40, 8)",
        rng.hypergeometric(25, 40, 8, ()),
    );
    t.check(
        "rng.hypergeometric(25, 40, 8, (2, 3))",
        rng.hypergeometric(25, 40, 8, (2, 3)),
    );
    t.check(
        "rng.hypergeometric(n, 40, 8)",
        rng.hypergeometric(&n, 40, 8, ()),
    );
    t.check(
        "rng.hypergeometric(30, n, 3)",
        rng.hypergeometric(30, &n, 3, ()),
    );
    t.check(
        "rng.hypergeometric(30, n, 3, (2, 3))",
        rng.hypergeometric(30, &n, 3, (2, 3)),
    );

    t.check("rng.uniform(-1.5, 1.5)", rng.uniform(-1.5, 1.5, ()));
    t.check(
        "rng.uniform(-1.5, 1.5, (2, 3))",
        rng.uniform(-1.5, 1.5, (2, 3)),
    );
    t.check("rng.uniform(-1.5, a)", rng.uniform(-1.5, &a, ()));
    t.check("rng.uniform(b, 100.0)", rng.uniform(&b, 100.0, ()));
    t.check(
        "rng.uniform(b, 100.0, (2, 3))",
        rng.uniform(&b, 100.0, (2, 3)),
    );

    t.check(
        "rng.triangular(-1.0, 0.75, 60.0)",
        rng.triangular(-1.0, 0.75, 60.0, ()),
    );
    t.check(
        "rng.triangular(-1.0, 0.75, 60.0, (2, 3))",
        rng.triangular(-1.0, 0.75, 60.0, (2, 3)),
    );
    t.check(
        "rng.triangular(-1.0, b, 60.0)",
        rng.triangular(-1.0, &b, 60.0, ()),
    );
    t.check(
        "rng.triangular(0.0, 0.5, a)",
        rng.triangular(0.0, 0.5, &a, ()),
    );
    t.check(
        "rng.triangular(0.0, 0.5, a, (2, 3))",
        rng.triangular(0.0, 0.5, &a, (2, 3)),
    );
}

#[test]
fn precision() {
    let t = test!(precision);
    let mut rng = generator();
    let single = || Draw::new().dtype(np::float32);
    let five = || single().size(5);
    t.check("rng.random()", rng.random(()));
    t.check("rng.random((2, 3))", rng.random((2, 3)));
    t.check("rng.random(5, 'f4')", rng.random(five()));
    t.check("rng.random((), 'f8')", rng.random(Draw::new().dtype("f8")));
    t.check("rng.random((2, 0))", rng.random((2, 0)));
    t.check("rng.standard_normal()", rng.standard_normal(()));
    t.check("rng.standard_normal(5)", rng.standard_normal(5));
    t.check("rng.standard_normal(5, 'f4')", rng.standard_normal(five()));
    t.check("rng.standard_exponential()", rng.standard_exponential(()));
    t.check("rng.standard_exponential(5)", rng.standard_exponential(5));
    t.check(
        "rng.standard_exponential(5, 'f4')",
        rng.standard_exponential(five()),
    );
    let inverse = Draw::new().method(ExponentialMethod::Inv);
    t.check(
        "rng.standard_exponential((), method='inv')",
        rng.standard_exponential(inverse.clone()),
    );
    t.check(
        "rng.standard_exponential(5, method='inv')",
        rng.standard_exponential(inverse.size(5)),
    );
    t.check(
        "rng.standard_exponential(5, 'f4', 'inv')",
        rng.standard_exponential(five().method(ExponentialMethod::Inv)),
    );
    let a = t.given("a = np.array([0.5, 1.0, 12.5])");
    t.check("rng.standard_gamma(2.0)", rng.standard_gamma(2.0, ()));
    t.check("rng.standard_gamma(0.7, 5)", rng.standard_gamma(0.7, 5));
    t.check("rng.standard_gamma(a)", rng.standard_gamma(&a, ()));
    t.check(
        "rng.standard_gamma(a, (2, 3))",
        rng.standard_gamma(&a, (2, 3)),
    );
    t.check(
        "rng.standard_gamma(2.0, (), 'f4')",
        rng.standard_gamma(2.0, single()),
    );
    t.check(
        "rng.standard_gamma(0.7, 5, 'f4')",
        rng.standard_gamma(0.7, five()),
    );
    t.check(
        "rng.standard_gamma(a, (2, 3), 'f4')",
        rng.standard_gamma(&a, single().size((2, 3))),
    );
    t.check("rng.random(3, 'f4')", rng.random(single().size(3)));

    t.fails(
        "rng.random(3, 'i4')",
        rng.random(Draw::new().size(3).dtype("i4")),
    );
    t.fails(
        "rng.standard_normal(3, 'f2')",
        rng.standard_normal(Draw::new().size(3).dtype("f2")),
    );
    t.fails("rng.standard_gamma(-1.0)", rng.standard_gamma(-1.0, ()));
    t.fails(
        "rng.standard_gamma(-1.0, 2, 'f4')",
        rng.standard_gamma(-1.0, single().size(2)),
    );
    t.fails(
        "rng.random(2, endpoint=True)",
        rng.random(Draw::new().size(2).endpoint(true)),
    );
    t.fails(
        "rng.random(2, method='inv')",
        rng.random(Draw::new().size(2).method(ExponentialMethod::Inv)),
    );
    t.fails("rng.random(-1)", rng.random(-1));
}

#[test]
fn parameters() {
    let t = test!(parameters);
    let mut rng = generator();
    let zero = t.given("zero = np.array(2.5)");
    let floats = t.given("floats = np.array([0.5, 3], dtype='f4')");
    let integers = t.given("integers = np.array([[1], [4]], dtype='u1')");
    let swapped = t.given("swapped = np.array([0.5, 3], dtype='>f8')");
    let empty = t.given("empty = np.zeros((0, 2))");
    t.check(
        "rng.normal(zero, 1)",
        rng.normal(&zero, 1, 1).map(|a| a.at::<f64>(0)),
    );
    t.check("rng.normal([1, 2], 3)", rng.normal([1, 2], 3, ()));
    t.check(
        "rng.normal([[1, 2]], [3, 4.5])",
        rng.normal([[1, 2]], [3.0, 4.5], ()),
    );
    t.check(
        "rng.normal(floats, integers)",
        rng.normal(&floats, &integers, ()),
    );
    t.check(
        "rng.normal(floats, True)",
        rng.normal(&floats, np::array(true), ()),
    );
    t.check(
        "rng.normal(swapped, swapped)",
        rng.normal(&swapped, &swapped, ()),
    );
    t.check(
        "rng.normal(swapped[::-1], 1)",
        rng.normal(swapped.get(np::s![..;-1]).unwrap(), 1, ()),
    );
    t.check("rng.normal(integers.T, 1)", rng.normal(integers.t(), 1, ()));
    t.check("rng.normal(empty, 1)", rng.normal(&empty, 1, ()));
    t.check("rng.normal(np.nan, 1)", rng.normal(np::nan, 1, ()));
    t.check(
        "rng.poisson(integers, (3, 2, 2))",
        rng.poisson(&integers, (3, 2, 2)),
    );
    t.check(
        "rng.binomial([5, 10], 0.5, (3, 2))",
        rng.binomial([5, 10], 0.5, (3, 2)),
    );
    t.check(
        "rng.binomial(integers, floats / 3)",
        rng.binomial(&integers, &floats / 3.0f32, ()),
    );
    t.check("rng.uniform([0, 1], 2)", rng.uniform([0, 1], 2, ()));
    t.check("rng.binomial(5.9, 0.5)", rng.binomial(5.9, 0.5, ()));
    t.check(
        "rng.binomial([5.9, 7], 0.5)",
        rng.binomial([5.9, 7.0], 0.5, ()),
    );
    t.check(
        "rng.hypergeometric([[5, 9]], 3.5, 2)",
        rng.hypergeometric([[5usize, 9]], 3.5, 2, ()),
    );
    t.check("rng.random()", rng.random(()));

    t.fails("rng.normal(0, -1)", rng.normal(0, -1, ()));
    t.fails("rng.normal(0, -0.0)", rng.normal(0, -0.0, ()));
    t.fails("rng.normal(0, [1, -1])", rng.normal(0, [1, -1], ()));
    t.check("rng.normal(0, np.nan)", rng.normal(0, np::nan, ()));
    t.fails(
        "rng.normal([1, 2], [1, 2, 3])",
        rng.normal([1, 2], [1, 2, 3], ()),
    );
    t.fails("rng.normal([1, 2], 1, 3)", rng.normal([1, 2], 1, 3));
    t.fails(
        "rng.normal([1, 2], 1, (2, 1))",
        rng.normal([1, 2], 1, (2, 1)),
    );
    t.fails("rng.normal([[1], [2]], 1, 2)", rng.normal([[1], [2]], 1, 2));
    t.fails(
        "rng.normal([1, 2], 1, ())",
        rng.normal([1, 2], 1, Vec::<usize>::new()),
    );
    t.fails("rng.normal(0, 1, (2, -1))", rng.normal(0, 1, (2, -1)));
    t.fails(
        "rng.normal(np.array([1j]), 1)",
        rng.normal(np::array([np::complex128::new(0.0, 1.0)]), 1, ()),
    );
    t.fails(
        "rng.normal(np.array(['a']), 1)",
        rng.normal(np::array(["a"]), 1, ()),
    );
    t.fails("rng.beta(0, 1)", rng.beta(0, 1, ()));
    t.fails("rng.beta(1, [0.0, 1])", rng.beta(1, [0.0, 1.0], ()));
    t.fails(
        "rng.binomial(np.array(5.5), 0.5)",
        rng.binomial(np::array(5.5), 0.5, ()),
    );
    t.fails("rng.binomial(np.nan, 0.5)", rng.binomial(np::nan, 0.5, ()));
    t.fails(
        "rng.binomial([5, np.inf], 0.5)",
        rng.binomial([5.0, np::inf], 0.5, ()),
    );
    t.fails(
        "rng.binomial([2**64 - 1], 0.5)",
        rng.binomial([u64::MAX], 0.5, ()),
    );
    t.fails(
        "rng.normal(0, 1, (2**40, 2**40))",
        rng.normal(0, 1, (1i64 << 40, 1i64 << 40)),
    );
    t.fails("rng.gamma([[1, 2]], 1, 2)", rng.gamma([[1, 2]], 1, 2));
    t.fails("rng.zipf(1.0)", rng.zipf(1.0, ()));
    t.fails("rng.geometric(0)", rng.geometric(0, ()));
    t.fails("rng.logseries(1)", rng.logseries(1, ()));
    t.fails("rng.poisson(-1)", rng.poisson(-1, ()));
    t.fails("rng.poisson(1e19)", rng.poisson(1e19, ()));
    t.fails("rng.poisson([1e19])", rng.poisson([1e19], ()));
    t.fails("rng.binomial(5, 1.5)", rng.binomial(5, 1.5, ()));
    t.fails("rng.binomial(-5, 0.5)", rng.binomial(-5, 0.5, ()));
    t.fails("rng.binomial([5, -5], 0.5)", rng.binomial([5, -5], 0.5, ()));
    t.fails(
        "rng.binomial([5, 5], np.nan)",
        rng.binomial([5, 5], np::nan, ()),
    );
    t.fails(
        "rng.binomial(np.array([5.5, 5]), 0.5)",
        rng.binomial(np::array([5.5, 5.0]), 0.5, ()),
    );
    t.fails(
        "rng.negative_binomial(0, 0.5)",
        rng.negative_binomial(0, 0.5, ()),
    );
    t.fails(
        "rng.negative_binomial(1, 0)",
        rng.negative_binomial(1, 0, ()),
    );
    t.fails(
        "rng.negative_binomial(1, [0.5, 1.5])",
        rng.negative_binomial(1, [0.5, 1.5], ()),
    );
    t.fails(
        "rng.negative_binomial(2**62, 0.1)",
        rng.negative_binomial(1i64 << 62, 0.1, ()),
    );
    t.fails(
        "rng.negative_binomial([2**62], 0.1)",
        rng.negative_binomial([1i64 << 62], 0.1, ()),
    );
    t.fails(
        "rng.hypergeometric(1, 2, 4)",
        rng.hypergeometric(1, 2, 4, ()),
    );
    t.fails(
        "rng.hypergeometric([1, 2], 2, 4)",
        rng.hypergeometric([1, 2], 2, 4, ()),
    );
    t.fails(
        "rng.hypergeometric(-1, 2, 1)",
        rng.hypergeometric(-1, 2, 1, ()),
    );
    t.fails(
        "rng.hypergeometric(10**9, 2, 1)",
        rng.hypergeometric(1_000_000_000, 2, 1, ()),
    );
    t.fails(
        "rng.hypergeometric(1, [2, 10**9], 1)",
        rng.hypergeometric(1, [2, 1_000_000_000], 1, ()),
    );
    t.fails("rng.uniform(1, 0)", rng.uniform(1, 0, ()));
    t.fails("rng.uniform(1, [0, 2])", rng.uniform(1, [0, 2], ()));
    t.fails("rng.uniform(0, np.inf)", rng.uniform(0, np::inf, ()));
    t.fails(
        "rng.uniform([0, 1], np.inf)",
        rng.uniform([0, 1], np::inf, ()),
    );
    t.fails("rng.triangular(2, 1, 3)", rng.triangular(2, 1, 3, ()));
    t.fails(
        "rng.triangular(1, [2, 4], 3)",
        rng.triangular(1, [2, 4], 3, ()),
    );
    t.fails("rng.triangular(1, 1, 1)", rng.triangular(1, 1, 1, ()));
    t.fails(
        "rng.uniform([1, 2], [1, 2, 3])",
        rng.uniform([1, 2], [1, 2, 3], ()),
    );
    t.fails(
        "rng.uniform([1, 2], [1, 4], 3)",
        rng.uniform([1, 2], [1, 4], 3),
    );
    t.fails(
        "rng.triangular([1, 2], [1, 2, 3], 4)",
        rng.triangular([1, 2], [1, 2, 3], 4, ()),
    );
    t.fails(
        "rng.negative_binomial([1, 2], [0.1, 0.2, 0.3])",
        rng.negative_binomial([1, 2], [0.1, 0.2, 0.3], ()),
    );
    t.fails(
        "rng.hypergeometric([1, 2], 2, [1, 1, 1])",
        rng.hypergeometric([1, 2], 2, [1, 1, 1], ()),
    );
    t.fails(
        "rng.binomial([1, 2], [0.1, 0.2, 0.3])",
        rng.binomial([1, 2], [0.1, 0.2, 0.3], ()),
    );
    t.fails(
        "rng.binomial(7, [0.1, 0.2], 3)",
        rng.binomial(7, [0.1, 0.2], 3),
    );
}

#[test]
fn integers() {
    let t = test!(integers);
    let mut rng = generator();
    let size = |dtype: &'static str| Draw::new().size(9).dtype(dtype);
    t.check("rng.integers(10)", rng.integers(10, ()));
    t.check("rng.integers(10, size=9)", rng.integers(10, 9));
    t.check("rng.integers(-5, 5, (3, 3))", rng.integers(-5..5, (3, 3)));
    t.check(
        "rng.integers(1, 6, 9, endpoint=True)",
        rng.integers(1..=6, 9),
    );
    t.check(
        "rng.integers(-2**63, 2**63 - 1, 9, endpoint=True)",
        rng.integers(i64::MIN..=i64::MAX, 9),
    );
    t.check("rng.integers(0, 2**40, 9)", rng.integers(0..1i64 << 40, 9));
    t.check("rng.integers(7, 8, 3)", rng.integers(7..8, 3));
    t.check("rng.integers(0, 2, 9, bool)", rng.integers(0..2, size("?")));
    t.check(
        "rng.integers(-3, 100, 9, 'i1')",
        rng.integers(-3..100, size("i1")),
    );
    t.check(
        "rng.integers(0, 256, 9, 'u1')",
        rng.integers(0..256, size("u1")),
    );
    t.check(
        "rng.integers(-3, 1000, 9, 'i2')",
        rng.integers(-3..1000, size("i2")),
    );
    t.check(
        "rng.integers(0, 65535, 9, 'u2')",
        rng.integers(0..65535, size("u2")),
    );
    t.check(
        "rng.integers(-3, 100000, 9, 'i4')",
        rng.integers(-3..100000, size("i4")),
    );
    t.check(
        "rng.integers(0, 2**32, 9, 'u4')",
        rng.integers(0..1i64 << 32, size("u4")),
    );
    t.check(
        "rng.integers(3, 2**64, 9, 'u8')",
        rng.integers(3..=u64::MAX, size("u8")),
    );
    t.check(
        "rng.integers(0, 100, dtype='u2')[None]",
        rng.integers(0..100, Draw::new().size(1).dtype("u2")),
    );
    t.check("rng.integers(0, 0, 0)", rng.integers(0..0, 0));

    let low = t.given("low = np.array([0, 10, 100])");
    let high = t.given("high = np.array([[5], [1000]], dtype='u8') + np.uint64(200)");
    t.check("rng.integers(low, high)", rng.integers((&low, &high), ()));
    t.check(
        "rng.integers(low, 200, (2, 3))",
        rng.integers((&low, 200), (2, 3)),
    );
    t.check("rng.integers(0, low + 1)", rng.integers((0, &low + 1), ()));
    t.check("rng.integers(low + 1)", rng.integers(&low + 1, ()));
    t.check(
        "rng.integers(low, 120, endpoint=True)",
        rng.integers((&low, 120), Draw::new().endpoint(true)),
    );
    t.check(
        "rng.integers([0, 1], [100, 200], (4, 2), 'u1')",
        rng.integers(([0, 1], [100, 200]), Draw::new().size((4, 2)).dtype("u1")),
    );
    t.check(
        "rng.integers([0, 0], [1, 2], (4, 2), bool)",
        rng.integers(([0, 0], [1, 2]), Draw::new().size((4, 2)).dtype(np::bool_)),
    );
    t.check(
        "rng.integers([[0], [1]], [5, 2], 2)",
        rng.integers(([[0], [1]], [5, 2]), 2),
    );
    t.check(
        "rng.integers([0.9, 1.1], 5.5)",
        rng.integers(([0.9, 1.1], 5.5), ()),
    );
    t.check("rng.random()", rng.random(()));

    t.fails("rng.integers(5, 5)", rng.integers(5..5, ()));
    t.fails(
        "rng.integers(5, 4, endpoint=True)",
        rng.integers((5, 4), Draw::new().endpoint(true)),
    );
    t.fails("rng.integers(0)", rng.integers(0, ()));
    t.fails(
        "rng.integers(0, 300, 2, 'u1')",
        rng.integers(0..300, size("u1")),
    );
    t.fails(
        "rng.integers(-1, 30, 2, 'u1')",
        rng.integers(-1..30, size("u1")),
    );
    t.fails("rng.integers([0, 5], 5)", rng.integers(([0, 5], 5), ()));
    t.fails(
        "rng.integers([0, -1], 5, dtype='u4')",
        rng.integers(([0, -1], 5), Draw::new().dtype("u4")),
    );
    t.fails(
        "rng.integers([0, 1], [2, 2, 2])",
        rng.integers(([0, 1], [2, 2, 2]), ()),
    );
    t.fails("rng.integers([0, 1], 2, 3)", rng.integers(([0, 1], 2), 3));
    t.fails(
        "rng.integers(0, 5, 2, 'f8')",
        rng.integers(0..5, size("f8")),
    );
    t.fails(
        "rng.integers(0, 5, 2, '>i4')",
        rng.integers(0..5, size(">i4")),
    );
    t.fails("rng.integers(0, 5, -2)", rng.integers(0..5, -2));
}

#[test]
fn choices() {
    let t = test!(choices);
    let mut rng = generator();
    let a = t.given("a = np.arange(24).reshape(4, 6)");
    let p = t.given("p = np.array([0.1, 0.0, 0.2, 0.3, 0.4])");
    let unique = || Choice::new().replace(false);
    t.check("rng.choice(5)", rng.choice(5, ()));
    t.check("rng.choice(5, 3)", rng.choice(5, 3));
    t.check("rng.choice(5, (2, 3))", rng.choice(5, (2, 3)));
    t.check(
        "rng.choice(['x', 'yy', 'z'], 4)",
        rng.choice(["x", "yy", "z"], 4),
    );
    t.check(
        "rng.choice(['x', 'yy', 'z'])",
        rng.choice(["x", "yy", "z"], ()).map(|a| a.item::<String>()),
    );
    t.check("rng.choice(a)", rng.choice(&a, ()));
    t.check("rng.choice(a, 2)", rng.choice(&a, 2));
    t.check(
        "rng.choice(a, (2, 2), axis=1)",
        rng.choice(&a, Choice::new().size((2, 2)).axis(1)),
    );
    t.check(
        "rng.choice(a, axis=-1)",
        rng.choice(&a, Choice::new().axis(-1)),
    );
    t.check(
        "rng.choice(5, 3, replace=False)",
        rng.choice(5, unique().size(3)),
    );
    t.check(
        "rng.choice(5, (2, 2), False)",
        rng.choice(5, unique().size((2, 2))),
    );
    t.check(
        "rng.choice(5, 3, replace=False, shuffle=False)",
        rng.choice(5, unique().size(3).shuffle(false)),
    );
    t.check(
        "rng.choice(20000, 900, False)",
        rng.choice(20000, unique().size(900)),
    );
    t.check(
        "rng.choice(20000, 5, False)",
        rng.choice(20000, unique().size(5)),
    );
    t.check(
        "rng.choice(5, 7, p=p)",
        rng.choice(5, Choice::new().size(7).p(&p)),
    );
    t.check("rng.choice(5, p=p)", rng.choice(5, Choice::new().p(&p)));
    t.check(
        "rng.choice(5, 4, False, p)",
        rng.choice(5, unique().size(4).p(&p)),
    );
    t.check(
        "rng.choice(5, 7, p=np.full(5, 0.2, 'f4'))",
        rng.choice(5, Choice::new().size(7).p(np::full(5, 0.2, "f4").unwrap())),
    );
    t.check("rng.choice(0, 0)", rng.choice(0, 0));
    t.check("rng.choice([], 0)", rng.choice(Vec::<f64>::new(), 0));
    t.check("rng.random()", rng.random(()));

    t.fails("rng.choice(0)", rng.choice(0, ()));
    t.fails("rng.choice(-3, 2)", rng.choice(-3, 2));
    t.fails("rng.choice([])", rng.choice(Vec::<f64>::new(), ()));
    t.fails_with(
        "rng.choice(2.5)",
        rng.choice(2.5, ()),
        "ValueError: a must be a sequence or an integer, not float64",
    );
    t.fails("rng.choice(3, 4, False)", rng.choice(3, unique().size(4)));
    t.fails(
        "rng.choice(5, 5, False, p)",
        rng.choice(5, unique().size(5).p(&p)),
    );
    t.fails("rng.choice(4, p=p)", rng.choice(4, Choice::new().p(&p)));
    t.fails(
        "rng.choice(5, p=p * 2)",
        rng.choice(5, Choice::new().p(&p * 2.0)),
    );
    t.fails(
        "rng.choice(2, p=[-0.5, 1.5])",
        rng.choice(2, Choice::new().p([-0.5, 1.5])),
    );
    t.fails(
        "rng.choice(2, p=[np.nan, 1])",
        rng.choice(2, Choice::new().p([np::nan, 1.0])),
    );
    t.fails(
        "rng.choice(2, p=[[0.5, 0.5]])",
        rng.choice(2, Choice::new().p([[0.5, 0.5]])),
    );
    t.fails("rng.choice(5, -1)", rng.choice(5, -1));
}

#[test]
fn orders() {
    let t = test!(orders);
    let mut rng = generator();
    let a = t.given("a = np.arange(24.0).reshape(4, 6)");
    let words = t.given("words = np.array(['a', 'bcd', '', 'ef'])");
    let deep = t.given("deep = np.arange(24, dtype='i2').reshape(2, 3, 4)");
    t.check("rng.permutation(6)", rng.permutation(6, ()));
    t.check("rng.permutation(0)", rng.permutation(0, ()));
    t.check("rng.permutation([3, 1, 2])", rng.permutation([3, 1, 2], ()));
    t.check("rng.permutation(a)", rng.permutation(&a, ()));
    t.check("rng.permutation(a, 1)", rng.permutation(&a, 1));
    t.check("rng.permutation(a, axis=-1)", rng.permutation(&a, -1));
    t.check("rng.permutation(a.T)", rng.permutation(a.t(), ()));
    t.check("rng.permutation(words)", rng.permutation(&words, ()));
    t.check("rng.permutation(deep, 2)", rng.permutation(&deep, 2));

    t.check("rng.permuted(a)", rng.permuted(&a, ()));
    t.check("rng.permuted(a, axis=0)", rng.permuted(&a, 0));
    t.check("rng.permuted(a, axis=1)", rng.permuted(&a, 1));
    t.check("rng.permuted(a.T)", rng.permuted(a.t(), ()));
    t.check("rng.permuted(a.T, axis=0)", rng.permuted(a.t(), 0));
    t.check(
        "rng.permuted(a[:, ::2])",
        rng.permuted(a.get(np::s![.., ..;2]).unwrap(), ()),
    );
    t.check("rng.permuted(deep, axis=1)", rng.permuted(&deep, 1));
    t.check("rng.permuted(deep, axis=-3)", rng.permuted(&deep, -3));
    t.check(
        "rng.permuted(deep.transpose(2, 0, 1), axis=1)",
        rng.permuted(deep.transpose((2, 0, 1)).unwrap(), 1),
    );
    t.check("rng.permuted(words)", rng.permuted(&words, ()));
    t.check(
        "rng.permuted(np.zeros((2, 0, 3)), axis=1)",
        rng.permuted(np::zeros((2, 0, 3), ()).unwrap(), 1),
    );

    let shuffled = |rng: &mut Generator, a: &np::Array, axis: isize| {
        let mut a = a.clone();
        rng.shuffle(&mut a, axis).map(|()| a)
    };
    t.check(
        "[rng.shuffle(b := a.copy()), b][1]",
        shuffled(&mut rng, &a, 0),
    );
    t.check(
        "[rng.shuffle(b := a.copy(), 1), b][1]",
        shuffled(&mut rng, &a, 1),
    );
    t.check(
        "[rng.shuffle(b := words.copy()), b][1]",
        shuffled(&mut rng, &words, 0),
    );
    t.check(
        "[rng.shuffle(b := deep.copy(), axis=-1), b][1]",
        shuffled(&mut rng, &deep, -1),
    );
    let mut part = a.clone();
    rng.shuffle(&mut part.slice_mut(np::s![1..3, ..;2]).unwrap(), 1)
        .unwrap();
    t.check(
        "[rng.shuffle((b := a.copy())[1:3, ::2], axis=1), b][1]",
        part,
    );
    let mut list = vec![5, 6, 7, 8];
    rng.shuffle(&mut list, ()).unwrap();
    t.check("[rng.shuffle(b := [5, 6, 7, 8]), b][1]", list);
    let mut array = [5, 6, 7, 8, 9];
    rng.shuffle(&mut array[1..], ()).unwrap();
    t.check("[rng.shuffle(b := [6, 7, 8, 9]), [5] + b][1]", array);
    t.check(
        "np.frombuffer(rng.bytes(7), 'u1')",
        rng.bytes(7).map(np::array),
    );
    t.check(
        "np.frombuffer(rng.bytes(8), 'u1')",
        rng.bytes(8).map(np::array),
    );
    t.check(
        "np.frombuffer(rng.bytes(0), 'u1')",
        rng.bytes(0).map(np::array),
    );
    t.check("rng.random()", rng.random(()));

    t.fails("rng.permutation(a, 2)", rng.permutation(&a, 2));
    t.fails("rng.permutation(2.5)", rng.permutation(2.5, ()));
    t.fails("rng.permuted(a, axis=2)", rng.permuted(&a, 2));
    t.fails("rng.shuffle(a, axis=2)", rng.shuffle(&mut a.clone(), 2));
    t.fails("rng.shuffle([1, 2], axis=1)", rng.shuffle(&mut [1, 2], 1));
    t.fails(
        "rng.shuffle(np.array(1))",
        rng.shuffle(&mut np::array(1), 0),
    );
    t.fails("rng.bytes(-10)", rng.bytes(-10));
}

#[test]
fn vectors() {
    let t = test!(vectors);
    let mut rng = generator();
    t.check("rng.dirichlet([1, 2, 3])", rng.dirichlet([1, 2, 3], ()));
    t.check(
        "rng.dirichlet([10.0, 5, 3], 4)",
        rng.dirichlet([10.0, 5.0, 3.0], 4),
    );
    t.check(
        "rng.dirichlet([0.01, 0.05], (2, 2))",
        rng.dirichlet([0.01, 0.05], (2, 2)),
    );
    t.check(
        "rng.multinomial(20, [0.25] * 4)",
        rng.multinomial(20, [0.25; 4], ()),
    );
    t.check(
        "rng.multinomial(20, [0.25] * 4, (2, 3))",
        rng.multinomial(20, [0.25; 4], (2, 3)),
    );
    t.check(
        "rng.multinomial([5, 100], [0.2, 0.8])",
        rng.multinomial([5, 100], [0.2, 0.8], ()),
    );
    t.check(
        "rng.multinomial([5, 100], [0.2, 0.8], (3, 2))",
        rng.multinomial([5, 100], [0.2, 0.8], (3, 2)),
    );
    let p = t.given("p = np.array([[0.1, 0.2, 0.7], [0.5, 0.25, 0.25]])");
    t.check("rng.multinomial(10, p)", rng.multinomial(10, &p, ()));
    t.check(
        "rng.multinomial([[10], [20]], p)",
        rng.multinomial([[10], [20]], &p, ()),
    );
    let colors = [16, 8, 4];
    t.check(
        "rng.multivariate_hypergeometric([16, 8, 4], 6)",
        rng.multivariate_hypergeometric(colors, 6, ()),
    );
    t.check(
        "rng.multivariate_hypergeometric([16, 8, 4], 20, (2, 3))",
        rng.multivariate_hypergeometric(colors, 20, (2, 3)),
    );
    let count = MultivariateHypergeometric::new().method(SampleMethod::Count);
    t.check(
        "rng.multivariate_hypergeometric([16, 8, 4], 6, 4, 'count')",
        rng.multivariate_hypergeometric(colors, 6, count.size(4)),
    );
    t.check(
        "rng.multivariate_hypergeometric([], 0, 2)",
        rng.multivariate_hypergeometric(Vec::<f64>::new(), 0, 2),
    );
    t.check("rng.random()", rng.random(()));

    t.fails("rng.dirichlet([1, -1])", rng.dirichlet([1, -1], ()));
    t.fails("rng.dirichlet(np.array(1))", rng.dirichlet(1, ()));
    t.fails(
        "rng.dirichlet(np.array([[1, 2]]))",
        rng.dirichlet([[1, 2]], ()),
    );
    t.fails(
        "rng.multinomial(-1, [0.5, 0.5])",
        rng.multinomial(-1, [0.5, 0.5], ()),
    );
    t.fails(
        "rng.multinomial(5, [0.5, 0.6, 0.1])",
        rng.multinomial(5, [0.5, 0.6, 0.1], ()),
    );
    t.fails(
        "rng.multinomial(5, [[0.5, 0.6, 0.1]])",
        rng.multinomial(5, [[0.5, 0.6, 0.1]], ()),
    );
    t.fails(
        "rng.multinomial(5, [1.5, 0.6])",
        rng.multinomial(5, [1.5, 0.6], ()),
    );
    t.fails("rng.multinomial(5, 0.5)", rng.multinomial(5, 0.5, ()));
    t.fails(
        "rng.multinomial([5, 6, 7], p)",
        rng.multinomial([5, 6, 7], &p, ()),
    );
    t.fails(
        "rng.multinomial([5, 6], [0.5, 0.5], 3)",
        rng.multinomial([5, 6], [0.5, 0.5], 3),
    );
    t.fails(
        "rng.multinomial(5, np.array([1 - 1e-7, 1.2e-7, 0], 'f4'))",
        rng.multinomial(5, np::array([1.0f32 - 1e-7, 1.2e-7, 0.0]), ()),
    );
    t.fails(
        "rng.multivariate_hypergeometric([1, 2], 4)",
        rng.multivariate_hypergeometric([1, 2], 4, ()),
    );
    t.fails(
        "rng.multivariate_hypergeometric([1, 2], -1)",
        rng.multivariate_hypergeometric([1, 2], -1, ()),
    );
    t.fails(
        "rng.multivariate_hypergeometric([1, -2], 1)",
        rng.multivariate_hypergeometric([1, -2], 1, ()),
    );
    t.fails(
        "rng.multivariate_hypergeometric([1.5], 1)",
        rng.multivariate_hypergeometric([1.5], 1, ()),
    );
    t.fails(
        "rng.multivariate_hypergeometric([10**9], 1)",
        rng.multivariate_hypergeometric([1_000_000_000], 1, ()),
    );
}

#[test]
fn multivariate_normal() {
    let t = test!(multivariate_normal);
    let mut rng = generator();
    let mean = t.given("mean = np.array([1.0, -2.0, 30.0])");
    let cov = t.given("cov = np.array([[2, 0.5, 0], [0.5, 1, 0.25], [0, 0.25, 4]])");
    let with = |method| MultivariateNormal::new().size(4).method(method);
    t.check_close(
        "rng.multivariate_normal(mean, cov)",
        rng.multivariate_normal(&mean, &cov, ()),
    );
    t.check_close(
        "rng.multivariate_normal(mean, cov, 5)",
        rng.multivariate_normal(&mean, &cov, 5),
    );
    t.check_close(
        "rng.multivariate_normal(mean, cov, (2, 3))",
        rng.multivariate_normal(&mean, &cov, (2, 3)),
    );
    t.check_close(
        "rng.multivariate_normal(mean, cov, (2, 0))",
        rng.multivariate_normal(&mean, &cov, (2, 0)),
    );
    t.check_close(
        "rng.multivariate_normal(mean, cov, 4, method='eigh')",
        rng.multivariate_normal(&mean, &cov, with(CovarianceMethod::Eigh)),
    );
    t.check_close(
        "rng.multivariate_normal(mean, cov, 4, method='cholesky')",
        rng.multivariate_normal(&mean, &cov, with(CovarianceMethod::Cholesky)),
    );
    t.check_close(
        "rng.multivariate_normal([1, 2], [[4, 1], [1, 9]], 4, method='svd')",
        rng.multivariate_normal([1, 2], [[4, 1], [1, 9]], with(CovarianceMethod::Svd)),
    );
    t.check("rng.random()", rng.random(()));

    let raise = || MultivariateNormal::new().check_valid(CheckValid::Raise);
    let wrong = [[1.0, 2.0], [2.0, 1.0]];
    t.fails(
        "rng.multivariate_normal([0, 0], [[1.0, 2.0], [2.0, 1.0]], check_valid='raise')",
        rng.multivariate_normal([0, 0], wrong, raise()),
    );
    t.fails(
        "rng.multivariate_normal([0, 0], [[1.0, 2.0], [2.0, 1.0]], check_valid='raise', method='eigh')",
        rng.multivariate_normal([0, 0], wrong, raise().method(CovarianceMethod::Eigh)),
    );
    t.fails(
        "rng.multivariate_normal([0, 0], [[1.0, 2.0], [2.0, 1.0]], method='cholesky')",
        rng.multivariate_normal(
            [0, 0],
            wrong,
            MultivariateNormal::new().method(CovarianceMethod::Cholesky),
        ),
    );
    let ignore = MultivariateNormal::new()
        .size(3)
        .check_valid(CheckValid::Ignore);
    t.check_close(
        "rng.multivariate_normal([0, 0], [[1.0, 2.0], [2.0, 1.0]], 3, 'ignore', method='eigh')",
        rng.multivariate_normal([0, 0], wrong, ignore.method(CovarianceMethod::Eigh)),
    );
    t.fails(
        "rng.multivariate_normal([[0]], [[1]])",
        rng.multivariate_normal([[0]], [[1]], ()),
    );
    t.fails(
        "rng.multivariate_normal([0], [1])",
        rng.multivariate_normal([0], [1], ()),
    );
    t.fails(
        "rng.multivariate_normal([0], [[1, 0], [0, 1]])",
        rng.multivariate_normal([0], [[1, 0], [0, 1]], ()),
    );
    t.fails(
        "rng.multivariate_normal([0], [[1j]])",
        rng.multivariate_normal([0], [[np::complex128::new(0.0, 1.0)]], ()),
    );
}
