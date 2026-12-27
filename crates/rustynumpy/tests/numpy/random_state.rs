//! `np.random.RandomState`, and the functions of `np.random`.

use np::random::{
    CheckValid, Choice, CovarianceMethod, Draw, MultivariateNormal, PCG64, RandomState,
};
use rustynumpy as np;

#[test]
fn legacy_distributions() {
    let t = test!(legacy_distributions);
    let mut state = RandomState::new(12345).unwrap();
    let a = t.given("a = np.array([0.5, 1.0, 12.5])");
    let b = t.given("b = np.array([[0.25], [50.0]])");
    let z = t.given("z = np.array([1.5, 2.0, 5.0])");
    let p = t.given("p = np.array([0.1, 0.5, 0.95])");
    let n = t.given("n = np.array([5, 12, 200])");
    t.check("np.random.seed(12345)", state.seed(12345));

    t.check("np.random.beta(1.5, 3.0)", state.beta(1.5, 3.0, ()));
    t.check(
        "np.random.beta(1.5, 3.0, (2, 3))",
        state.beta(1.5, 3.0, (2, 3)),
    );
    t.check("np.random.beta(a, 3.0)", state.beta(&a, 3.0, ()));
    t.check("np.random.beta(0.5, b)", state.beta(0.5, &b, ()));
    t.check(
        "np.random.beta(0.5, b, (2, 3))",
        state.beta(0.5, &b, (2, 3)),
    );

    t.check("np.random.exponential(1.5)", state.exponential(1.5, ()));
    t.check(
        "np.random.exponential(1.5, (2, 3))",
        state.exponential(1.5, (2, 3)),
    );
    t.check("np.random.exponential(a)", state.exponential(&a, ()));
    t.check(
        "np.random.exponential(a, (2, 3))",
        state.exponential(&a, (2, 3)),
    );

    t.check("np.random.normal(2.0, 1.5)", state.normal(2.0, 1.5, ()));
    t.check(
        "np.random.normal(2.0, 1.5, (2, 3))",
        state.normal(2.0, 1.5, (2, 3)),
    );
    t.check("np.random.normal(2.0, a)", state.normal(2.0, &a, ()));
    t.check("np.random.normal(b, 0.5)", state.normal(&b, 0.5, ()));
    t.check(
        "np.random.normal(b, 0.5, (2, 3))",
        state.normal(&b, 0.5, (2, 3)),
    );

    t.check("np.random.gamma(1.5, 2.0)", state.gamma(1.5, 2.0, ()));
    t.check(
        "np.random.gamma(1.5, 2.0, (2, 3))",
        state.gamma(1.5, 2.0, (2, 3)),
    );
    t.check("np.random.gamma(a, 2.0)", state.gamma(&a, 2.0, ()));
    t.check("np.random.gamma(b, 2.0)", state.gamma(&b, 2.0, ()));
    t.check(
        "np.random.gamma(b, 2.0, (2, 3))",
        state.gamma(&b, 2.0, (2, 3)),
    );

    t.check("np.random.f(1.5, 3.0)", state.f(1.5, 3.0, ()));
    t.check("np.random.f(1.5, 3.0, (2, 3))", state.f(1.5, 3.0, (2, 3)));
    t.check("np.random.f(a, 3.0)", state.f(&a, 3.0, ()));
    t.check("np.random.f(2.0, b)", state.f(2.0, &b, ()));
    t.check("np.random.f(2.0, b, (2, 3))", state.f(2.0, &b, (2, 3)));

    t.check(
        "np.random.noncentral_f(1.5, 3.0, 2.5)",
        state.noncentral_f(1.5, 3.0, 2.5, ()),
    );
    t.check(
        "np.random.noncentral_f(1.5, 3.0, 2.5, (2, 3))",
        state.noncentral_f(1.5, 3.0, 2.5, (2, 3)),
    );
    t.check(
        "np.random.noncentral_f(a, 3.0, 2.5)",
        state.noncentral_f(&a, 3.0, 2.5, ()),
    );
    t.check(
        "np.random.noncentral_f(2.0, b, a)",
        state.noncentral_f(2.0, &b, &a, ()),
    );
    t.check(
        "np.random.noncentral_f(2.0, b, a, (2, 3))",
        state.noncentral_f(2.0, &b, &a, (2, 3)),
    );

    t.check("np.random.chisquare(1.5)", state.chisquare(1.5, ()));
    t.check(
        "np.random.chisquare(1.5, (2, 3))",
        state.chisquare(1.5, (2, 3)),
    );
    t.check("np.random.chisquare(a)", state.chisquare(&a, ()));
    t.check(
        "np.random.chisquare(a, (2, 3))",
        state.chisquare(&a, (2, 3)),
    );

    t.check(
        "np.random.noncentral_chisquare(1.5, 3.0)",
        state.noncentral_chisquare(1.5, 3.0, ()),
    );
    t.check(
        "np.random.noncentral_chisquare(1.5, 3.0, (2, 3))",
        state.noncentral_chisquare(1.5, 3.0, (2, 3)),
    );
    t.check(
        "np.random.noncentral_chisquare(a, 3.0)",
        state.noncentral_chisquare(&a, 3.0, ()),
    );
    t.check(
        "np.random.noncentral_chisquare(0.5, b)",
        state.noncentral_chisquare(0.5, &b, ()),
    );
    t.check(
        "np.random.noncentral_chisquare(0.5, b, (2, 3))",
        state.noncentral_chisquare(0.5, &b, (2, 3)),
    );

    t.check("np.random.standard_cauchy()", state.standard_cauchy(()));
    t.check(
        "np.random.standard_cauchy((2, 3))",
        state.standard_cauchy((2, 3)),
    );

    t.check("np.random.standard_t(1.5)", state.standard_t(1.5, ()));
    t.check(
        "np.random.standard_t(1.5, (2, 3))",
        state.standard_t(1.5, (2, 3)),
    );
    t.check("np.random.standard_t(a)", state.standard_t(&a, ()));
    t.check(
        "np.random.standard_t(a, (2, 3))",
        state.standard_t(&a, (2, 3)),
    );

    t.check("np.random.vonmises(1.0, 1.5)", state.vonmises(1.0, 1.5, ()));
    t.check(
        "np.random.vonmises(1.0, 1.5, (2, 3))",
        state.vonmises(1.0, 1.5, (2, 3)),
    );
    t.check("np.random.vonmises(1.0, a)", state.vonmises(1.0, &a, ()));
    t.check_close(
        "np.random.vonmises(b, 100.0)",
        state.vonmises(&b, 100.0, ()),
    );
    t.check_close(
        "np.random.vonmises(b, 100.0, (2, 3))",
        state.vonmises(&b, 100.0, (2, 3)),
    );

    t.check("np.random.pareto(1.5)", state.pareto(1.5, ()));
    t.check("np.random.pareto(1.5, (2, 3))", state.pareto(1.5, (2, 3)));
    t.check("np.random.pareto(a)", state.pareto(&a, ()));
    t.check("np.random.pareto(a, (2, 3))", state.pareto(&a, (2, 3)));

    t.check("np.random.weibull(1.5)", state.weibull(1.5, ()));
    t.check("np.random.weibull(1.5, (2, 3))", state.weibull(1.5, (2, 3)));
    t.check("np.random.weibull(a)", state.weibull(&a, ()));
    t.check("np.random.weibull(a, (2, 3))", state.weibull(&a, (2, 3)));

    t.check("np.random.power(1.5)", state.power(1.5, ()));
    t.check("np.random.power(1.5, (2, 3))", state.power(1.5, (2, 3)));
    t.check("np.random.power(a)", state.power(&a, ()));
    t.check("np.random.power(a, (2, 3))", state.power(&a, (2, 3)));

    t.check("np.random.laplace(1.0, 1.5)", state.laplace(1.0, 1.5, ()));
    t.check(
        "np.random.laplace(1.0, 1.5, (2, 3))",
        state.laplace(1.0, 1.5, (2, 3)),
    );
    t.check("np.random.laplace(1.0, a)", state.laplace(1.0, &a, ()));
    t.check("np.random.laplace(b, 0.5)", state.laplace(&b, 0.5, ()));
    t.check(
        "np.random.laplace(b, 0.5, (2, 3))",
        state.laplace(&b, 0.5, (2, 3)),
    );

    t.check("np.random.gumbel(1.0, 1.5)", state.gumbel(1.0, 1.5, ()));
    t.check(
        "np.random.gumbel(1.0, 1.5, (2, 3))",
        state.gumbel(1.0, 1.5, (2, 3)),
    );
    t.check("np.random.gumbel(1.0, a)", state.gumbel(1.0, &a, ()));
    t.check("np.random.gumbel(b, 0.5)", state.gumbel(&b, 0.5, ()));
    t.check(
        "np.random.gumbel(b, 0.5, (2, 3))",
        state.gumbel(&b, 0.5, (2, 3)),
    );

    t.check("np.random.logistic(1.0, 1.5)", state.logistic(1.0, 1.5, ()));
    t.check(
        "np.random.logistic(1.0, 1.5, (2, 3))",
        state.logistic(1.0, 1.5, (2, 3)),
    );
    t.check("np.random.logistic(1.0, a)", state.logistic(1.0, &a, ()));
    t.check("np.random.logistic(b, 0.5)", state.logistic(&b, 0.5, ()));
    t.check(
        "np.random.logistic(b, 0.5, (2, 3))",
        state.logistic(&b, 0.5, (2, 3)),
    );

    t.check(
        "np.random.lognormal(1.0, 1.5)",
        state.lognormal(1.0, 1.5, ()),
    );
    t.check(
        "np.random.lognormal(1.0, 1.5, (2, 3))",
        state.lognormal(1.0, 1.5, (2, 3)),
    );
    t.check("np.random.lognormal(1.0, a)", state.lognormal(1.0, &a, ()));
    t.check("np.random.lognormal(b, 0.5)", state.lognormal(&b, 0.5, ()));
    t.check(
        "np.random.lognormal(b, 0.5, (2, 3))",
        state.lognormal(&b, 0.5, (2, 3)),
    );

    t.check("np.random.rayleigh(1.5)", state.rayleigh(1.5, ()));
    t.check(
        "np.random.rayleigh(1.5, (2, 3))",
        state.rayleigh(1.5, (2, 3)),
    );
    t.check("np.random.rayleigh(a)", state.rayleigh(&a, ()));
    t.check("np.random.rayleigh(a, (2, 3))", state.rayleigh(&a, (2, 3)));

    t.check("np.random.wald(1.5, 3.0)", state.wald(1.5, 3.0, ()));
    t.check(
        "np.random.wald(1.5, 3.0, (2, 3))",
        state.wald(1.5, 3.0, (2, 3)),
    );
    t.check("np.random.wald(a, 3.0)", state.wald(&a, 3.0, ()));
    t.check("np.random.wald(2.5, b)", state.wald(2.5, &b, ()));
    t.check(
        "np.random.wald(2.5, b, (2, 3))",
        state.wald(2.5, &b, (2, 3)),
    );

    t.check("np.random.poisson(1.5)", state.poisson(1.5, ()));
    t.check("np.random.poisson(1.5, (2, 3))", state.poisson(1.5, (2, 3)));
    t.check("np.random.poisson(a)", state.poisson(&a, ()));
    t.check("np.random.poisson(a, (2, 3))", state.poisson(&a, (2, 3)));

    t.check("np.random.zipf(2.5)", state.zipf(2.5, ()));
    t.check("np.random.zipf(2.5, (2, 3))", state.zipf(2.5, (2, 3)));
    t.check("np.random.zipf(z)", state.zipf(&z, ()));
    t.check("np.random.zipf(z, (2, 3))", state.zipf(&z, (2, 3)));

    t.check("np.random.geometric(0.3)", state.geometric(0.3, ()));
    t.check(
        "np.random.geometric(0.3, (2, 3))",
        state.geometric(0.3, (2, 3)),
    );
    t.check("np.random.geometric(p)", state.geometric(&p, ()));
    t.check(
        "np.random.geometric(p, (2, 3))",
        state.geometric(&p, (2, 3)),
    );

    t.check("np.random.logseries(0.3)", state.logseries(0.3, ()));
    t.check(
        "np.random.logseries(0.3, (2, 3))",
        state.logseries(0.3, (2, 3)),
    );
    t.check("np.random.logseries(p)", state.logseries(&p, ()));
    t.check(
        "np.random.logseries(p, (2, 3))",
        state.logseries(&p, (2, 3)),
    );

    t.check("np.random.binomial(20, 0.3)", state.binomial(20, 0.3, ()));
    t.check(
        "np.random.binomial(20, 0.3, (2, 3))",
        state.binomial(20, 0.3, (2, 3)),
    );
    t.check("np.random.binomial(20, p)", state.binomial(20, &p, ()));
    t.check("np.random.binomial(n, 0.3)", state.binomial(&n, 0.3, ()));
    t.check("np.random.binomial(n, p)", state.binomial(&n, &p, ()));
    t.check(
        "np.random.binomial(n, p, (2, 3))",
        state.binomial(&n, &p, (2, 3)),
    );

    t.check(
        "np.random.negative_binomial(1.5, 0.4)",
        state.negative_binomial(1.5, 0.4, ()),
    );
    t.check(
        "np.random.negative_binomial(1.5, 0.4, (2, 3))",
        state.negative_binomial(1.5, 0.4, (2, 3)),
    );
    t.check(
        "np.random.negative_binomial(a, 0.4)",
        state.negative_binomial(&a, 0.4, ()),
    );
    t.check(
        "np.random.negative_binomial(n, p)",
        state.negative_binomial(&n, &p, ()),
    );
    t.check(
        "np.random.negative_binomial(n, p, (2, 3))",
        state.negative_binomial(&n, &p, (2, 3)),
    );

    t.check(
        "np.random.hypergeometric(25, 40, 8)",
        state.hypergeometric(25, 40, 8, ()),
    );
    t.check(
        "np.random.hypergeometric(25, 40, 8, (2, 3))",
        state.hypergeometric(25, 40, 8, (2, 3)),
    );
    t.check(
        "np.random.hypergeometric(n, 40, 8)",
        state.hypergeometric(&n, 40, 8, ()),
    );
    t.check(
        "np.random.hypergeometric(30, n, 3)",
        state.hypergeometric(30, &n, 3, ()),
    );
    t.check(
        "np.random.hypergeometric(30, n, 3, (2, 3))",
        state.hypergeometric(30, &n, 3, (2, 3)),
    );

    t.check("np.random.uniform(-1.5, 1.5)", state.uniform(-1.5, 1.5, ()));
    t.check(
        "np.random.uniform(-1.5, 1.5, (2, 3))",
        state.uniform(-1.5, 1.5, (2, 3)),
    );
    t.check("np.random.uniform(-1.5, a)", state.uniform(-1.5, &a, ()));
    t.check("np.random.uniform(b, 100.0)", state.uniform(&b, 100.0, ()));
    t.check(
        "np.random.uniform(b, 100.0, (2, 3))",
        state.uniform(&b, 100.0, (2, 3)),
    );

    t.check(
        "np.random.triangular(-1.0, 0.75, 60.0)",
        state.triangular(-1.0, 0.75, 60.0, ()),
    );
    t.check(
        "np.random.triangular(-1.0, 0.75, 60.0, (2, 3))",
        state.triangular(-1.0, 0.75, 60.0, (2, 3)),
    );
    t.check(
        "np.random.triangular(-1.0, b, 60.0)",
        state.triangular(-1.0, &b, 60.0, ()),
    );
    t.check(
        "np.random.triangular(0.0, 0.5, a)",
        state.triangular(0.0, 0.5, &a, ()),
    );
    t.check(
        "np.random.triangular(0.0, 0.5, a, (2, 3))",
        state.triangular(0.0, 0.5, &a, (2, 3)),
    );
}

#[test]
fn random_state() {
    let t = test!(random_state);
    let mut state = RandomState::new(99).unwrap();
    t.check(
        "(s := np.random.RandomState(99)).random_sample()",
        state.random_sample(()),
    );
    t.check("s.random_sample((2, 3))", state.random_sample((2, 3)));
    t.check("s.random(3)", state.random(3));
    t.check("s.rand()", state.rand(()));
    t.check("s.rand(2, 3)", state.rand((2, 3)));
    t.check("s.randn()", state.randn(()));
    t.check("s.randn(2, 4)", state.randn((2, 4)));
    t.check("s.randn(3)", state.randn(3));
    t.check("s.standard_exponential(3)", state.standard_exponential(3));
    t.check("s.tomaxint()", state.tomaxint(()));
    t.check("s.tomaxint(3)", state.tomaxint(3));
    t.check(
        "np.frombuffer(s.bytes(5), 'u1')",
        state.bytes(5).map(np::array),
    );

    let a = t.given("a = np.arange(12).reshape(4, 3)");
    t.check("s.randint(10)", state.randint(10, ()));
    t.check("s.randint(-3, 10, (2, 4))", state.randint(-3..10, (2, 4)));
    t.check(
        "s.randint(0, 200, 7, 'u1')",
        state.randint(0..200, Draw::new().size(7).dtype("u1")),
    );
    t.check(
        "s.randint(0, 2, 7, bool)",
        state.randint(0..2, Draw::new().size(7).dtype(np::bool_)),
    );
    t.check("s.randint(a, 20)", state.randint((&a, 20), ()));
    t.check("s.randint(2**40, size=3)", state.randint(1i64 << 40, 3));
    t.check(
        "s.random_integers(6, size=5)",
        state.random_integers(6, (), 5),
    );
    t.check(
        "s.random_integers(-2, 2, 5)",
        state.random_integers(-2, 2, 5),
    );
    t.fails("s.randint(5, 5)", state.randint(5..5, ()));
    t.fails(
        "s.randint(5, dtype='f8')",
        state.randint(5, Draw::new().dtype("f8")),
    );
    t.fails(
        "s.randint(0, 5, endpoint=True)",
        state.randint(0..5, Draw::new().endpoint(true)),
    );

    let p = t.given("p = np.array([0.1, 0.0, 0.5, 0.4])");
    let unique = || Choice::new().replace(false);
    t.check("s.choice(4)", state.choice(4, ()));
    t.check("s.choice(4, (2, 5))", state.choice(4, (2, 5)));
    t.check(
        "s.choice(['a', 'b', 'c'], 5)",
        state.choice(["a", "b", "c"], 5),
    );
    t.check("s.choice(4, 3, False)", state.choice(4, unique().size(3)));
    t.check(
        "s.choice(4, 9, p=p)",
        state.choice(4, Choice::new().size(9).p(&p)),
    );
    t.check(
        "s.choice(4, 3, False, p)",
        state.choice(4, unique().size(3).p(&p)),
    );
    t.fails("s.choice(a)", state.choice(&a, ()));
    t.fails("s.choice(0)", state.choice(0, ()));
    t.fails("s.choice(2.5)", state.choice(2.5, ()));
    t.fails("s.choice([])", state.choice(Vec::<f64>::new(), ()));
    t.fails("s.choice(4, 5, False)", state.choice(4, unique().size(5)));
    t.fails(
        "s.choice(4, axis=0)",
        state.choice(4, Choice::new().axis(0)),
    );
    t.fails(
        "s.choice(4, shuffle=False)",
        state.choice(4, Choice::new().shuffle(false)),
    );

    t.check("s.permutation(7)", state.permutation(7));
    t.check("s.permutation(a)", state.permutation(&a));
    let mut copy = a.clone();
    state.shuffle(&mut copy).unwrap();
    t.check("[s.shuffle(b := a.copy()), b][1]", copy);
    let mut list = vec![1, 2, 3, 4, 5];
    state.shuffle(&mut list).unwrap();
    t.check("[s.shuffle(b := [1, 2, 3, 4, 5]), b][1]", list);
    t.fails("s.permutation(2.5)", state.permutation(2.5));

    t.check(
        "s.multinomial(20, [0.25] * 4)",
        state.multinomial(20, [0.25; 4], ()),
    );
    t.check(
        "s.multinomial(20, [0.25] * 4, (2, 3))",
        state.multinomial(20, [0.25; 4], (2, 3)),
    );
    t.check("s.dirichlet([1, 2, 3], 4)", state.dirichlet([1, 2, 3], 4));
    t.fails(
        "s.multinomial(20, np.array([[0.5, 0.5]]))",
        state.multinomial(20, [[0.5, 0.5]], ()),
    );
    t.fails("s.multinomial(20, 0.5)", state.multinomial(20, 0.5, ()));
    t.fails(
        "s.multinomial(-1, [0.5, 0.5])",
        state.multinomial(-1, [0.5, 0.5], ()),
    );
    t.fails("s.dirichlet([1, 0])", state.dirichlet([1, 0], ()));

    t.check("s.uniform(3, 1, 2)", state.uniform(3, 1, 2));
    t.fails("s.uniform(0, np.inf)", state.uniform(0, np::inf, ()));
    t.fails(
        "s.negative_binomial(-1, 0.5)",
        state.negative_binomial(-1, 0.5, ()),
    );
    t.fails(
        "s.hypergeometric(5, 5, 0)",
        state.hypergeometric(5, 5, 0, ()),
    );
    t.fails("s.poisson(-1)", state.poisson(-1, ()));
    t.fails("s.poisson(1e19)", state.poisson(1e19, ()));
    t.fails("s.binomial(-1, 0.5)", state.binomial(-1, 0.5, ()));
    t.check("s.standard_normal(3)", state.standard_normal(3));
}

#[test]
fn legacy_seeds() {
    let t = test!(legacy_seeds);
    let numbers = |seed: np::Result<RandomState>| seed?.random_sample(3);
    t.check(
        "np.random.RandomState(0).rand(3)",
        numbers(RandomState::new(0)),
    );
    t.check(
        "np.random.RandomState(2**32 - 1).rand(3)",
        numbers(RandomState::new(u32::MAX)),
    );
    t.check(
        "np.random.RandomState([5]).rand(3)",
        numbers(RandomState::new([5])),
    );
    t.check(
        "np.random.RandomState(np.array([5])).rand(3)",
        numbers(RandomState::new(np::array([5]))),
    );
    t.check(
        "np.random.RandomState([5, 6, 7]).rand(3)",
        numbers(RandomState::new([5, 6, 7])),
    );
    t.fails("np.random.RandomState(-1)", RandomState::new(-1));
    t.fails("np.random.RandomState(2**32)", RandomState::new(1i64 << 32));
    t.fails("np.random.RandomState([1, -1])", RandomState::new([1, -1]));
    t.fails(
        "np.random.RandomState([])",
        RandomState::new(Vec::<i64>::new()),
    );
    t.fails(
        "np.random.RandomState([[1, 2]])",
        RandomState::new([[1, 2]]),
    );
    t.fails("np.random.RandomState(1.5)", RandomState::new(1.5));
    let mut state = RandomState::from_bit_generator(PCG64::new(5).unwrap());
    t.check(
        "(s := np.random.RandomState(np.random.PCG64(5))).randn(3)",
        state.randn(3),
    );
    t.fails("s.seed(3)", state.seed(3));
}

#[test]
fn legacy_multivariate_normal() {
    let t = test!(legacy_multivariate_normal);
    let mut state = RandomState::new(7).unwrap();
    let cov = t.given("cov = np.array([[2, 0.5, 0], [0.5, 1, 0.25], [0, 0.25, 4]])");
    t.check_close(
        "(s := np.random.RandomState(7)).multivariate_normal([1, -2, 30], cov)",
        state.multivariate_normal([1, -2, 30], &cov, ()),
    );
    t.check_close(
        "s.multivariate_normal([1, -2, 30], cov, (2, 3))",
        state.multivariate_normal([1, -2, 30], &cov, (2, 3)),
    );
    t.check("s.standard_normal()", state.standard_normal(()));
    let raise = MultivariateNormal::new().check_valid(CheckValid::Raise);
    t.fails(
        "s.multivariate_normal([0, 0], [[1, 2], [2, 1]], check_valid='raise')",
        state.multivariate_normal([0, 0], [[1, 2], [2, 1]], raise),
    );
    t.fails(
        "s.multivariate_normal([0, 0], [[1, 2]])",
        state.multivariate_normal([0, 0], [[1, 2]], ()),
    );
    let svd = MultivariateNormal::new().method(CovarianceMethod::Svd);
    t.fails(
        "s.multivariate_normal([0], [[1]], method='svd')",
        state.multivariate_normal([0], [[1]], svd),
    );
}

/// The only test that uses the functions of the module, since all threads have the same state.
#[test]
fn module() {
    use np::random;
    let t = test!(module);
    t.check("np.random.seed(1234)", random::seed(1234));
    t.check("np.random.rand(3)", random::rand(3));
    t.check("np.random.randn()", random::randn(()));
    t.check("np.random.randint(0, 10, 5)", random::randint(0..10, 5));
    t.check("np.random.random()", random::random(()));
    t.check("np.random.random_sample(2)", random::random_sample(2));
    t.check("np.random.ranf(2)", random::ranf(2));
    t.check("np.random.sample(2)", random::sample(2));
    t.check("np.random.choice(5, 3)", random::choice(5, 3));
    t.check("np.random.permutation(5)", random::permutation(5));
    t.check("np.random.normal(3, [1, 2])", random::normal(3, [1, 2], ()));
    t.check("np.random.poisson(3.0, 4)", random::poisson(3.0, 4));
    let mut list = [1, 2, 3, 4];
    random::shuffle(&mut list).unwrap();
    t.check("[np.random.shuffle(b := [1, 2, 3, 4]), b][1]", list);
    let state = random::get_state();
    let first = random::uniform(0.0, 1.0, 3).unwrap();
    t.check("np.random.uniform(0.0, 1.0, 3)", &first);
    random::set_state(state).unwrap();
    assert_eq!(random::uniform(0.0, 1.0, 3).unwrap(), first);

    let old = random::get_bit_generator();
    assert_eq!(old.name(), "MT19937");
    random::set_bit_generator(PCG64::new(8).unwrap());
    t.check("np.random.set_bit_generator(np.random.PCG64(8))", ());
    t.check("np.random.randn(3)", random::randn(3));
    t.check("np.random.seed(77)", random::seed(77));
    t.check("np.random.randn(4)", random::randn(4));
    random::set_bit_generator(old);
    t.check("np.random.set_bit_generator(np.random.MT19937())", ());
}
