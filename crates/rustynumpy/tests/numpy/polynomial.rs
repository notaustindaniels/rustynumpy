//! `np.polynomial`.

use np::polynomial::{
    Chebyshev, Domain, Fit, FitStatus, Hermite, HermiteE, Integ, Laguerre, Legendre, Linspace,
    Polynomial, PrintStyle, chebyshev::*, hermite::*, hermite_e::*, laguerre::*, legendre::*,
    polynomial::*, polyutils,
};
use np::polynomial::{Der, Int, Polyfit, Val};
use rustynumpy as np;

/// The results of a function of all six modules: `each!(add(&a, &b))`.
macro_rules! each {
    (add $args:tt) => { each!(@$args polyadd chebadd legadd lagadd hermadd hermeadd) };
    (sub $args:tt) => { each!(@$args polysub chebsub legsub lagsub hermsub hermesub) };
    (mulx $args:tt) => { each!(@$args polymulx chebmulx legmulx lagmulx hermmulx hermemulx) };
    (mul $args:tt) => { each!(@$args polymul chebmul legmul lagmul hermmul hermemul) };
    (div $args:tt) => { each!(@$args polydiv chebdiv legdiv lagdiv hermdiv hermediv) };
    (pow $args:tt) => { each!(@$args polypow chebpow legpow lagpow hermpow hermepow) };
    (val $args:tt) => { each!(@$args polyval chebval legval lagval hermval hermeval) };
    (val2d $args:tt) => {
        each!(@$args polyval2d chebval2d legval2d lagval2d hermval2d hermeval2d)
    };
    (val3d $args:tt) => {
        each!(@$args polyval3d chebval3d legval3d lagval3d hermval3d hermeval3d)
    };
    (valnd $args:tt) => {
        each!(@$args polyvalnd chebvalnd legvalnd lagvalnd hermvalnd hermevalnd)
    };
    (grid2d $args:tt) => {
        each!(@$args polygrid2d chebgrid2d leggrid2d laggrid2d hermgrid2d hermegrid2d)
    };
    (grid3d $args:tt) => {
        each!(@$args polygrid3d chebgrid3d leggrid3d laggrid3d hermgrid3d hermegrid3d)
    };
    (vander $args:tt) => {
        each!(@$args polyvander chebvander legvander lagvander hermvander hermevander)
    };
    (vander2d $args:tt) => {
        each!(@$args polyvander2d chebvander2d legvander2d lagvander2d hermvander2d hermevander2d)
    };
    (vander3d $args:tt) => {
        each!(@$args polyvander3d chebvander3d legvander3d lagvander3d hermvander3d hermevander3d)
    };
    (der $args:tt) => { each!(@$args polyder chebder legder lagder hermder hermeder) };
    (int $args:tt) => { each!(@$args polyint chebint legint lagint hermint hermeint) };
    (fromroots $args:tt) => {
        each!(@$args polyfromroots chebfromroots legfromroots lagfromroots hermfromroots
            hermefromroots)
    };
    (companion $args:tt) => {
        each!(@$args polycompanion chebcompanion legcompanion lagcompanion hermcompanion
            hermecompanion)
    };
    (line $args:tt) => { each!(@$args polyline chebline legline lagline hermline hermeline) };
    (trim $args:tt) => { each!(@$args polytrim chebtrim legtrim lagtrim hermtrim hermetrim) };
    (roots $args:tt) => { each!(@$args polyroots chebroots legroots lagroots hermroots hermeroots) };
    (fit $args:tt) => { each!(@$args polyfit chebfit legfit lagfit hermfit hermefit) };
    (fit_full $args:tt) => {
        each!(@$args polyfit_full chebfit_full legfit_full lagfit_full hermfit_full hermefit_full)
    };
    (@$args:tt $($function:ident)*) => { [$($function $args),*] };
}

/// The results of an expression for all six classes: `classes!(C => C::new([1], ())?.coef())`. The
/// expression is the body of a function, and can use `?`.
macro_rules! classes {
    ($C:ident => $($body:tt)*) => {
        classes!(@$C { $($body)* } Polynomial Chebyshev Legendre Laguerre Hermite HermiteE)
    };
    (@$C:ident $body:block $($Class:ident)*) => {
        [$({
            type $C = $Class;
            (|| -> np::Result<_> { Ok($body) })()
        }),*]
    };
}

#[test]
fn arithmetic() {
    let t = test!(arithmetic);
    let a = t.given("a = rng.normal(size=6)");
    let b = t.given("b = rng.normal(size=3)");
    t.check("each('add', a, b)", each!(add(&a, &b)));
    t.check("each('sub', b, a)", each!(sub(&b, &a)));
    t.check("each('mulx', a)", each!(mulx(&a)));
    t.check("each('mul', a, b)", each!(mul(&a, &b)));
    t.check("each('mul', b, a)", each!(mul(&b, &a)));
    t.check("each('mul', a, 3)", each!(mul(&a, 3)));
    t.check("each('mul', a, [2, 3])", each!(mul(&a, [2, 3])));
    t.check_close("each('div', a, b)", each!(div(&a, &b)));
    t.check("each('div', b, a)", each!(div(&b, &a)));
    t.check("each('div', a, 2)", each!(div(&a, 2)));
    t.check("each('div', a, [2, 0, 0])", each!(div(&a, [2, 0, 0])));
    t.check_close("each('div', a, a)", each!(div(&a, &a)));
    t.check("each('pow', a, 0)", each!(pow(&a, 0, ())));
    t.check("each('pow', a, 1)", each!(pow(&a, 1, ())));
    t.check("each('pow', a, 5)", each!(pow(&a, 5, ())));
    t.check("each('pow', b, 3, 3)", each!(pow(&b, 3, 3)));
}

/// Trailing zeros disappear, and integers become floats.
#[test]
fn arithmetic_with_other_numbers() {
    let t = test!(arithmetic_with_other_numbers);
    let zeros = t.given("zeros = np.array([0, 0, 0])");
    let ints = t.given("ints = np.array([1, 2, 3, 0], 'i2')");
    let single = t.given("single = np.array([1.5, -2.25, 3], 'f4')");
    let half = t.given("half = np.array([1.5, -2.25], 'f2')");
    let complex = t.given("complex = np.array([1 + 2j, 3, 4j], 'c8')");
    let gaps = t.given("gaps = np.array([1, np.nan, 2, np.inf])");
    t.check(
        "each('add', ints, [4, 1, -3])",
        each!(add(&ints, [4, 1, -3])),
    );
    t.check("each('sub', ints, ints)", each!(sub(&ints, &ints)));
    t.check("each('mulx', zeros)", each!(mulx(&zeros)));
    t.check("each('mulx', ints)", each!(mulx(&ints)));
    t.check("each('mulx', single)", each!(mulx(&single)));
    t.check("each('mulx', complex)", each!(mulx(&complex)));
    t.check("each('mulx', gaps)", each!(mulx(&gaps)));
    t.check("each('add', single, half)", each!(add(&single, &half)));
    t.check("each('mul', half, half)", each!(mul(&half, &half)));
    t.check("each('mul', single, single)", each!(mul(&single, &single)));
    t.check("each('mul', single, [2])", each!(mul(&single, [2])));
    t.check(
        "each('mul', complex, single)",
        each!(mul(&complex, &single)),
    );
    t.check("each('mul', zeros, ints)", each!(mul(&zeros, &ints)));
    t.check("each('div', single, half)", each!(div(&single, &half)));
    t.check_close("each('div', complex, half)", each!(div(&complex, &half)));
    t.check("each('pow', single, 2)", each!(pow(&single, 2, ())));
}

#[test]
fn errors_of_arithmetic() {
    let t = test!(errors_of_arithmetic);
    for result in each!(add([0.0; 0], 1)) {
        t.fails("each('add', [], 1)", result);
    }
    for result in each!(mul([[1, 2]], 1)) {
        t.fails("each('mul', [[1, 2]], 1)", result);
    }
    for result in each!(mulx("text")) {
        t.fails("each('mulx', 'text')", result);
    }
    for result in each!(sub(1, [true, false])) {
        t.fails("each('sub', 1, [True, False])", result);
    }
    for result in each!(div([1, 2], 0)) {
        t.fails_with(
            "each('div', [1, 2], 0)",
            result,
            "ZeroDivisionError: division by zero",
        );
    }
    for result in each!(pow([1, 2], -1, ())) {
        t.fails("each('pow', [1, 2], -1)", result);
    }
    for result in each!(pow([1, 2], 5, 4)) {
        t.fails("each('pow', [1, 2], 5, 4)", result);
    }
    t.fails(
        "np.polynomial.legendre.legpow([1, 2], 17)",
        legpow([1, 2], 17, ()),
    );
    t.check(
        "np.polynomial.polynomial.polypow([1, 2], 17)",
        polypow([1, 2], 17, ()),
    );
}

#[test]
fn values() {
    let t = test!(values);
    let c = t.given("c = rng.normal(size=7)");
    let x = t.given("x = rng.normal(size=(2, 3))");
    t.check_close("each('val', x, c)", each!(val(&x, &c, ())));
    t.check_close("each('val', 0.7, c)", each!(val(0.7, &c, ())));
    t.check("each('val', x, [2])", each!(val(&x, [2], ())));
    t.check("each('val', x, [2, 3])", each!(val(&x, [2, 3], ())));
    t.check("each('val', 2, 3)", each!(val(2, 3, ())));
    t.check(
        "each('val', [0.5, 1, 2], [1, 2, 3, 4])",
        each!(val([0.5, 1.0, 2.0], [1, 2, 3, 4], ())),
    );
    t.check(
        "each('val', [], [1, 2, 3])",
        each!(val([0.0; 0], [1, 2, 3], ())),
    );
    // Several series
    let columns = t.given("columns = rng.normal(size=(4, 2, 3))");
    t.check_close("each('val', x, columns)", each!(val(&x, &columns, ())));
    t.check_close(
        "each('val', x, columns, tensor=False)",
        each!(val(&x, &columns, false)),
    );
    t.check_close(
        "each('val', 0.5, columns, tensor=False)",
        each!(val(0.5, &columns, Val::new().tensor(false))),
    );
    // Other dtypes
    let single = t.given("single = np.array([1.5, -2.25, 3], 'f4')");
    let complex = t.given("complex = np.array([1 + 2j, 3, 4j], 'c8')");
    let gaps = t.given("gaps = np.array([1, np.nan, np.inf])");
    t.check(
        "each('val', single, single)",
        each!(val(&single, &single, ())),
    );
    t.check("each('val', 2, single)", each!(val(2, &single, ())));
    t.check("each('val', x, single)", each!(val(&x, &single, ())));
    t.check(
        "each('val', complex, single)",
        each!(val(&complex, &single, ())),
    );
    t.check(
        "each('val', single, complex)",
        each!(val(&single, &complex, ())),
    );
    t.check(
        "each('val', gaps, [1, 2, 3])",
        each!(val(&gaps, [1, 2, 3], ())),
    );
    t.check("each('val', [1, 2], gaps)", each!(val([1, 2], &gaps, ())));
    for result in each!(val([1, 2, 3], [[1, 2], [3, 4]], false)) {
        t.fails(
            "each('val', np.array([1, 2, 3]), [[1, 2], [3, 4]], tensor=False)",
            result,
        );
    }
}

#[test]
fn values_in_several_variables() {
    let t = test!(values_in_several_variables);
    let c = t.given("c = rng.normal(size=(3, 4))");
    let c3 = t.given("c3 = rng.normal(size=(3, 2, 4))");
    let x = t.given("x = rng.normal(size=5)");
    let y = t.given("y = rng.normal(size=5)");
    let z = t.given("z = rng.normal(size=5)");
    t.check_close("each('val2d', x, y, c)", each!(val2d(&x, &y, &c)));
    t.check_close("each('val3d', x, y, z, c3)", each!(val3d(&x, &y, &z, &c3)));
    t.check_close("each('val2d', x, y, c3)", each!(val2d(&x, &y, &c3)));
    t.check_close("each('valnd', (x, y), c)", each!(valnd((&x, &y), &c)));
    t.check_close(
        "each('valnd', [x, y, z], c3)",
        each!(valnd([&x, &y, &z], &c3)),
    );
    t.check_close("each('valnd', [x], c)", each!(valnd([&x], &c)));
    t.check_close("each('val2d', 2, 0.5, c)", each!(val2d(2, 0.5, &c)));
    t.check_close(
        "each('grid2d', x, [1, 2], c)",
        each!(grid2d(&x, [1, 2], &c)),
    );
    t.check_close(
        "each('grid3d', x, [1, 2], 3, c3)",
        each!(grid3d(&x, [1, 2], 3, &c3)),
    );
    for result in each!(val2d(&x, [1, 2], &c)) {
        t.fails("each('val2d', x, [1, 2], c)", result);
    }
    for result in each!(val3d(&x, &y, [1, 2], &c)) {
        t.fails("each('val3d', x, y, [1, 2], c)", result);
    }
    for result in each!(valnd((&x, &y, &z, [1, 2]), &c)) {
        t.fails("each('valnd', (x, y, z, [1, 2]), c)", result);
    }
}

#[test]
fn matrices() {
    let t = test!(matrices);
    let x = t.given("x = rng.normal(size=4)");
    let y = t.given("y = rng.normal(size=4)");
    let z = t.given("z = rng.normal(size=4)");
    t.check_close("each('vander', x, 5)", each!(vander(&x, 5)));
    t.check("each('vander', x, 0)", each!(vander(&x, 0)));
    t.check("each('vander', 2, 1)", each!(vander(2, 1)));
    t.check(
        "each('vander', np.arange(6, dtype='f4').reshape(2, 3), 3)",
        each!(vander(np::array([[0.0f32, 1.0, 2.0], [3.0, 4.0, 5.0]]), 3)),
    );
    let complex = t.given("complex = np.array([1j, 2], 'c8')");
    t.check("each('vander', complex, 2)", each!(vander(&complex, 2)));
    t.check_close(
        "each('vander2d', x, y, (2, 3))",
        each!(vander2d(&x, &y, (2, 3))),
    );
    t.check_close(
        "each('vander2d', x, y, [2, 0])",
        each!(vander2d(&x, &y, [2, 0])),
    );
    t.check(
        "each('vander2d', 1, 2, [2, 1])",
        each!(vander2d(1, 2, [2, 1])),
    );
    t.check_close(
        "each('vander3d', x, y, z, (1, 2, 3))",
        each!(vander3d(&x, &y, &z, (1, 2, 3))),
    );
    for result in each!(vander(&x, -1)) {
        t.fails("each('vander', x, -1)", result);
    }
    for result in each!(vander2d(&x, &y, (1, 2, 3))) {
        t.fails("each('vander2d', x, y, (1, 2, 3))", result);
    }
    let c = t.given("c = rng.normal(size=6)");
    t.check_close("each('companion', c)", each!(companion(&c)));
    t.check("each('companion', [1, 2, 3])", each!(companion([1, 2, 3])));
    t.check("each('companion', [1, 2])", each!(companion([1, 2])));
    t.check(
        "each('companion', np.array([1, 2, 3], 'f4'))",
        each!(companion([1f32, 2.0, 3.0])),
    );
    for result in each!(companion([1, 0])) {
        t.fails("each('companion', [1, 0])", result);
    }
}

#[test]
fn derivatives() {
    let t = test!(derivatives);
    let c = t.given("c = rng.normal(size=7)");
    let several = t.given("several = rng.normal(size=(5, 6))");
    t.check("each('der', c)", each!(der(&c, ())));
    t.check("each('der', c, 0)", each!(der(&c, 0)));
    t.check("each('der', c, 3)", each!(der(&c, 3)));
    t.check("each('der', c, 7)", each!(der(&c, 7)));
    t.check(
        "each('der', c, 2, scl=-0.5)",
        each!(der(&c, Der::new().m(2).scl(-0.5))),
    );
    t.check("each('der', several, 2)", each!(der(&several, 2)));
    t.check(
        "each('der', several, axis=1)",
        each!(der(&several, Der::new().axis(1))),
    );
    t.check("each('der', [1, 2, 3, 4])", each!(der([1, 2, 3, 4], ())));
    t.check(
        "each('der', np.array([1, 2, 3, 4], 'f4'))",
        each!(der([1f32, 2.0, 3.0, 4.0], ())),
    );
    t.check("each('der', 5)", each!(der(5, ())));
    for result in each!(der(&c, -1)) {
        t.fails("each('der', c, -1)", result);
    }
    for result in each!(der(&c, Der::new().axis(1))) {
        t.fails("each('der', c, axis=1)", result);
    }
    // NumPy forgets to move the axis back here, but only for this basis.
    let derivative = hermeder(&several, Der::new().m(6).axis(1)).unwrap();
    assert_eq!(derivative.shape(), [5, 1]);
}

#[test]
fn integrals() {
    let t = test!(integrals);
    let c = t.given("c = rng.normal(size=6)");
    let several = t.given("several = rng.normal(size=(5, 4))");
    t.check_close("each('int', c)", each!(int(&c, ())));
    t.check("each('int', c, 0)", each!(int(&c, 0)));
    t.check_close("each('int', c, 3)", each!(int(&c, 3)));
    t.check_close(
        "each('int', c, 3, k=[1, 2])",
        each!(int(&c, Int::new().m(3).k([1, 2]))),
    );
    t.check_close("each('int', c, k=5)", each!(int(&c, Int::new().k(5))));
    t.check_close(
        "each('int', c, 2, lbnd=-1, scl=2)",
        each!(int(&c, Int::new().m(2).lbnd(-1).scl(2))),
    );
    t.check_close("each('int', several)", each!(int(&several, ())));
    t.check_close(
        "each('int', several, 2, axis=1)",
        each!(int(&several, Int::new().m(2).axis(1))),
    );
    t.check("each('int', 0, k=3)", each!(int(0, Int::new().k(3))));
    t.check("each('int', [1, 2, 3])", each!(int([1, 2, 3], ())));
    t.check(
        "each('int', np.array([1, 2, 3], 'f4'), k=[0.5])",
        each!(int([1f32, 2.0, 3.0], Int::new().k([0.5]))),
    );
    for result in each!(int(&c, -1)) {
        t.fails("each('int', c, -1)", result);
    }
    for result in each!(int(&c, Int::new().k([1, 2]))) {
        t.fails("each('int', c, k=[1, 2])", result);
    }
    for result in each!(int(&c, Int::new().lbnd([1, 2]))) {
        t.fails("each('int', c, lbnd=[1, 2])", result);
    }
    for result in each!(int(&c, Int::new().scl([1, 2]))) {
        t.fails("each('int', c, scl=[1, 2])", result);
    }
}

#[test]
fn from_roots_and_lines() {
    let t = test!(from_roots_and_lines);
    let roots = t.given("roots = rng.normal(size=7)");
    t.check_close("each('fromroots', roots)", each!(fromroots(&roots)));
    t.check(
        "each('fromroots', roots[:4])",
        each!(fromroots(roots.get(..4).unwrap())),
    );
    t.check("each('fromroots', [3, 1, 2])", each!(fromroots([3, 1, 2])));
    t.check("each('fromroots', [])", each!(fromroots([0.0; 0])));
    t.check("each('fromroots', [2])", each!(fromroots([2])));
    let complex = t.given("complex = np.array([1j, -1j, 2])");
    t.check("each('fromroots', complex)", each!(fromroots(&complex)));
    for result in each!(fromroots([[1, 2]])) {
        t.fails("each('fromroots', [[1, 2]])", result);
    }
    t.check("each('line', 1, 2)", each!(line(1, 2)));
    t.check("each('line', 1.5, 0)", each!(line(1.5, 0)));
    t.check("each('line', 1, 2.5)", each!(line(1, 2.5)));
    t.check(
        "each('trim', [1, 1e-9, 0], 1e-6)",
        each!(trim([1.0, 1e-9, 0.0], 1e-6)),
    );
    t.check(
        "each('trim', [1, 1e-9, 0])",
        each!(trim([1.0, 1e-9, 0.0], ())),
    );
    t.check("each('trim', [0, 0])", each!(trim([0, 0], 0)));
    for result in each!(trim([1, 2], -1)) {
        t.fails("each('trim', [1, 2], -1)", result);
    }
    t.check(
        "each('domain')",
        [
            polydomain,
            chebdomain,
            legdomain,
            lagdomain,
            hermdomain,
            hermedomain,
        ]
        .map(np::array),
    );
    t.check(
        "each('x')",
        [
            np::array(polyx),
            np::array(chebx),
            np::array(legx),
            np::array(lagx),
            np::array(hermx),
            np::array(hermex),
        ],
    );
    let zeros = [polyzero, chebzero, legzero, lagzero, hermzero, hermezero];
    t.check("each('zero')", zeros.map(np::array));
    let ones = [polyone, chebone, legone, lagone, hermone, hermeone];
    t.check("each('one')", ones.map(np::array));
}

#[test]
fn conversions() {
    let t = test!(conversions);
    let c = t.given("c = rng.normal(size=6)");
    let single = t.given("single = np.array([1.5, -2.25, 3], 'f4')");
    t.check("np.polynomial.chebyshev.poly2cheb(c)", poly2cheb(&c));
    t.check("np.polynomial.chebyshev.cheb2poly(c)", cheb2poly(&c));
    t.check("np.polynomial.chebyshev.poly2cheb([2])", poly2cheb([2]));
    t.check(
        "np.polynomial.chebyshev.cheb2poly([2, 3])",
        cheb2poly([2, 3]),
    );
    t.check(
        "np.polynomial.chebyshev.cheb2poly(single)",
        cheb2poly(&single),
    );
    t.check("np.polynomial.legendre.poly2leg(c)", poly2leg(&c));
    t.check("np.polynomial.legendre.leg2poly(c)", leg2poly(&c));
    t.check("np.polynomial.legendre.leg2poly(single)", leg2poly(&single));
    t.check("np.polynomial.laguerre.poly2lag(c)", poly2lag(&c));
    t.check("np.polynomial.laguerre.lag2poly(c)", lag2poly(&c));
    t.check("np.polynomial.laguerre.lag2poly([2, 3])", lag2poly([2, 3]));
    t.check("np.polynomial.hermite.poly2herm(c)", poly2herm(&c));
    t.check("np.polynomial.hermite.herm2poly(c)", herm2poly(&c));
    t.check("np.polynomial.hermite.herm2poly([2, 3])", herm2poly([2, 3]));
    t.check(
        "np.polynomial.hermite.herm2poly(single[:2])",
        herm2poly(single.get(..2).unwrap()),
    );
    t.check("np.polynomial.hermite_e.poly2herme(c)", poly2herme(&c));
    t.check("np.polynomial.hermite_e.herme2poly(c)", herme2poly(&c));
    t.check(
        "np.polynomial.hermite_e.herme2poly(single)",
        herme2poly(&single),
    );
    t.fails(
        "np.polynomial.hermite_e.herme2poly([])",
        herme2poly([0.0; 0]),
    );
}

#[test]
fn weights() {
    let t = test!(weights);
    let x = t.given("x = np.array([-0.5, 0, 0.25, 0.75], 'f4')");
    t.check("np.polynomial.chebyshev.chebweight(x)", chebweight(&x));
    t.check("np.polynomial.chebyshev.chebweight(0.5)", chebweight(0.5));
    t.check("np.polynomial.legendre.legweight(x)", legweight(&x));
    t.check("np.polynomial.laguerre.lagweight(x)", lagweight(&x));
    t.check("np.polynomial.hermite.hermweight(x)", hermweight(&x));
    t.check("np.polynomial.hermite_e.hermeweight(x)", hermeweight(&x));
}

#[test]
fn chebyshev_points() {
    let t = test!(chebyshev_points);
    t.check("np.polynomial.chebyshev.chebgauss(5)", chebgauss(5));
    t.fails("np.polynomial.chebyshev.chebgauss(0)", chebgauss(0));
    t.check("np.polynomial.chebyshev.chebpts1(6)", chebpts1(6));
    t.fails("np.polynomial.chebyshev.chebpts1(0)", chebpts1(0));
    t.check("np.polynomial.chebyshev.chebpts2(6)", chebpts2(6));
    t.fails("np.polynomial.chebyshev.chebpts2(1)", chebpts2(1));
    t.check(
        "np.polynomial.chebyshev.chebinterpolate(np.exp, 8)",
        chebinterpolate(np::exp, 8),
    );
    t.check(
        "np.polynomial.chebyshev.chebinterpolate(lambda x: 2 * x + 1, 0)",
        chebinterpolate(|x| 2 * x + 1, 0),
    );
    t.fails(
        "np.polynomial.chebyshev.chebinterpolate(np.exp, -1)",
        chebinterpolate(np::exp, -1),
    );
    let interpolated = Chebyshev::interpolate(np::sin, 6, [0, 2]);
    t.check(
        "[(p.coef, p.domain) for p in [np.polynomial.Chebyshev.interpolate(np.sin, 6, [0, 2])]]",
        [interpolated.map(|p| (p.coef().into_owned(), p.domain().into_owned()))],
    );
    let unknown = Chebyshev::interpolate(np::sin, 6, Domain::new().window([0, 1]));
    assert_eq!(
        unknown.unwrap_err().message(),
        "interpolate() got an unexpected keyword argument 'window'"
    );
}

#[test]
fn products_of_roots() {
    let t = test!(products_of_roots);
    let r = t.given("r = rng.normal(size=(4, 3))");
    let x = t.given("x = rng.normal(size=(2, 3))");
    t.check(
        "np.polynomial.polynomial.polyvalfromroots(x, r)",
        polyvalfromroots(&x, &r, ()),
    );
    t.check(
        "np.polynomial.polynomial.polyvalfromroots(x[0], r, tensor=False)",
        polyvalfromroots(x.get(0).unwrap(), &r, false),
    );
    t.check(
        "np.polynomial.polynomial.polyvalfromroots(2, [1, 5])",
        polyvalfromroots(2, [1, 5], ()),
    );
    t.fails(
        "np.polynomial.polynomial.polyvalfromroots(x, r, tensor=False)",
        polyvalfromroots(&x, &r, false),
    );
}

#[test]
fn helpers() {
    use polyutils::*;
    let t = test!(helpers);
    let c = t.given("c = np.array([1.5, 2, 1e-9, 0], 'f4')");
    t.check(
        "np.polynomial.polyutils.as_series([c, 1])",
        as_series((&c, 1), ()),
    );
    t.check(
        "np.polynomial.polyutils.as_series([c, [1, 0]], trim=False)",
        as_series((&c, [1, 0]), false),
    );
    t.fails(
        "np.polynomial.polyutils.as_series([[1], []])",
        as_series(([1], [0.0; 0]), ()),
    );
    t.check("np.polynomial.polyutils.trimseq(c)", trimseq(&c));
    t.check(
        "np.polynomial.polyutils.trimseq(np.array([0, 0]))",
        trimseq([0, 0]),
    );
    t.check(
        "np.polynomial.polyutils.trimcoef(c, 1e-6)",
        trimcoef(&c, 1e-6),
    );
    t.check("np.polynomial.polyutils.trimcoef(c)", trimcoef(&c, ()));
    t.check("np.polynomial.polyutils.getdomain(c)", getdomain(&c));
    t.check(
        "np.polynomial.polyutils.getdomain([3, 1, 2])",
        getdomain([3, 1, 2]),
    );
    let complex = t.given("complex = np.array([1 + 2j, -3, 4j])");
    t.check(
        "np.polynomial.polyutils.getdomain(complex)",
        getdomain(&complex),
    );
    t.check(
        "np.polynomial.polyutils.mapparms([0, 4], [-1, 1])",
        mapparms([0, 4], [-1, 1]),
    );
    t.check(
        "np.polynomial.polyutils.mapdomain(complex, [0, 4], [-1, 1])",
        mapdomain(&complex, [0, 4], [-1, 1]),
    );
    t.check(
        "np.polynomial.polyutils.mapdomain(2, np.array([0, 4]), np.array([-1j, 1]))",
        mapdomain(
            2,
            [0, 4],
            [
                np::complex128::new(0.0, -1.0),
                np::complex128::new(1.0, 0.0),
            ],
        ),
    );
    t.check(
        "[np.polynomial.polyutils.format_float(x) for x in \
            [1.0, -2.5, 1e8, 1e-4, 1.23456789012, np.float32(0.1), np.nan, -np.inf, 3, 1 + 2j]]",
        [
            format_float(1.0, false),
            format_float(-2.5, false),
            format_float(1e8, false),
            format_float(1e-4, false),
            format_float(1.23456789012, false),
            format_float(np::array(0.1f32), false),
            format_float(f64::NAN, false),
            format_float(-f64::INFINITY, false),
            format_float(3, false),
            format_float(np::complex128::new(1.0, 2.0), false),
        ],
    );
    t.check(
        "np.polynomial.polyutils.format_float(2.5e-10, parens=True)",
        format_float(2.5e-10, true),
    );
}

/// What a polynomial consists of.
type Parts = (np::Array, np::Array, np::Array, String);

fn parts<B: np::polynomial::Basis>(p: &np::polynomial::Series<B>) -> Parts {
    let window = p.window().into_owned();
    (
        p.coef().into_owned(),
        p.domain().into_owned(),
        window,
        p.symbol().to_owned(),
    )
}

#[test]
fn making_polynomials() {
    let t = test!(making_polynomials);
    t.check(
        "[(p.coef, p.domain, p.window, p.symbol) for p in [C([1, 2, 0]) for C in classes]]",
        classes!(C => parts(&C::new([1, 2, 0], ())?)),
    );
    t.check(
        "[(p.coef, p.domain, p.window, p.symbol) for p in \
            [C([1.5], [0, 2], [3.5, 4], 'z') for C in classes]]",
        classes!(C => {
            let options = Domain::new().domain([0, 2]).window([3.5, 4.0]).symbol("z");
            parts(&C::new([1.5], options)?)
        }),
    );
    t.check(
        "[(p.coef, p.domain, p.window, p.symbol) for p in \
            [C.identity([0, 3], symbol='t') for C in classes]]",
        classes!(C => parts(&C::identity(Domain::new().domain([0, 3]).symbol("t"))?)),
    );
    t.check(
        "[C.basis(3).coef for C in classes]",
        classes!(C => C::basis(3, ())?.coef().into_owned()),
    );
    t.check_close(
        "[(p.coef, p.domain, p.window, p.symbol) for p in \
            [C.fromroots([1, 5, 2.5], [0, 6]) for C in classes]]",
        classes!(C => parts(&C::fromroots([1.0, 5.0, 2.5], [0, 6])?)),
    );
    for result in classes!(C => C::new([[1, 2]], ())?.degree()) {
        t.fails("[C([[1, 2]]) for C in classes]", result);
    }
    for result in classes!(C => C::new([1, 2], [1, 2, 3])?.degree()) {
        t.fails("[C([1, 2], [1, 2, 3]) for C in classes]", result);
    }
    for result in classes!(C => C::new([1, 2], Domain::new().window([1]))?.degree()) {
        t.fails("[C([1, 2], window=[1]) for C in classes]", result);
    }
    for result in classes!(C => C::new([1, 2], Domain::new().symbol("a b"))?.degree()) {
        t.fails("[C([1, 2], symbol='a b') for C in classes]", result);
    }
    for result in classes!(C => C::basis(-1, ())?.degree()) {
        t.fails("[C.basis(-1) for C in classes]", result);
    }
    for result in classes!(C => C::fromroots([0.0; 0], ())?.degree()) {
        t.fails("[C.fromroots([]) for C in classes]", result);
    }
}

#[test]
fn operators() {
    let t = test!(operators);
    let c = t.given("c = rng.normal(size=5)");
    let d = t.given("d = rng.normal(size=3)");
    t.check(
        "[(C(c, [0, 2]) + C(d, [0, 2])).coef for C in classes]",
        classes!(C => (C::new(&c, [0, 2])? + C::new(&d, [0, 2])?).coef().into_owned()),
    );
    t.check(
        "[(C(c, [0, 2]) - 2).domain for C in classes]",
        classes!(C => (C::new(&c, [0, 2])? - 2).domain().into_owned()),
    );
    t.check(
        "[(1.5 - C(c)).coef for C in classes]",
        classes!(C => (1.5 - C::new(&c, ())?).coef().into_owned()),
    );
    t.check(
        "[(C(c) * C(d)).coef for C in classes]",
        classes!(C => (C::new(&c, ())? * &C::new(&d, ())?).coef().into_owned()),
    );
    t.check(
        "[(C(c) * [1, 2]).coef for C in classes]",
        classes!(C => (C::new(&c, ())? * [1, 2]).coef().into_owned()),
    );
    t.check(
        "[(C(c) / 4).coef for C in classes]",
        classes!(C => (C::new(&c, ())? / 4).coef().into_owned()),
    );
    t.check_close(
        "[(C(c) // C(d)).coef for C in classes]",
        classes!(C => C::new(&c, ())?.floor_divide(C::new(&d, ())?).coef().into_owned()),
    );
    t.check_close(
        "[(C(c) % C(d)).coef for C in classes]",
        classes!(C => (C::new(&c, ())? % C::new(&d, ())?).coef().into_owned()),
    );
    t.check(
        "[(7 % C(d)).coef for C in classes]",
        classes!(C => (7 % C::new(&d, ())?).coef().into_owned()),
    );
    t.check_close(
        "[tuple(p.coef for p in divmod(C(c), C(d))) for C in classes]",
        classes!(C => {
            let (quotient, rest) = C::new(&c, ())?.divmod(&C::new(&d, ())?)?;
            (quotient.coef().into_owned(), rest.coef().into_owned())
        }),
    );
    t.check(
        "[(C(d) ** 3).coef for C in classes]",
        classes!(C => C::new(&d, ())?.pow(3).coef().into_owned()),
    );
    t.check(
        "[(-C(d)).coef for C in classes]",
        classes!(C => (-C::new(&d, ())?).coef().into_owned()),
    );
    for result in classes!(C => C::new(&d, ())?.divmod(0)?.0.degree()) {
        t.fails_with(
            "[divmod(C(d), 0) for C in classes]",
            result,
            "ZeroDivisionError: division by zero",
        );
    }
}

/// Operators with polynomials that do not fit together.
#[test]
fn different_variables() {
    let t = test!(different_variables);
    let given = |options: Domain| Polynomial::new([1, 2], options);
    let p = given(().into()).unwrap();
    t.fails(
        "divmod(classes[0]([1, 2]), classes[0]([1, 2], [0, 1]))",
        p.divmod(given([0, 1].into()).unwrap()),
    );
    t.fails(
        "divmod(classes[0]([1, 2]), classes[0]([1, 2], window=[0, 1]))",
        p.divmod(given(Domain::new().window([0, 1])).unwrap()),
    );
    t.fails(
        "divmod(classes[0]([1, 2]), classes[0]([1, 2], symbol='z'))",
        p.divmod(given(Domain::new().symbol("z")).unwrap()),
    );
    assert!(p == given([-1, 1].into()).unwrap());
    assert!(p != given([0, 1].into()).unwrap());
    assert!(p.has_samecoef(&given([0, 1].into()).unwrap()));
    assert!(p.has_samedomain(&Chebyshev::new(1, ()).unwrap()));
    assert!(!p.has_samewindow(&Laguerre::new(1, ()).unwrap()));
}

#[test]
fn methods() {
    let t = test!(methods);
    let c = t.given("c = rng.normal(size=5)");
    let x = t.given("x = rng.normal(size=(2, 3))");
    t.check_close(
        "[C(c, [0, 2])(x) for C in classes]",
        classes!(C => C::new(&c, [0, 2])?.eval(&x)?),
    );
    t.check(
        "[C(c, [0, 2])(1.5) for C in classes]",
        classes!(C => C::new(&c, [0, 2])?.eval(1.5)?),
    );
    t.check_close(
        "[C(c, [0, 2]).deriv(2).coef for C in classes]",
        classes!(C => C::new(&c, [0, 2])?.deriv(2)?.coef().into_owned()),
    );
    t.check_close(
        "[C(c, [0, 2]).integ().coef for C in classes]",
        classes!(C => C::new(&c, [0, 2])?.integ(())?.coef().into_owned()),
    );
    t.check_close(
        "[C(c, [0, 2]).integ(2, k=[1, 2], lbnd=1).coef for C in classes]",
        classes!(C => {
            let options = Integ::new().m(2).k([1, 2]).lbnd(1);
            C::new(&c, [0, 2])?.integ(options)?.coef().into_owned()
        }),
    );
    t.check_close(
        "[C(c).linspace(4) for C in classes]",
        classes!(C => C::new(&c, ())?.linspace(4)?),
    );
    t.check_close(
        "[C(c).linspace(domain=[0, 3])[0] for C in classes]",
        classes!(C => C::new(&c, ())?.linspace(Linspace::new().domain([0, 3]))?.0),
    );
    t.check(
        "[C(c, [0, 3]).mapparms() for C in classes]",
        classes!(C => C::new(&c, [0, 3])?.mapparms()),
    );
    t.check(
        "[C(c).truncate(2).coef for C in classes]",
        classes!(C => C::new(&c, ())?.truncate(2)?.coef().into_owned()),
    );
    t.check(
        "[C(c).cutdeg(9).degree() for C in classes]",
        classes!(C => C::new(&c, ())?.cutdeg(9)?.degree()),
    );
    t.check(
        "[C([1, 1e-9]).trim(1e-6).coef for C in classes]",
        classes!(C => C::new([1.0, 1e-9], ())?.trim(1e-6)?.coef().into_owned()),
    );
    for result in classes!(C => C::new(&c, ())?.truncate(0)?.degree()) {
        t.fails("[C(c).truncate(0) for C in classes]", result);
    }
    for result in classes!(C => C::new(&c, ())?.deriv(-1)?.degree()) {
        t.fails("[C(c).deriv(-1) for C in classes]", result);
    }
}

/// Polynomials at the place of the variable, which includes changes of the basis.
#[test]
fn compositions() {
    let t = test!(compositions);
    let c = t.given("c = rng.normal(size=5)");
    let d = t.given("d = rng.normal(size=3)");
    t.check_close(
        "[C(c, [0, 2])(C(d)).coef for C in classes]",
        classes!(C => C::new(&c, [0, 2])?.eval(C::new(&d, ())?)?.coef().into_owned()),
    );
    t.check(
        "[C([3])(C(d)).coef for C in classes]",
        classes!(C => C::new([3], ())?.eval(&C::new(&d, ())?)?.coef().into_owned()),
    );
    t.check_close(
        "[(p.coef, p.domain, p.window, p.symbol) for p in \
            [C(c, [0, 2], symbol='z').convert() for C in classes]]",
        classes!(C => {
            let p = C::new(&c, Domain::new().domain([0, 2]).symbol("z"))?;
            parts(&p.convert(())?)
        }),
    );
    t.check_close(
        "[D.cast(C(c, [0, 2])).coef for C in classes for D in classes]",
        [
            classes!(C => Polynomial::new(&c, [0, 2])?.eval(C::identity(())?)?.coef().into_owned()),
            classes!(C => C::cast(&Chebyshev::new(&c, [0, 2])?, ())?.coef().into_owned()),
            classes!(C => C::cast(&Legendre::new(&c, [0, 2])?, ())?.coef().into_owned()),
            classes!(C => C::cast(&Laguerre::new(&c, [0, 2])?, ())?.coef().into_owned()),
            classes!(C => C::cast(&Hermite::new(&c, [0, 2])?, ())?.coef().into_owned()),
            classes!(C => C::cast(&HermiteE::new(&c, [0, 2])?, ())?.coef().into_owned()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>(),
    );
    t.check_close(
        "[C.cast(classes[0](c), [0, 3], [1, 2]).coef for C in classes]",
        classes!(C => {
            let options = Domain::new().domain([0, 3]).window([1, 2]);
            C::cast(&Polynomial::new(&c, ())?, options)?.coef().into_owned()
        }),
    );
    let error = Polynomial::identity(()).and_then(|p| p.convert(Domain::new().symbol("z")));
    assert_eq!(
        error.unwrap_err().message(),
        "convert() got an unexpected keyword argument 'symbol'"
    );
}

#[test]
fn texts() {
    use PrintStyle::*;
    let t = test!(texts);
    t.check(
        "[f'{C([1, -2.5, 0, 1e10, -3]):unicode}' for C in classes]",
        classes!(C => C::new([1.0, -2.5, 0.0, 1e10, -3.0], ())?.format(Unicode)),
    );
    t.check(
        "[f'{C([1, -2.5, 0, 1e10, -3]):ascii}' for C in classes]",
        classes!(C => C::new([1.0, -2.5, 0.0, 1e10, -3.0], ())?.format(Ascii)),
    );
    t.check(
        "[f'{C([1, 2, 3], [0, 3], symbol=\"t\"):ascii}' for C in classes]",
        classes!(C => {
            C::new([1, 2, 3], Domain::new().domain([0, 3]).symbol("t"))?.format(Ascii)
        }),
    );
    t.check(
        "[f'{C([1, 2, 3], [0, 2]):unicode}' for C in classes]",
        classes!(C => C::new([1, 2, 3], [0, 2])?.format(Unicode)),
    );
    t.check(
        "[f'{C([1, 2, 3], [-3, 3]):unicode}' for C in classes]",
        classes!(C => C::new([1, 2, 3], [-3, 3])?.format(Unicode)),
    );
    t.check(
        "[f'{C(np.arange(30) / 7):unicode}' for C in classes]",
        classes!(C => C::new(np::arange(30)? / 7, ())?.format(Unicode)),
    );
    t.check(
        "[f'{C(np.arange(12) - 1000):ascii}' for C in classes]",
        classes!(C => C::new(np::arange(12)? - 1000, ())?.format(Ascii)),
    );
    let complex = t.given("complex = np.array([1 + 2j, -3, 4j])");
    t.check(
        "[f'{C(complex):ascii}' for C in classes]",
        classes!(C => C::new(&complex, ())?.format(Ascii)),
    );
    t.check(
        "[repr(C([1, 2.5, 3])) for C in classes]",
        classes!(C => format!("{:?}", C::new([1.0, 2.5, 3.0], ())?)),
    );
    t.check(
        "[repr(C(np.arange(30) / 7, symbol='z')) for C in classes]",
        classes!(C => {
            format!("{:?}", C::new(np::arange(30)? / 7, Domain::new().symbol("z"))?)
        }),
    );
    t.check(
        "[f'{C([1, 2]):unicode}' for C in classes]",
        classes!(C => C::new([1, 2], ())?.format(Unicode)),
    );
    // The default depends on the system.
    let style = if cfg!(windows) { Ascii } else { Unicode };
    let p = Polynomial::new([1, 2], ()).unwrap();
    assert_eq!(p.to_string(), p.format(style).to_string());
}

#[test]
fn roots() {
    let t = test!(roots);
    let c = t.given("c = rng.normal(size=6)");
    let real = t.given("real = np.array([-3, 1, 4], 'f4')");
    let complex = t.given("complex = np.array([1 + 2j, 3, 4j])");
    t.check_close("each('roots', c)", each!(roots(&c)));
    t.check_close("each('roots', real)", each!(roots(&real)));
    t.check_close("each('roots', complex)", each!(roots(&complex)));
    t.check("each('roots', [1, 2])", each!(roots([1, 2])));
    t.check("each('roots', [1, 0])", each!(roots([1, 0])));
    t.check("each('roots', [0])", each!(roots([0])));
    for result in each!(roots([1.0, f64::NAN, 1.0])) {
        t.fails("each('roots', [1, np.nan, 1])", result);
    }
    t.check_close(
        "[C(c, [0, 2]).roots() for C in classes]",
        classes!(C => C::new(&c, [0, 2])?.roots()?),
    );
}

#[test]
fn quadratures() {
    let t = test!(quadratures);
    t.check_close("np.polynomial.legendre.leggauss(1)", leggauss(1));
    t.check_close("np.polynomial.legendre.leggauss(20)", leggauss(20));
    t.fails("np.polynomial.legendre.leggauss(0)", leggauss(0));
    t.check_close("np.polynomial.laguerre.laggauss(1)", laggauss(1));
    t.check_close("np.polynomial.laguerre.laggauss(20)", laggauss(20));
    t.fails("np.polynomial.laguerre.laggauss(-1)", laggauss(-1));
    t.check_close("np.polynomial.hermite.hermgauss(1)", hermgauss(1));
    t.check_close("np.polynomial.hermite.hermgauss(21)", hermgauss(21));
    t.fails("np.polynomial.hermite.hermgauss(0)", hermgauss(0));
    t.check_close("np.polynomial.hermite_e.hermegauss(1)", hermegauss(1));
    t.check_close("np.polynomial.hermite_e.hermegauss(21)", hermegauss(21));
    t.fails("np.polynomial.hermite_e.hermegauss(0)", hermegauss(0));
}

fn status(result: np::Result<(np::Array, FitStatus)>) -> impl crate::harness::Actual {
    result.map(|(coef, status)| {
        let FitStatus {
            residuals,
            rank,
            singular_values,
            rcond,
            ..
        } = status;
        (coef, (residuals, rank, singular_values, rcond))
    })
}

#[test]
fn fits() {
    let t = test!(fits);
    let x = t.given("x = np.linspace(-1, 2, 12)");
    let y = t.given("y = np.exp(x)");
    let columns = t.given("columns = rng.normal(size=(12, 3))");
    let w = t.given("w = rng.uniform(1, 2, size=12)");
    t.check_close("each('fit', x, y, 3)", each!(fit(&x, &y, 3, ())));
    t.check_close("each('fit', x, y, 0)", each!(fit(&x, &y, 0, ())));
    t.check_close(
        "each('fit', x, columns, 2)",
        each!(fit(&x, &columns, 2, ())),
    );
    t.check_close("each('fit', x, y, [3, 1])", each!(fit(&x, &y, [3, 1], ())));
    t.check_close(
        "each('fit', x, columns, [0, 3])",
        each!(fit(&x, &columns, [0, 3], ())),
    );
    t.check_close(
        "each('fit', x, y, 3, w=w)",
        each!(fit(&x, &y, 3, Polyfit::new().w(&w))),
    );
    t.check_close(
        "each('fit', x, columns, 3, w=w)",
        each!(fit(&x, &columns, 3, Polyfit::new().w(&w))),
    );
    t.check_close("each('fit', x, y, 3, 0.2)", each!(fit(&x, &y, 3, 0.2)));
    t.check_close(
        "each('fit', x, y * 1j, 2)",
        each!(fit(&x, &y * np::complex128::new(0.0, 1.0), 2, ())),
    );
    t.check_close(
        "each('fit', x.astype('f4'), y.astype('f4'), 2)",
        each!(fit(x.astype("f4").unwrap(), y.astype("f4").unwrap(), 2, ())),
    );
    t.check_close(
        "[(c, tuple(s)) for c, s in each('fit', x, y, 3, full=True)]",
        each!(fit_full(&x, &y, 3, ())).map(status),
    );
    t.check_close(
        "[(c, tuple(s)) for c, s in each('fit', x[:2], y[:2], 1, full=True, rcond=0.5)]",
        each!(fit_full(x.get(..2).unwrap(), y.get(..2).unwrap(), 1, 0.5)).map(status),
    );
    let ((), warnings) = np::warnings::catch(|| {
        t.check_close(
            "each('fit', x[:2], y[:2], 3)",
            each!(fit(x.get(..2).unwrap(), y.get(..2).unwrap(), 3, ())),
        );
    });
    assert_eq!(warnings.len(), 6);
    assert_eq!(warnings[0].message, "The fit may be poorly conditioned");
}

#[test]
fn errors_of_fits() {
    let t = test!(errors_of_fits);
    let none = [0.0; 0];
    for result in each!(fit([1, 2], [1, 2], -1, ())) {
        t.fails("each('fit', [1, 2], [1, 2], -1)", result);
    }
    for result in each!(fit([1, 2], [1, 2], none, ())) {
        t.fails("each('fit', [1, 2], [1, 2], [])", result);
    }
    for result in each!(fit([1, 2], [1, 2], 1.5, ())) {
        t.fails("each('fit', [1, 2], [1, 2], 1.5)", result);
    }
    for result in each!(fit([[1, 2]], [1, 2], 1, ())) {
        t.fails("each('fit', [[1, 2]], [1, 2], 1)", result);
    }
    for result in each!(fit(none, [1, 2], 1, ())) {
        t.fails("each('fit', [], [1, 2], 1)", result);
    }
    for result in each!(fit([1, 2], 1, 1, ())) {
        t.fails("each('fit', [1, 2], 1, 1)", result);
    }
    for result in each!(fit([1, 2], [1, 2, 3], 1, ())) {
        t.fails("each('fit', [1, 2], [1, 2, 3], 1)", result);
    }
    for result in each!(fit([1, 2], [1, 2], 1, Polyfit::new().w(1))) {
        t.fails("each('fit', [1, 2], [1, 2], 1, w=1)", result);
    }
    for result in each!(fit([1, 2], [1, 2], 1, Polyfit::new().w([1]))) {
        t.fails("each('fit', [1, 2], [1, 2], 1, w=[1])", result);
    }
}

#[test]
fn fits_of_classes() {
    let t = test!(fits_of_classes);
    let x = t.given("x = np.linspace(0, 5, 12)");
    let y = t.given("y = np.exp(x)");
    t.check_close(
        "[(p.coef, p.domain, p.window, p.symbol) for p in [C.fit(x, y, 3) for C in classes]]",
        classes!(C => parts(&C::fit(&x, &y, 3, ())?)),
    );
    t.check_close(
        "[(p.coef, p.domain, p.window, p.symbol) for p in \
            [C.fit(x, y, [0, 2], [], w=x + 1, window=[0, 1], symbol='t') for C in classes]]",
        classes!(C => {
            let options = Fit::from(C::DOMAIN).w(&x + 1).window([0, 1]).symbol("t");
            parts(&C::fit(&x, &y, [0, 2], options)?)
        }),
    );
    t.check_close(
        "[C.fit([2, 2], [1, 3], 0).domain for C in classes]",
        classes!(C => C::fit([2, 2], [1, 3], 0, ())?.domain().into_owned()),
    );
    t.check_close(
        "[(p.coef, s[1], s[2]) for p, s in [C.fit(x, y, 2, full=True) for C in classes]]",
        classes!(C => {
            let (p, status) = C::fit_full(&x, &y, 2, ())?;
            (p.coef().into_owned(), status.rank, status.singular_values)
        }),
    );
    for result in classes!(C => C::fit([[1, 2]], [1, 2], 1, ())?.degree()) {
        t.fails("[C.fit([[1, 2]], [1, 2], 1) for C in classes]", result);
    }
}
