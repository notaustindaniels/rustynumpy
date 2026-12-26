//! `np.ma`: arrays with masked, i.e. missing, elements.

use np::ma::{self, FixInvalid, MakeMask, MaskOptions, MaskedArray, MaskedValues, masked};
use np::{Accumulate, Like, Var, axis};
use rustynumpy as np;

#[test]
fn creation() {
    let t = test!(creation);
    t.check(
        "np.ma.array([1, 2, 3], mask=[0, 1, 0])",
        ma::array([1, 2, 3], [0, 1, 0]),
    );
    t.check(
        "np.ma.array([[1, 2], [3, 4]], mask=True)",
        ma::array([[1, 2], [3, 4]], true),
    );
    t.check("np.ma.array([1.5, 2])", ma::array([1.5, 2.0], ()));
    t.check(
        "np.ma.array([1, 2], mask=[0, 1], dtype='f4')",
        ma::array([1, 2], MaskOptions::new().mask([0, 1]).dtype("f4")),
    );
    t.check(
        "np.ma.array([1, 2], mask=[0, 1], ndmin=2, fill_value=7)",
        ma::array(
            [1, 2],
            MaskOptions::new().mask([0, 1]).ndmin(2).fill_value(7),
        ),
    );
    t.fails(
        "np.ma.array([1, 2, 3], mask=[0, 1])",
        ma::array([1, 2, 3], [0, 1]),
    );
    let m = t.given_masked("m = np.ma.array([1, 2, 3], mask=[0, 1, 0], fill_value=9)");
    t.check("np.ma.array(m, mask=[1, 0, 0])", ma::array(&m, [1, 0, 0]));
    t.check(
        "np.ma.array(m, mask=[1, 0, 0], keep_mask=False)",
        ma::array(&m, MaskOptions::new().mask([1, 0, 0]).keep_mask(false)),
    );
    t.check(
        "np.ma.array(m, dtype=float)",
        ma::array(&m, MaskOptions::new().dtype(np::float64)),
    );
    t.check("np.ma.asarray(m)", ma::asarray(&m, ()));
    t.check("np.ma.asarray([1, 2], 'f4')", ma::asarray([1, 2], "f4"));
    t.check("np.ma.masked_all((2, 3))", ma::masked_all((2, 3), ()));
    t.check("np.ma.masked_all(2, 'i4,U3')", ma::masked_all(2, "i4,U3"));
    t.check("np.ma.masked_all_like(m)", ma::masked_all_like(&m));
    t.check("np.ma.zeros((2, 2), 'i2')", ma::zeros((2, 2), "i2"));
    t.check("np.ma.ones(3)", ma::ones(3, ()));
    t.check("np.ma.identity(3)", ma::identity(3, ()));
    t.check("np.ma.indices((2, 3))", ma::indices((2, 3), ()));
    t.check("np.ma.arange(4)", ma::arange(4));
    t.check("np.ma.arange(1, 4, 0.5)", ma::arange((1, 4, 0.5)));
    t.check("np.ma.zeros_like(m)", ma::zeros_like(&m, ()));
    t.check(
        "np.ma.ones_like(m, dtype=float)",
        ma::ones_like(&m, Like::new().dtype(np::float64)),
    );
    t.check(
        "np.ma.empty_like(m).shape",
        ma::empty_like(&m, ()).map(|m| m.shape().to_vec()),
    );
    let texts = t.given_masked("s = np.ma.array(['a', 'bc'], mask=[1, 0])");
    t.check("s", &texts);
    t.check("s.filled()", texts.filled(()));
    t.check(
        "np.ma.array(np.datetime64('2020-01-01'), mask=True)",
        ma::array(np::array("2020-01-01").astype("M8[D]").unwrap(), true),
    );
}

#[test]
fn conditions() {
    let t = test!(conditions);
    let x = t.given("x = np.array([[1.0, 2.0, np.nan], [4.0, 2.0, np.inf]])");
    let m = t.given_masked("m = np.ma.array(x, mask=[[1, 0, 0], [0, 0, 0]])");
    t.check(
        "np.ma.masked_where(x > 1, x)",
        ma::masked_where(x.greater(1), &x),
    );
    t.check(
        "np.ma.masked_where(m > 3, m)",
        ma::masked_where(m.greater(3), &m),
    );
    t.check(
        "np.ma.masked_where([0, 0], [1, 2])",
        ma::masked_where([0, 0], [1, 2]),
    );
    t.fails(
        "np.ma.masked_where([True], x)",
        ma::masked_where([true], &x),
    );
    t.check("np.ma.masked_greater(x, 2)", ma::masked_greater(&x, 2));
    t.check(
        "np.ma.masked_greater_equal(m, 2)",
        ma::masked_greater_equal(&m, 2),
    );
    t.check("np.ma.masked_less(x, 2)", ma::masked_less(&x, 2));
    t.check(
        "np.ma.masked_less_equal(x, [1, 2, 3])",
        ma::masked_less_equal(&x, [1, 2, 3]),
    );
    t.check("np.ma.masked_equal(x, 2)", ma::masked_equal(&x, 2));
    t.check("np.ma.masked_not_equal(x, 2)", ma::masked_not_equal(&x, 2));
    t.check(
        "np.ma.masked_equal(['a', 'b'], 'b')",
        ma::masked_equal(["a", "b"], "b"),
    );
    t.check("np.ma.masked_inside(x, 4, 2)", ma::masked_inside(&x, 4, 2));
    t.check(
        "np.ma.masked_outside(x, 2, 4)",
        ma::masked_outside(&x, 2, 4),
    );
    t.check("np.ma.masked_invalid(x)", ma::masked_invalid(&x));
    t.check("np.ma.masked_invalid(m)", ma::masked_invalid(&m));
    t.check("np.ma.masked_invalid([1, 2])", ma::masked_invalid([1, 2]));
    let y = t.given("y = np.array([1, 1.1, 2, 1.1, 3])");
    t.check(
        "np.ma.masked_values(y, 1.1)",
        ma::masked_values(&y, 1.1, ()),
    );
    t.check(
        "np.ma.masked_values(y, 1, atol=0.2)",
        ma::masked_values(&y, 1, MaskedValues::new().atol(0.2)),
    );
    t.check(
        "np.ma.masked_values(y, 1, rtol=0.2)",
        ma::masked_values(&y, 1, MaskedValues::new().rtol(0.2)),
    );
    t.check("np.ma.masked_values(y, 7)", ma::masked_values(&y, 7, ()));
    t.check(
        "np.ma.masked_values(np.arange(4), 2)",
        ma::masked_values(np::arange(4).unwrap(), 2, ()),
    );
    t.check("np.ma.fix_invalid(x)", ma::fix_invalid(&x, ()));
    t.check(
        "np.ma.fix_invalid(x).data",
        ma::fix_invalid(&x, ()).map(|m| m.data().clone()),
    );
    t.check(
        "np.ma.fix_invalid(m, fill_value=-1).data[:, 1:]",
        ma::fix_invalid(&m, FixInvalid::new().fill_value(-1))
            .map(|m| m.data().get((.., 1..)).unwrap().into_owned()),
    );
    t.check(
        "np.ma.fix_invalid(x[0], mask=[0, 1, 0])",
        ma::fix_invalid(x.get(0).unwrap(), FixInvalid::new().mask([0, 1, 0])),
    );
}

#[test]
fn mask_functions() {
    let t = test!(mask_functions);
    let m = t.given_masked("m = np.ma.array([1, 2, 3], mask=[0, 1, 0])");
    t.check("np.ma.getmask(m)", ma::getmask(&m));
    assert!(ma::getmask([1, 2]).is_none());
    t.check(
        "np.ma.getmask(np.ma.zeros(2, 'i4,f4'))",
        ma::getmask(ma::zeros(2, "i4,f4").unwrap()),
    );
    t.check(
        "np.ma.frombuffer(bytes([1, 0, 2, 0]), '<u2')",
        ma::frombuffer(&[1, 0, 2, 0], "<u2"),
    );
    t.check("np.ma.getmaskarray([1, 2])", ma::getmaskarray([1, 2]));
    t.check("np.ma.getdata(m)", ma::getdata(&m));
    t.check(
        "[np.ma.is_mask(np.array(x)) for x in ([True], [1])]",
        [ma::is_mask([true]), ma::is_mask([1])],
    );
    t.check("np.ma.make_mask([0, 3])", ma::make_mask([0, 3], ()));
    assert!(ma::make_mask([0, 0], ()).unwrap().is_none());
    t.check(
        "np.ma.make_mask([0, 0], shrink=False)",
        ma::make_mask([0, 0], MakeMask::new().shrink(false)),
    );
    t.check(
        "np.ma.make_mask_none((2, 2))",
        ma::make_mask_none((2, 2), ()),
    );
    t.check(
        "np.ma.make_mask_none(2, 'i4,(2,)f8')",
        ma::make_mask_none(2, "i4,(2,)f8"),
    );
    t.check(
        "np.ma.make_mask_descr('i4,f8')",
        ma::make_mask_descr("i4,f8"),
    );
    t.check(
        "np.ma.mask_or(np.array([True, False]), np.array([False, False]))",
        ma::mask_or(&np::array([true, false]), &np::array([false, false]), ()),
    );
    t.check(
        "np.ma.mask_or(np.ma.nomask, np.array([True, False]))",
        ma::mask_or(None, &np::array([true, false]), ()),
    );
    assert!(ma::mask_or(None, None, ()).unwrap().is_none());
    t.check(
        "np.ma.flatten_mask(np.array([(0, 1), (1, 0)], dtype=[('a', bool), ('b', bool)]))",
        ma::flatten_mask(
            ma::masked_all(2, "?,?")
                .and_then(|mut m| {
                    m.set_field("f0", [false, true])?;
                    m.set_field("f1", [true, false])?;
                    Ok(m.data().clone())
                })
                .unwrap(),
        ),
    );
    t.check("np.ma.is_masked(m)", ma::is_masked(&m));
    t.check("np.ma.is_masked([1])", ma::is_masked([1]));
    t.check(
        "[np.ma.isMaskedArray(m), np.ma.isMA(m.data)]",
        [ma::isMaskedArray(&m), ma::isMA(m.data())],
    );
    t.check("np.ma.count_masked(m)", ma::count_masked(&m, ()));
    let n =
        t.given_masked("n = np.ma.array(np.arange(6).reshape(2, 3), mask=[[0, 1, 1], [0, 0, 1]])");
    t.check("np.ma.count_masked(n, axis=0)", ma::count_masked(&n, 0));
    t.check("n.recordmask", n.recordmask());
}

#[test]
fn fill_values() {
    let t = test!(fill_values);
    for name in [
        "i4", "u1", "?", "f4", "c8", "S3", "U3", "U8", "M8[D]", "m8[s]",
    ] {
        let defaults = ma::default_fill_value(np::dtype(name).unwrap());
        assert!(defaults.is_ok(), "{name}: {defaults:?}");
    }
    t.check(
        "[np.array(np.ma.default_fill_value(x)) for x in (1, 1.0, 1j, True, 'a')]",
        [
            ma::default_fill_value(1),
            ma::default_fill_value(1.0),
            ma::default_fill_value(np::complex128::new(0.0, 1.0)),
            ma::default_fill_value(np::dtype("?").unwrap()),
            ma::default_fill_value(np::array("a")),
        ],
    );
    t.check(
        "[np.ma.array([0], dtype=d).fill_value for d in ('i4', 'u1', 'f4', 'S3', 'M8[D]')]",
        ["i4", "u1", "f4", "S3", "M8[D]"].map(|dtype| ma::zeros(1, dtype).map(|m| m.fill_value())),
    );
    t.check(
        "[np.ma.minimum_fill_value(np.dtype(d)) for d in ('i2', 'u4', 'f4')]",
        ["i2", "u4", "f4"].map(|dtype| ma::minimum_fill_value(np::dtype(dtype).unwrap())),
    );
    t.check(
        "[np.ma.maximum_fill_value(np.dtype(d)) for d in ('i2', 'u4', 'f4')]",
        ["i2", "u4", "f4"].map(|dtype| ma::maximum_fill_value(np::dtype(dtype).unwrap())),
    );
    let mut m = t.given_masked("m = np.ma.array([1, 2, 3], mask=[0, 1, 0], fill_value=9)");
    t.check("m.filled()", m.filled(()));
    t.check("m.filled(-1)", m.filled(-1));
    t.check("np.ma.filled(m, [5, 6, 7])", ma::filled(&m, [5, 6, 7]));
    t.check("m.filled(1.7)", m.filled(1.7));
    t.check(
        "np.ma.common_fill_value(m, m)",
        ma::common_fill_value(&m, &m),
    );
    assert!(ma::common_fill_value(&m, [1]).unwrap().is_none());
    t.fails("m.filled('a')", m.filled("a"));
    t.fails(
        "np.ma.set_fill_value(m, 'a')",
        ma::set_fill_value(&mut m, "a"),
    );
    m.set_fill_value(5).unwrap();
    assert_eq!(m.fill_value(), 5);
    ma::set_fill_value(&mut m, 6).unwrap();
    assert_eq!(m.filled(()).unwrap(), [1, 6, 3]);
    t.check("m.astype(float)", {
        m.set_fill_value(9).unwrap();
        m.astype(np::float64)
    });
    t.check(
        "m.astype('U3').filled()",
        m.astype("U3").unwrap().filled(()),
    );
}

#[test]
fn elements() {
    let t = test!(elements);
    let m = t.given_masked(
        "m = np.ma.array(np.arange(12).reshape(3, 4), mask=np.arange(12).reshape(3, 4) % 5 == 1)",
    );
    t.check("m[1]", m.get(1));
    t.check("m[0, 1]", m.get((0, 1)));
    t.check("m[0, 0]", m.get((0, 0)));
    t.check("m[:, 1:3]", m.get((.., 1..3)));
    t.check("m[[0, 2], [1, 2]]", m.get(([0, 2], [1, 2])));
    t.check("m[m > 4]", m.get(m.greater(4)));
    t.check("m[np.newaxis, ..., 0]", m.get((np::newaxis, .., 0)));
    t.fails("m[3]", m.get(3));
    t.check("m.compressed()", m.compressed());
    t.check("list(m)", m.rows().unwrap().collect::<Vec<_>>());
    t.check("m.tobytes().hex()", m.tobytes((), ()).map(hex));
    assert_eq!(m.at::<i64>((1, 1)).unwrap(), 5);
    let error = m.at::<i64>((0, 1)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Cannot convert a masked element to a Rust value."
    );
    assert_eq!(
        m.get(0).unwrap().to_vec::<i64>().unwrap(),
        [Some(0), None, Some(2), Some(3)]
    );

    let changed = |change: &dyn Fn(&mut MaskedArray) -> np::Result<()>| {
        let mut m = m.copy()?;
        change(&mut m)?;
        np::Result::Ok(m)
    };
    t.check(
        "(lambda n: (n.__setitem__(0, 9), n)[1])(m.copy())",
        changed(&|m| m.set(0, 9)),
    );
    t.check(
        "(lambda n: (n.__setitem__((slice(None), 2), np.ma.masked), n)[1])(m.copy())",
        changed(&|m| m.set((.., 2), masked)),
    );
    t.check(
        "(lambda n: (n.__setitem__(1, np.ma.array([1, 2, 3, 4], mask=[1, 0, 0, 1])), n)[1])(m.copy())",
        changed(&|m| m.set(1, [None, Some(2), Some(3), None])),
    );
    t.check(
        "(lambda n: (n.__setitem__(n > 6, 0), n)[1])(m.copy())",
        changed(&|m| m.set(m.greater(6), 0)),
    );
    t.check(
        "(lambda n: (n.harden_mask(), n.__setitem__(slice(None), 1), n)[2])(m.copy())",
        changed(&|m| {
            m.harden_mask();
            m.set(.., 1)
        }),
    );
    t.check(
        "(lambda n: (setattr(n, 'mask', [1, 0, 0, 1]), n)[1])(m.copy())",
        changed(&|m| m.set_mask([1, 0, 0, 1])),
    );
    t.check(
        "(lambda n: (setattr(n, 'mask', False), n)[1])(m.copy())",
        changed(&|m| m.set_mask(false)),
    );
    t.check(
        "(lambda n: (n.put([0, 1, -1], [7, 8]), n)[1])(m.copy())",
        changed(&|m| m.put([0, 1, -1], [7, 8], ())),
    );
    t.check(
        "(lambda n: (n.put([0, 1], np.ma.array([7, 8], mask=[1, 0])), n)[1])(m.copy())",
        changed(&|m| m.put([0, 1], [None, Some(8)], ())),
    );
    t.check(
        "(lambda n: (n.harden_mask(), n.put([0, 1, 2], [7, 8, 9]), n)[2])(m[0].copy())",
        changed(&|m| {
            *m = m.get(0)?;
            m.harden_mask();
            m.put([0, 1, 2], [7, 8, 9], ())
        }),
    );
    t.check(
        "(lambda n: (np.ma.putmask(n, n > 5, [[-1], [-2], [-3]]), n)[1])(m.copy())",
        changed(&|m| {
            let is_greater = m.greater(5);
            ma::putmask(m, is_greater.data(), [[-1], [-2], [-3]])
        }),
    );
}

fn hex(bytes: Vec<u8>) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn selections() {
    let t = test!(selections);
    let m = t
        .given_masked("m = np.ma.array(np.arange(6.0).reshape(2, 3), mask=[[0, 1, 0], [0, 0, 1]])");
    t.check("m.take([0, 1, 5])", m.take([0, 1, 5], ()));
    t.check("m.take([1, 1], axis=1)", m.take([1, 1], 1));
    t.check("np.ma.take(m, [2, 0], axis=-1)", ma::take(&m, [2, 0], -1));
    t.check(
        "m.take(np.ma.array([0, 2], mask=[1, 0]))",
        m.take([None, Some(2)], ()),
    );
    t.check(
        "m.compress([True, False, True], axis=1)",
        m.compress([true, false, true], 1),
    );
    t.check(
        "np.ma.compress([1, 0, 1], m)",
        ma::compress([1, 0, 1], &m, ()),
    );
    t.check("m.nonzero()", m.nonzero());
    t.check("m.diagonal()", m.diagonal(()));
    t.check("np.ma.diagonal(m, 1)", ma::diagonal(&m, 1));
    t.check(
        "np.ma.where(m > 2, m, -m)",
        ma::where_(m.greater(2), &m, -&m),
    );
    t.check(
        "np.ma.where(m.data > 2, m, np.ma.masked)",
        ma::where_(m.data().greater(2), &m, masked),
    );
    t.check(
        "np.ma.where([True, False], 1, 2.5)",
        ma::where_([true, false], 1, 2.5),
    );
    t.check(
        "np.ma.choose([0, 1, 1], [m[0], [7, 8, 9]])",
        ma::choose([0, 1, 1], (m.get(0).unwrap(), [7, 8, 9]), ()),
    );
    t.check(
        "np.ma.choose(np.ma.array([0, 1, 5], mask=[0, 1, 0]), [[1, 2, 3], [4, 5, 6]], mode='clip')",
        ma::choose(
            [Some(0), None, Some(5)],
            [[1, 2, 3], [4, 5, 6]],
            np::ClipMode::Clip,
        ),
    );
    t.fails(
        "np.ma.choose([0, 2], [[1, 2], [3, 4]])",
        ma::choose([0, 2], [[1, 2], [3, 4]], ()),
    );
}

#[test]
fn operators() {
    let t = test!(operators);
    let a = t.given_masked("a = np.ma.array([1, 2, 0, -4], mask=[0, 1, 0, 0])");
    let b = t.given_masked("b = np.ma.array([2.0, 0, 0, 3], mask=[0, 0, 0, 1], fill_value=3)");
    let f = t.given_masked("f = np.ma.array([1.5, -2, 0], dtype='f4', mask=[0, 0, 1])");
    t.check("a + b", &a + &b);
    t.check("a - 1", &a - 1);
    t.check("a - 1", a.clone() - 1);
    t.check("1 - a", 1 - &a);
    t.check("a * b", &a * &b);
    t.check("b * a", &b * &a);
    t.check("a / b", &a / &b);
    t.check("1 / a", 1 / &a);
    t.check("a % 3", &a % 3);
    t.check("3 % a", 3 % &a);
    t.check("a // b", a.floor_divide(&b));
    t.check("a // -3", a.floor_divide(-3));
    t.check("a ** 2", a.pow(2));
    t.check(
        "b ** a.astype(float)",
        b.pow(a.astype(np::float64).unwrap()),
    );
    t.check("f * 2", &f * 2);
    t.check("f * 2.0", &f * 2.0);
    t.check(
        "f + a.data[:3].astype('f4')",
        &f + a.data().get(..3).unwrap().astype("f4").unwrap(),
    );
    t.check("a.data + a", a.data() + &a);
    t.check("-a", -&a);
    t.check("abs(a)", a.abs());
    t.check("~a", !&a);
    t.check("a & 3", &a & 3);
    t.check("a | 1", &a | 1);
    t.check("a ^ a", &a ^ &a);
    t.check("a << 2", &a << 2);
    t.check("a >> 1", &a >> 1);
    t.check("a + np.ma.masked", &a + masked);
    t.check("a == b", a.equal(&b));
    t.check("a != b", a.not_equal(&b));
    t.check("a < b", a.less(&b));
    t.check("a <= 1", a.less_equal(1));
    t.check("a > 0", a.greater(0));
    t.check("a >= b", a.greater_equal(&b));
    t.check("a == a", a.equal(&a));
    t.check("b == 0", b.equal(0));

    let updated = |update: &dyn Fn(&mut MaskedArray)| {
        let mut b = b.clone();
        update(&mut b);
        b
    };
    t.check("(b.copy().__iadd__(a))", updated(&|b| *b += &a));
    t.check("(b.copy().__isub__(1))", updated(&|b| *b -= 1));
    t.check("(b.copy().__imul__(a))", updated(&|b| *b *= &a));
    t.check("(b.copy().__itruediv__(a))", updated(&|b| *b /= &a));
    t.check(
        "(b.copy().__ifloordiv__(a))",
        updated(&|b| b.floor_divide_assign(&a)),
    );
    t.check("(b.copy().__ipow__(-1))", updated(&|b| b.pow_assign(-1)));
    // The original has not changed.
    t.check("b", &b);
}

#[test]
fn functions() {
    let t = test!(functions);
    let x = t.given_masked(
        "x = np.ma.array([-2.0, -1, -0.5, 0, 0.5, 1, 3, 100], mask=[0, 0, 0, 0, 1, 0, 0, 0])",
    );
    macro_rules! unary {
        ($($code:literal $name:ident;)*) => { $(t.check($code, ma::$name(&x));)* };
    }
    unary! {
        "np.ma.absolute(x)" absolute;
        "np.ma.abs(x)" abs;
        "np.ma.arccos(x)" arccos;
        "np.ma.arccosh(x)" arccosh;
        "np.ma.arcsin(x)" arcsin;
        "np.ma.arcsinh(x)" arcsinh;
        "np.ma.arctan(x)" arctan;
        "np.ma.arctanh(x)" arctanh;
        "np.ma.ceil(x)" ceil;
        "np.ma.conjugate(x)" conjugate;
        "np.ma.cos(x)" cos;
        "np.ma.cosh(x)" cosh;
        "np.ma.exp(x)" exp;
        "np.ma.fabs(x)" fabs;
        "np.ma.floor(x)" floor;
        "np.ma.log(x)" log;
        "np.ma.log10(x)" log10;
        "np.ma.log2(x)" log2;
        "np.ma.logical_not(x)" logical_not;
        "np.ma.negative(x)" negative;
        "np.ma.sin(x)" sin;
        "np.ma.sinh(x)" sinh;
        "np.ma.sqrt(x)" sqrt;
        "np.ma.tan(x)" tan;
        "np.ma.tanh(x)" tanh;
    }
    t.check("np.ma.angle(x)", ma::angle(&x, ()));
    t.check("np.ma.angle(x, deg=True)", ma::angle(&x, true));
    t.check("np.ma.sqrt(-1)", ma::sqrt(-1));
    t.check("np.ma.sqrt(4)", ma::sqrt(4));
    t.check("np.ma.log([0, 1])", ma::log([0, 1]));

    let a = t.given_masked("a = np.ma.array([[7, 5, 0], [-3, 2, 1]], mask=[[0, 1, 0], [0, 0, 0]])");
    let b = t.given_masked("b = np.ma.array([2, 0, 3], mask=[0, 0, 1])");
    macro_rules! binary {
        ($($code:literal $name:ident;)*) => { $(t.check($code, ma::$name(&a, &b));)* };
    }
    binary! {
        "np.ma.add(a, b)" add;
        "np.ma.arctan2(a, b)" arctan2;
        "np.ma.bitwise_and(a, b)" bitwise_and;
        "np.ma.bitwise_or(a, b)" bitwise_or;
        "np.ma.bitwise_xor(a, b)" bitwise_xor;
        "np.ma.divide(a, b)" divide;
        "np.ma.true_divide(a, b)" true_divide;
        "np.ma.equal(a, b)" equal;
        "np.ma.floor_divide(a, b)" floor_divide;
        "np.ma.fmod(a, b)" fmod;
        "np.ma.greater(a, b)" greater;
        "np.ma.greater_equal(a, b)" greater_equal;
        "np.ma.hypot(a, b)" hypot;
        "np.ma.less(a, b)" less;
        "np.ma.less_equal(a, b)" less_equal;
        "np.ma.logical_and(a, b)" logical_and;
        "np.ma.logical_or(a, b)" logical_or;
        "np.ma.logical_xor(a, b)" logical_xor;
        "np.ma.multiply(a, b)" multiply;
        "np.ma.not_equal(a, b)" not_equal;
        "np.ma.remainder(a, b)" remainder;
        "np.ma.subtract(a, b)" subtract;
        "np.ma.maximum(a, b)" maximum;
        "np.ma.minimum(a, b)" minimum;
        "np.ma.power(a, b)" power;
    }
    t.check("np.ma.left_shift(b, 1)", ma::left_shift(&b, 1));
    t.check("np.ma.right_shift(b, 1)", ma::right_shift(&b, 1));
    t.check("np.ma.power([-4.0, 4], 0.5)", ma::power([-4.0, 4.0], 0.5));
    t.check("np.ma.power([0.0, 4], -1.0)", ma::power([0.0, 4.0], -1.0));
    t.check("np.ma.add(1, 2.5)", ma::add(1, 2.5));
    t.check("np.ma.add(1, np.ma.masked)", ma::add(1, masked));
    t.check("np.ma.divide(1, 0)", ma::divide(1, 0));
    t.fails("np.ma.add([1, 2], [1, 2, 3])", ma::add([1, 2], [1, 2, 3]));
}

#[test]
fn ufunc_methods() {
    let t = test!(ufunc_methods);
    let a = t.given_masked("a = np.ma.array([[7, 5, 0], [-3, 2, 1]], mask=[[0, 1, 0], [0, 1, 0]])");
    t.check("np.ma.add.reduce(a)", ma::ufunc::ADD.reduce(&a, ()));
    t.check("np.ma.add.reduce(a, axis=1)", ma::ufunc::ADD.reduce(&a, 1));
    t.check(
        "np.ma.multiply.reduce(a, axis=1)",
        ma::ufunc::MULTIPLY.reduce(&a, 1),
    );
    t.check(
        "np.ma.logical_or.reduce(a > 5)",
        ma::ufunc::LOGICAL_OR.reduce(a.greater(5), ()),
    );
    t.check("np.ma.add.accumulate(a)", ma::ufunc::ADD.accumulate(&a, ()));
    t.check(
        "np.ma.add.accumulate(a, axis=1)",
        ma::ufunc::ADD.accumulate(&a, 1),
    );
    t.check(
        "np.ma.multiply.outer(a[0], [1, 2, 3])",
        ma::ufunc::MULTIPLY.outer(a.get(0).unwrap(), [1, 2, 3]),
    );
    t.check(
        "np.ma.maximum.reduce(a, axis=0)",
        ma::ufunc::MAXIMUM.reduce(&a, 0),
    );
    t.check(
        "np.ma.minimum.reduce(a, axis=1)",
        ma::ufunc::MINIMUM.reduce(&a, 1),
    );
    t.check(
        "np.ma.maximum.outer(a[0], [1, 2, 3])",
        ma::ufunc::MAXIMUM.outer(a.get(0).unwrap(), [1, 2, 3]),
    );
    t.check("np.ma.alltrue(a)", ma::alltrue(&a, ()));
    t.check("np.ma.sometrue(a, axis=1)", ma::sometrue(&a, 1));
}

#[test]
fn reductions() {
    let t = test!(reductions);
    let a = t.given_masked(
        "a = np.ma.array(rng.integers(-50, 50, (3, 4)), mask=rng.random((3, 4)) < 0.3)",
    );
    let x = t.given_masked(
        "x = np.ma.array(rng.normal(size=(3, 4)), mask=[[1, 0, 1, 0], [1, 0, 0, 0], [1, 1, 0, 0]])",
    );
    let f =
        t.given_masked("f = np.ma.array(rng.normal(size=5).astype('f4'), mask=[1, 0, 0, 0, 0])");
    let h =
        t.given_masked("h = np.ma.array(rng.normal(size=5).astype('f2'), mask=[1, 0, 0, 0, 0])");
    let c = t.given_masked("c = np.ma.array(rng.normal(size=4) + 1j, mask=[1, 0, 0, 0])");
    let all = t.given_masked("all = np.ma.masked_all((2, 2))");
    let none = t.given_masked("none = np.ma.array(rng.normal(size=(2, 3)))");
    let empty =
        t.given_masked("empty = np.ma.array(np.zeros((0, 3)), mask=np.zeros((0, 3), bool))");
    macro_rules! each {
        ($($name:ident $all:literal $first:literal $last:literal $keep:literal;)*) => {$(
            t.check($all, [&a, &x, &f, &h, &all, &none].map(|m| m.$name(())));
            t.check($first, [&a, &x, &all, &none].map(|m| m.$name(0)));
            t.check($last, [&a, &x, &f, &h, &all, &none].map(|m| m.$name(-1)));
            t.check($keep, [&a, &x, &all, &none].map(|m| m.$name(axis(1).keepdims(true))));
        )*};
    }
    each! {
        count "[m.count() for m in (a, x, f, h, all, none)]"
            "[m.count(0) for m in (a, x, all, none)]"
            "[m.count(-1) for m in (a, x, f, h, all, none)]"
            "[m.count(1, keepdims=True) for m in (a, x, all, none)]";
        sum "[m.sum() for m in (a, x, f, h, all, none)]"
            "[m.sum(0) for m in (a, x, all, none)]"
            "[m.sum(-1) for m in (a, x, f, h, all, none)]"
            "[m.sum(1, keepdims=True) for m in (a, x, all, none)]";
        prod "[m.prod() for m in (a, x, f, h, all, none)]"
            "[m.prod(0) for m in (a, x, all, none)]"
            "[m.prod(-1) for m in (a, x, f, h, all, none)]"
            "[m.prod(1, keepdims=True) for m in (a, x, all, none)]";
        mean "[m.mean() for m in (a, x, f, h, all, none)]"
            "[m.mean(0) for m in (a, x, all, none)]"
            "[m.mean(-1) for m in (a, x, f, h, all, none)]"
            "[m.mean(1, keepdims=True) for m in (a, x, all, none)]";
        min "[m.min() for m in (a, x, f, h, all, none)]"
            "[m.min(0) for m in (a, x, all, none)]"
            "[m.min(-1) for m in (a, x, f, h, all, none)]"
            "[m.min(1, keepdims=True) for m in (a, x, all, none)]";
        max "[m.max() for m in (a, x, f, h, all, none)]"
            "[m.max(0) for m in (a, x, all, none)]"
            "[m.max(-1) for m in (a, x, f, h, all, none)]"
            "[m.max(1, keepdims=True) for m in (a, x, all, none)]";
        ptp "[m.ptp() for m in (a, x, f, h, all, none)]"
            "[m.ptp(0) for m in (a, x, all, none)]"
            "[m.ptp(-1) for m in (a, x, f, h, all, none)]"
            "[m.ptp(1, keepdims=True) for m in (a, x, all, none)]";
        any "[m.any() for m in (a, x, f, h, all, none)]"
            "[m.any(0) for m in (a, x, all, none)]"
            "[m.any(-1) for m in (a, x, f, h, all, none)]"
            "[m.any(1, keepdims=True) for m in (a, x, all, none)]";
        all "[m.all() for m in (a, x, f, h, all, none)]"
            "[m.all(0) for m in (a, x, all, none)]"
            "[m.all(-1) for m in (a, x, f, h, all, none)]"
            "[m.all(1, keepdims=True) for m in (a, x, all, none)]";
        argmin "[m.argmin() for m in (a, x, f, h, all, none)]"
            "[m.argmin(0) for m in (a, x, all, none)]"
            "[m.argmin(-1) for m in (a, x, f, h, all, none)]"
            "[m.argmin(1, keepdims=True) for m in (a, x, all, none)]";
        argmax "[m.argmax() for m in (a, x, f, h, all, none)]"
            "[m.argmax(0) for m in (a, x, all, none)]"
            "[m.argmax(-1) for m in (a, x, f, h, all, none)]"
            "[m.argmax(1, keepdims=True) for m in (a, x, all, none)]";
        var "[m.var() for m in (a, x, f, h, all, none)]"
            "[m.var(0) for m in (a, x, all, none)]"
            "[m.var(-1) for m in (a, x, f, h, all, none)]"
            "[m.var(1, keepdims=True) for m in (a, x, all, none)]";
        std "[m.std() for m in (a, x, f, h, all, none)]"
            "[m.std(0) for m in (a, x, all, none)]"
            "[m.std(-1) for m in (a, x, f, h, all, none)]"
            "[m.std(1, keepdims=True) for m in (a, x, all, none)]";
    }
    t.check("c.sum()", c.sum(()));
    t.check("c.mean()", c.mean(()));
    t.check("c.var()", c.var(()));
    t.check("x.sum((0, 1))", x.sum((0, 1)));
    t.check("x.sum(1, dtype='f4')", x.sum(axis(1).dtype("f4")));
    t.check("x.var(0, ddof=1)", x.var(axis(0).ddof(1)));
    t.check("x.std(ddof=3)", x.std(Var::new().ddof(3)));
    t.check("a.mean(0, dtype='f4')", a.mean(axis(0).dtype("f4")));
    t.check("empty.sum(0)", empty.sum(0));
    t.check("empty.sum()", empty.sum(()));
    t.check("empty.mean(0)", empty.mean(0));
    t.check("empty.count(1)", empty.count(1));
    t.fails("empty.min()", empty.min(()));
    t.fails("x.sum(2)", x.sum(2));
    t.check("x.cumsum()", x.cumsum(()));
    t.check("x.cumsum(0)", x.cumsum(0));
    t.check("a.cumprod(1)", a.cumprod(1));
    t.check(
        "a.cumsum(1, dtype='f4')",
        a.cumsum(Accumulate::new().axis(1).dtype("f4")),
    );
    t.check("x.anom()", x.anom(()));
    t.check("x.anom(0)", x.anom(0));
    t.check("a.anom(1)", a.anom(1));
    t.check("x.round(2)", x.round(2));
    t.check("np.ma.around(a, -1)", ma::around(&a, -1));
    t.check("np.ma.sum(a, 0)", ma::sum(&a, 0));
    t.check("np.ma.product(a, 0)", ma::product(&a, 0));
    t.check("np.ma.amax([3, 4])", ma::amax([3, 4], ()));
    let s = t.given_masked(
        "s = np.ma.array(['2020-01-01', '2021-01-01', '2019-05-05'], 'M8[D]', mask=[0, 0, 1])",
    );
    t.check("s.max()", s.max(()));
    t.check("s.min()", s.min(()));
    let b = t.given_masked("b = np.ma.array([True, False, True], mask=[0, 1, 0])");
    t.check(
        "[b.sum(), b.min(), b.max(), b.mean(), b.any()]",
        [b.sum(()), b.min(()), b.max(()), b.mean(()), b.any(())],
    );
}

#[test]
fn printing() {
    let t = test!(printing);
    macro_rules! both {
        ($($given:literal $str:literal $repr:literal;)*) => {$({
            let m = t.given_masked($given);
            t.check($str, m.to_string());
            t.check($repr, format!("{m:?}"));
        })*};
    }
    both! {
        "a = np.ma.array([1, 2, 3], mask=[0, 1, 0])" "str(a)" "repr(a)";
        "b = np.ma.array([1.5, 2, 1e300])" "str(b)" "repr(b)";
        "c = np.ma.array([[1.5, 2], [0.1, 4]], mask=[[0, 1], [0, 0]])" "str(c)" "repr(c)";
        "d = np.ma.array([0.1, 2], dtype='f4', mask=[0, 1])" "str(d)" "repr(d)";
        "e = np.ma.masked_all((2, 2))" "str(e)" "repr(e)";
        "f = np.ma.array(np.arange(3000), mask=np.arange(3000) % 7 == 0)" "str(f)" "repr(f)";
        "g = np.ma.array(np.arange(3000.0).reshape(2, 1500), mask=np.arange(3000).reshape(2, 1500) % 7 == 0)" "str(g)" "repr(g)";
        "h = np.ma.array(['a', 'bcd'], mask=[0, 1])" "str(h)" "repr(h)";
        "i = np.ma.array([b'a', b'bcd'], mask=[0, 1])" "str(i)" "repr(i)";
        "j = np.ma.array(['2020-01-01', 'NaT', '2021-01-01'], 'M8[D]', mask=[0, 0, 1])" "str(j)" "repr(j)";
        "k = np.ma.array([1 + 2j, 3], mask=[0, 1])" "str(k)" "repr(k)";
        "l = np.ma.array([], dtype='i4')" "str(l)" "repr(l)";
        "m = np.ma.array([True, False], mask=[0, 1], fill_value=False)" "str(m)" "repr(m)";
        "n = np.ma.array([[1, 2, 3]], mask=[[0, 1, 0]], fill_value=7)" "str(n)" "repr(n)";
        "o = np.ma.array(5)" "str(o)" "repr(o)";
        "p = np.ma.array([(1, 2.5), (3, 4)], dtype=[('x', int), ('y', float)], mask=[(0, 1), (0, 0)])" "str(p)" "repr(p)";
        "q = np.ma.array([1.5, -2], dtype='f2', mask=[0, 1])" "str(q)" "repr(q)";
        "r = np.ma.array([1, 2], dtype='u2', mask=[0, 1])" "str(r)" "repr(r)";
        "s = np.ma.array([1, 2], dtype='m8[s]', mask=[0, 1])" "str(s)" "repr(s)";
        "u = np.ma.array(np.arange(8).reshape(2, 2, 2), mask=np.arange(8).reshape(2, 2, 2) == 3)" "str(u)" "repr(u)";
    }
    assert_eq!(
        format!("{:?}", ma::array(5, true).unwrap()).lines().next(),
        Some("masked_array(data=--,")
    );
    assert_eq!(
        format!(
            "{:>4}|{:.1}",
            ma::array(5, true).unwrap(),
            ma::array(1.25, ()).unwrap()
        ),
        "  --|1.2"
    );
}
