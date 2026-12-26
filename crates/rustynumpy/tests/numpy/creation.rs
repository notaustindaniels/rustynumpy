//! New arrays.

use np::{ArrayView, FromBuffer, Like, Linspace, Logspace, Order};
use rustynumpy as np;

#[test]
fn like_others() {
    let t = test!(like_others);
    let a = t.given("a = np.arange(6, dtype='i2').reshape(2, 3)");
    t.check("np.zeros_like(a)", np::zeros_like(&a, ()));
    t.check("np.zeros_like(a, 'f4')", np::zeros_like(&a, "f4"));
    t.check(
        "np.ones_like(a, shape=(2, 1))",
        np::ones_like(&a, Like::new().shape((2, 1))),
    );
    t.check(
        "np.ones_like(a, shape=())",
        np::ones_like(&a, Like::new().shape(())),
    );
    t.check("np.full_like(a, 7.9)", np::full_like(&a, 7.9, ()));
    t.check(
        "np.full_like(a, 7.9, float)",
        np::full_like(&a, 7.9, np::float64),
    );
    t.check(
        "np.full_like(a, [1, 2, 3])",
        np::full_like(&a, [1, 2, 3], ()),
    );
    t.fails("np.full_like(a, [1, 2])", np::full_like(&a, [1, 2], ()));
    t.check(
        "np.full_like([True], False)",
        np::full_like([true], false, ()),
    );
    t.check(
        "np.array(np.zeros_like(a.T).strides)",
        np::array(np::zeros_like(a.t(), ()).unwrap().strides().to_vec()),
    );
    t.check(
        "np.array(np.zeros_like(a, order='F').strides)",
        np::array(
            np::zeros_like(&a, Like::new().order(Order::F))
                .unwrap()
                .strides()
                .to_vec(),
        ),
    );
    t.check("np.identity(3)", np::identity(3, ()));
    t.check("np.identity(2, 'i4')", np::identity(2, "i4"));
}

#[test]
fn linspace() {
    let t = test!(linspace);
    t.check("np.linspace(0, 1)", np::linspace(0, 1, ()));
    t.check("np.linspace(2.5, -1, 7)", np::linspace(2.5, -1, 7));
    t.check("np.linspace(0, 1, 1)", np::linspace(0, 1, 1));
    t.check("np.linspace(0, 1, 0)", np::linspace(0, 1, 0));
    t.check(
        "np.linspace(0, 1, 4, endpoint=False)",
        np::linspace(0, 1, Linspace::new().num(4).endpoint(false)),
    );
    t.check(
        "np.linspace(-3, 3, 5, dtype=int)",
        np::linspace(-3, 3, Linspace::new().num(5).dtype(np::int64)),
    );
    t.check(
        "np.linspace([0, 10], [1, 20], 3)",
        np::linspace([0, 10], [1, 20], 3),
    );
    t.check(
        "np.linspace([0, 10], 1, 3, axis=-1)",
        np::linspace([0, 10], 1, Linspace::new().num(3).axis(-1)),
    );
    t.check(
        "np.linspace(np.float32(0), np.float32(1), 3)",
        np::linspace(np::array(0f32), np::array(1f32), 3),
    );
    t.check(
        "np.linspace(3.497, np.float16(-4.608), 3, dtype='D')",
        np::linspace(
            3.497,
            np::array(-4.608).astype("f2").unwrap(),
            Linspace::new().num(3).dtype("D"),
        ),
    );
    t.check("np.linspace(0, 5e-324, 4)", np::linspace(0, 5e-324, 4));
    t.check(
        "np.linspace(1j, 2, 3)",
        np::linspace(np::complex128::new(0.0, 1.0), 2, 3),
    );
    t.check(
        "np.linspace(0, 10, 5, retstep=True)",
        np::linspace_step(0, 10, 5),
    );
    t.check(
        "np.linspace(0, 10, 1, retstep=True)",
        np::linspace_step(0, 10, 1),
    );
    t.fails("np.linspace(0, 1, -1)", np::linspace(0, 1, -1));
}

#[test]
fn copies() {
    let t = test!(copies);
    let a = t.given("a = np.arange(6, dtype='i2').reshape(2, 3)");
    t.check(
        "np.empty((2, 3)).shape",
        np::empty((2, 3), ()).unwrap().shape().to_vec(),
    );
    t.check("np.empty_like(a) * 0", np::empty_like(&a, ()).unwrap() * 0);
    t.check("np.copy(a)", np::copy(&a));
    t.check("np.copy(a.T)", np::copy(a.t()));
    t.check(
        "np.copy(a.T).strides",
        np::copy(a.t()).unwrap().strides().to_vec(),
    );
    t.check("np.copy(5)", np::copy(5));
    t.check(
        "np.ascontiguousarray(a.T)",
        np::ascontiguousarray(a.t(), ()),
    );
    t.check(
        "np.ascontiguousarray(a.T).strides",
        np::ascontiguousarray(a.t(), ()).unwrap().strides().to_vec(),
    );
    t.check(
        "np.ascontiguousarray(a, 'f4')",
        np::ascontiguousarray(&a, "f4"),
    );
    t.check("np.ascontiguousarray(3)", np::ascontiguousarray(3, ()));
    t.check("np.asfortranarray(3)", np::asfortranarray(3, ()));
    t.check("np.asfortranarray(a)", np::asfortranarray(&a, ()));
    t.check(
        "np.asfortranarray(a, 'f8').strides",
        np::asfortranarray(&a, "f8").unwrap().strides().to_vec(),
    );
    t.check(
        "np.asfortranarray(['a', 'bc'], 'S1')",
        np::asfortranarray(["a", "bc"], "S1"),
    );
    // Nothing is copied if the layout is right.
    let same = np::ascontiguousarray(&a, "i2").unwrap();
    assert!(np::shares_memory(&a, &same).unwrap());
    let same = np::asfortranarray(a.t(), ()).unwrap();
    assert!(np::shares_memory(&a, &same).unwrap());
}

#[test]
fn requirements() {
    let t = test!(requirements);
    let a = t.given("a = np.arange(6, dtype='i2').reshape(2, 3)");
    let no: [&str; 0] = [];
    t.check("np.require(a)", np::require(&a, (), no));
    t.check("np.require(a, 'f4')", np::require(&a, "f4", no));
    t.check(
        "np.require(a, None, ['F', 'A']).strides",
        np::require(&a, (), ["F", "A"]).unwrap().strides().to_vec(),
    );
    t.check(
        "np.require(a.T, 'i2', ['contiguous', 'W', 'OWNDATA']).strides",
        np::require(a.t(), "i2", ["contiguous", "W", "OWNDATA"])
            .unwrap()
            .strides()
            .to_vec(),
    );
    t.fails("np.require(a, None, ['Q'])", np::require(&a, (), ["Q"]));
    t.fails(
        "np.require(a, None, ['C', 'F'])",
        np::require(&a, (), ["C", "F"]),
    );
    let bytes = [0u8; 9];
    let odd = np::frombuffer(&bytes, FromBuffer::new().dtype("i1").count(8)).unwrap();
    let unaligned = np::frombuffer(&bytes, FromBuffer::new().dtype("i8").offset(1).count(1));
    let unaligned = unaligned.unwrap();
    assert!(odd.flags().aligned);
    if !unaligned.flags().aligned {
        let aligned = np::require(&unaligned, (), ["ALIGNED"]).unwrap();
        assert!(aligned.flags().aligned);
    }
    t.check("np.asarray_chkfinite(a)", np::asarray_chkfinite(&a));
    t.check(
        "np.asarray_chkfinite([1.5, 2])",
        np::asarray_chkfinite([1.5, 2.0]),
    );
    t.check("np.asarray_chkfinite(['x'])", np::asarray_chkfinite(["x"]));
    t.fails(
        "np.asarray_chkfinite([1, np.inf])",
        np::asarray_chkfinite([1.0, np::inf]),
    );
    t.fails(
        "np.asarray_chkfinite([1, np.nan * 1j])",
        np::asarray_chkfinite([np::complex128::new(0.0, np::nan)]),
    );
}

#[test]
fn bytes() {
    let t = test!(bytes);
    let bytes: Vec<u8> = (0..24).collect();
    let options = FromBuffer::new;
    t.given("b = np.arange(24, dtype='u1')");
    t.check(
        "np.frombuffer(bytes(range(24)))",
        np::frombuffer(&bytes, ()),
    );
    t.check(
        "np.frombuffer(bytes(range(24)), '>i4')",
        np::frombuffer(&bytes, ">i4"),
    );
    t.check(
        "np.frombuffer(bytes(range(24)), 'u2', 3, 5)",
        np::frombuffer(&bytes, options().dtype("u2").count(3).offset(5)),
    );
    t.check(
        "np.frombuffer(bytes(range(24)), 'S5', 2)",
        np::frombuffer(&bytes, options().dtype("S5").count(2)),
    );
    t.check(
        "np.frombuffer(bytes(range(24)), 'i1,(2,)u2', offset=4)",
        np::frombuffer(&bytes, options().dtype("i1,(2,)u2").offset(4)),
    );
    t.check(
        "np.frombuffer(bytes(range(24)), '(2,3)i2')",
        np::frombuffer(&bytes, "(2,3)i2"),
    );
    t.check(
        "np.frombuffer(bytes(range(24)), 'u1', offset=24)",
        np::frombuffer(&bytes, options().dtype("u1").offset(24)),
    );
    t.fails(
        "np.frombuffer(bytes(range(24)), 'u1', offset=25)",
        np::frombuffer(&bytes, options().dtype("u1").offset(25)),
    );
    t.fails(
        "np.frombuffer(bytes(range(24)), 'u1', offset=-1)",
        np::frombuffer(&bytes, options().dtype("u1").offset(-1)),
    );
    t.fails(
        "np.frombuffer(bytes(range(24)), 'c16')",
        np::frombuffer(&bytes, "c16"),
    );
    t.fails(
        "np.frombuffer(bytes(range(24)), 'c16', 2)",
        np::frombuffer(&bytes, options().dtype("c16").count(2)),
    );
    t.fails(
        "np.frombuffer(bytes(range(24)), 'S')",
        np::frombuffer(&bytes, "S"),
    );
    let a = t.given("a = np.arange(6, dtype='>i2').reshape(2, 3)");
    let text = |bytes: np::Result<Vec<u8>>| np::array(bytes.unwrap());
    t.check("np.frombuffer(a.tobytes(), 'u1')", text(a.tobytes(())));
    t.check(
        "np.frombuffer(a.tobytes('F'), 'u1')",
        text(a.tobytes(Order::F)),
    );
    t.check(
        "np.frombuffer(a.T.tobytes('A'), 'u1')",
        text(a.t().tobytes(Order::A)),
    );
    t.check(
        "np.frombuffer(a.T.tobytes('C'), 'u1')",
        text(a.t().tobytes(Order::C)),
    );
    t.check(
        "np.frombuffer(a[:, ::-2].tobytes(), 'u1')",
        text(a.get(np::s![:, ::-2]).unwrap().tobytes(())),
    );
    t.check("a.byteswap()", a.byteswap());
    t.check("a.T.byteswap()", a.t().byteswap());
    let c = t.given("c = np.array([1.5, 2 - 1j], dtype='c8')");
    t.check("c.byteswap().byteswap()", c.byteswap().unwrap().byteswap());
    t.check(
        "np.frombuffer(c.byteswap().tobytes(), 'u1')",
        text(c.byteswap().unwrap().tobytes(())),
    );
    let s = t.given("s = np.array([(1, 'ab'), (2, 'c')], dtype='i2,U2')");
    t.check(
        "np.frombuffer(s.byteswap().tobytes(), 'u1')",
        text(s.byteswap().unwrap().tobytes(())),
    );
    let v = t.given("v = np.array(['a'], dtype='T')");
    t.fails("v.byteswap()", v.byteswap());
    assert!(v.tobytes(()).is_err());
}

#[test]
fn flags() {
    let t = test!(flags);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    let list = |a: &ArrayView<'_>| {
        let flags = a.flags();
        (
            flags.c_contiguous,
            flags.f_contiguous,
            flags.fnc(),
            flags.forc(),
        )
    };
    t.given("names = np.array(['C', 'F', 'FNC', 'FORC'])");
    t.check("[a.flags[name] for name in names]", list(&a));
    t.check("[a.T.flags[name] for name in names]", list(&a.t()));
    t.check(
        "[a[0].flags[name] for name in names]",
        list(&a.get(0).unwrap()),
    );
    t.check(
        "[a[:, 1].flags[name] for name in names]",
        list(&a.get((.., 1)).unwrap()),
    );
    assert_eq!(
        a.flags().to_string(),
        "  C_CONTIGUOUS : True\n  F_CONTIGUOUS : False\n  ALIGNED : True"
    );
}

#[test]
fn from_functions() {
    let t = test!(from_functions);
    t.check(
        "np.fromfunction(lambda i, j: i + j, (3, 3))",
        np::fromfunction(|[i, j]| i + j, (3, 3), ()),
    );
    t.check(
        "np.fromfunction(lambda i, j: i == j, (3, 3), dtype=int)",
        np::fromfunction(|[i, j]| i.equal(&j), (3, 3), np::int64),
    );
    t.check(
        "np.fromfunction(lambda i: i * i, (4,), dtype='f4')",
        np::fromfunction(|[i]| &i * &i, 4, "f4"),
    );
    t.check(
        "np.fromfunction(lambda i, j: np.hypot(i, j), (2, 2))",
        np::fromfunction(|[i, j]| np::hypot(i, j), (2, 2), ()),
    );
    t.check(
        "np.fromfunction(lambda i: 7, (4,))",
        np::fromfunction(|[_]| 7, 4, ()),
    );
    t.fails_with(
        "np.fromfunction(lambda i: i, (2, 2))",
        np::fromfunction(|[i]| i, (2, 2), ()),
        "TypeError: the function takes 1 arrays, but the shape has 2 dimensions",
    );
    t.check(
        "np.fromiter((x * x for x in range(5)), float)",
        np::fromiter((0..5).map(|x| x * x), ()),
    );
    t.check(
        "np.fromiter(range(100), 'i2')",
        np::fromiter((0..100).filter(|_| true), "i2"),
    );
    t.check(
        "np.fromiter(['a', 'bcd'], 'U2')",
        np::fromiter(["a", "bcd"], "U2"),
    );
    t.check(
        "np.fromiter([(1, 2), (3, 4)], '(2,)i4')",
        np::fromiter([[1, 2], [3, 4]], "(2,)i4"),
    );
    t.check(
        "np.fromiter([], 'i4')",
        np::fromiter(std::iter::empty::<i32>(), "i4"),
    );
    t.fails("np.fromiter(['a'], 'U')", np::fromiter(["a"], "U"));
    t.fails("np.fromiter([1, 300], 'u1')", np::fromiter([1, 300], "u1"));
}

#[test]
fn logspace() {
    let t = test!(logspace);
    let options = Logspace::new;
    t.check("np.logspace(2, 3)", np::logspace(2, 3, ()));
    t.check("np.logspace(2, 3, 4)", np::logspace(2, 3, 4));
    t.check(
        "np.logspace(2.0, 3.0, num=4, endpoint=False)",
        np::logspace(2.0, 3.0, options().num(4).endpoint(false)),
    );
    t.check(
        "np.logspace(2, 3, num=4, base=2.0)",
        np::logspace(2, 3, options().num(4).base(2.0)),
    );
    t.check(
        "np.logspace(2, 3, num=4, base=[2.0, 3.0], axis=-1)",
        np::logspace(2, 3, options().num(4).base([2.0, 3.0]).axis(-1)),
    );
    t.check(
        "np.logspace(2, 3, num=4, base=[2.0, 3.0])",
        np::logspace(2, 3, options().num(4).base([2.0, 3.0])),
    );
    t.check(
        "np.logspace([1, 2], [[3], [4]], num=3, base=[2.0, 3.0], axis=1)",
        np::logspace(
            [1, 2],
            [[3], [4]],
            options().num(3).base([2.0, 3.0]).axis(1),
        ),
    );
    t.check(
        "np.logspace(0, 4, 5, dtype=int)",
        np::logspace(0, 4, options().num(5).dtype(np::int64)),
    );
    t.check(
        "np.logspace(np.float32(0), np.float32(1), 3)",
        np::logspace(np::array(0f32), np::array(1f32), 3),
    );
    t.check(
        "np.logspace(0, 1j, 3)",
        np::logspace(0, np::complex128::new(0.0, 1.0), 3),
    );
    t.check(
        "np.logspace(0, 1, 3, base=-2)",
        np::logspace(0, 1, options().num(3).base(-2)),
    );
    t.check("np.logspace(0, 1, 0)", np::logspace(0, 1, 0));
    t.fails("np.logspace(0, 1, -1)", np::logspace(0, 1, -1));
}

#[test]
fn geomspace() {
    let t = test!(geomspace);
    let options = Linspace::new;
    t.check("np.geomspace(1, 1000)", np::geomspace(1, 1000, ()));
    t.check("np.geomspace(1, 1000, 4)", np::geomspace(1, 1000, 4));
    t.check(
        "np.geomspace(1, 1000, num=3, endpoint=False)",
        np::geomspace(1, 1000, options().num(3).endpoint(false)),
    );
    t.check(
        "np.geomspace(1.5, 300, num=9, dtype=int)",
        np::geomspace(1.5, 300, options().num(9).dtype(np::int64)),
    );
    t.check("np.geomspace(1000, 1, 4)", np::geomspace(1000, 1, 4));
    t.check("np.geomspace(-1000, -1, 4)", np::geomspace(-1000, -1, 4));
    let i = np::complex128::new(0.0, 1.0);
    t.check(
        "np.geomspace(1j, 1000j, 4)",
        np::geomspace(i, i * 1000.0, 4),
    );
    t.check(
        "np.geomspace(-1, 1, 5, dtype=complex)",
        np::geomspace(-1, 1, options().num(5).dtype(np::complex128)),
    );
    t.check(
        "np.geomspace([1, 2], [8, 32], 3, axis=-1)",
        np::geomspace([1, 2], [8, 32], options().num(3).axis(-1)),
    );
    t.check(
        "np.geomspace([1, 2], [8, 32], 3)",
        np::geomspace([1, 2], [8, 32], 3),
    );
    t.check(
        "np.geomspace(np.float32(1), np.float32(9), 3)",
        np::geomspace(np::array(1f32), np::array(9f32), 3),
    );
    t.check("np.geomspace(2, 8, 1)", np::geomspace(2, 8, 1));
    t.check("np.geomspace(2, 8, 0)", np::geomspace(2, 8, 0));
    t.fails("np.geomspace(0, 8, 3)", np::geomspace(0, 8, 3));
    t.fails("np.geomspace(1, [2, 0], 3)", np::geomspace(1, [2, 0], 3));
    t.fails("np.geomspace(1, 8, -3)", np::geomspace(1, 8, -3));
}
