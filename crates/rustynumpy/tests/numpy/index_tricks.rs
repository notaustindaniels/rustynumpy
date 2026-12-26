//! Grids, and arrays of indices.

use np::{Array, Arrays, FillDiagonal, Meshgrid, points};
use rustynumpy as np;

#[test]
fn index_grids() {
    let t = test!(index_grids);
    t.check("np.indices((2, 3))", np::indices((2, 3), ()));
    t.check("np.indices((2, 3), 'f4')", np::indices((2, 3), "f4"));
    t.check("np.indices((4,))", np::indices(4, ()));
    t.check("np.indices(())", np::indices((), ()));
    t.check("np.indices((2, 0))", np::indices((2, 0), ()));
    t.check(
        "np.indices((2, 3, 2), sparse=True)",
        np::indices_sparse((2, 3, 2), ()),
    );
    t.check(
        "np.indices((2, 1), 'u1', True)",
        np::indices_sparse((2, 1), "u1"),
    );
    t.check("np.indices((), sparse=True)", np::indices_sparse((), ()));
    t.fails("np.indices((2, -1))", np::indices((2, -1), ()));
}

#[test]
fn meshgrid() {
    let t = test!(meshgrid);
    let options = Meshgrid::new;
    let x = t.given("x = np.array([1, 2, 3], dtype='i2')");
    let y = t.given("y = np.array([0.5, 1.5])");
    t.check("np.meshgrid(x, y)", np::meshgrid((&x, &y), ()));
    t.check(
        "np.meshgrid(x, y, indexing='ij')",
        np::meshgrid((&x, &y), "ij"),
    );
    t.check(
        "np.meshgrid(x, y, sparse=True)",
        np::meshgrid((&x, &y), options().sparse(true)),
    );
    t.check(
        "np.meshgrid(x, y, sparse=True, indexing='ij')",
        np::meshgrid((&x, &y), options().sparse(true).indexing("ij")),
    );
    t.check(
        "np.meshgrid(x, y, ['a', 'b'], [True])",
        np::meshgrid((&x, &y, ["a", "b"], [true]), ()),
    );
    t.check("np.meshgrid(x)", np::meshgrid([&x], ()));
    t.check("np.meshgrid(x, 5)", np::meshgrid((&x, 5), ()));
    t.check("np.meshgrid(x, [])", np::meshgrid((&x, [0.0; 0]), ()));
    t.check(
        "np.meshgrid([[1, 2], [3, 4]], 5)",
        np::meshgrid(([[1, 2], [3, 4]], 5), ()),
    );
    t.check("np.meshgrid()", np::meshgrid(Vec::<Array>::new(), ()));
    t.fails(
        "np.meshgrid(x, y, indexing='notvalid')",
        np::meshgrid((&x, &y), "notvalid"),
    );
}

#[test]
fn mgrid() {
    let t = test!(mgrid);
    t.check("np.mgrid[0:5, 0:3]", np::mgrid((0..5, 0..3)));
    t.check("np.mgrid[0:5]", np::mgrid(0..5));
    t.check("np.mgrid[0:5,]", np::mgrid((0..5,)));
    t.check("np.mgrid[:5, 1:3]", np::mgrid((5, 1..3)));
    t.check("np.mgrid[-1:1:5j]", np::mgrid(points(-1, 1, 5)));
    t.check(
        "np.mgrid[-1:1:5j, 0:3]",
        np::mgrid((points(-1, 1, 5), 0..3)),
    );
    t.check(
        "np.mgrid[0:10:4, 5:2:-1]",
        np::mgrid(((0, 10, 4), (5, 2, -1))),
    );
    t.check(
        "np.mgrid[0:1:0.25, 2:4]",
        np::mgrid(((0.0, 1.0, 0.25), 2..4)),
    );
    t.check(
        "np.mgrid[0:1:0.1]",
        np::mgrid([(0.0, 1.0, 0.1)]).unwrap().get(0),
    );
    t.check("np.mgrid[1:2:1j, 0:2]", np::mgrid((points(1, 2, 1), 0..2)));
    t.check("np.mgrid[1:2:1j]", np::mgrid(points(1, 2, 1)));
    t.check("np.mgrid[1:2:0j, 0:2]", np::mgrid((points(1, 2, 0), 0..2)));
    t.check(
        "np.mgrid[1:2:-3j, 0:2]",
        np::mgrid((points(1, 2, -3), 0..2)),
    );
    t.check(
        "np.mgrid[np.float32(0.1):np.float32(0.33):np.float32(0.1),]",
        np::mgrid(((0.1f32, 0.33f32, 0.1f32),))
            .unwrap()
            .astype("f4"),
    );
    t.check("np.mgrid[0:0, 0:3]", np::mgrid((0..0, 0..3)));
    t.check(
        "np.mgrid[0:2, 0:2, 0:2, 0:1]",
        np::mgrid(vec![0..2, 0..2, 0..2, 0..1]),
    );
    t.fails("np.mgrid[0:5, 3:0]", np::mgrid((0..5, 3..0)));
    t.fails("np.mgrid[0:5:0, 0:3]", np::mgrid(((0, 5, 0), 0..3)));
}

#[test]
fn ogrid() {
    let t = test!(ogrid);
    t.check("np.ogrid[0:5, 0:3]", np::ogrid((0..5, 0..3)));
    t.check("[np.ogrid[0:5]]", np::ogrid(0..5));
    t.check(
        "np.ogrid[-1:1:5j, 0:3]",
        np::ogrid((points(-1, 1, 5), 0..3)),
    );
    t.check(
        "np.ogrid[0:1:0.1, 1:3, 3:0:-1]",
        np::ogrid(((0.0, 1.0, 0.1), 1..3, (3, 0, -1))),
    );
    t.check("np.ogrid[3:0, 0:2]", np::ogrid((3..0, 0..2)));
    t.fails("np.ogrid[0:5:0, 0:3]", np::ogrid(((0, 5, 0), 0..3)));
}

#[test]
fn rows() {
    let t = test!(rows);
    let x = t.given("x = np.array([7, 8], dtype='i2')");
    let m = t.given("m = np.arange(6.0).reshape(2, 3)");
    t.check("np.r_[0, x, 1:4]", np::r_((0, &x, 1..4)));
    t.check("np.r_[x, 5]", np::r_((&x, 5)));
    t.check("np.r_[x, 1.5]", np::r_((&x, 1.5)));
    t.check("np.r_[1, 2, 3.5]", np::r_((1, 2, 3.5)));
    t.check("np.r_[1, 2, 3]", np::r_([1, 2, 3]));
    t.check("np.r_[True, x > 7]", np::r_((true, x.greater(7))));
    t.check(
        "np.r_[-1:1:6j, [0] * 3, 5, 6]",
        np::r_((points(-1, 1, 6), [0, 0, 0], 5, 6)),
    );
    t.check("np.r_[0:10:4, 0.5:2]", np::r_(((0, 10, 4), 0.5..2.0)));
    t.check("np.r_[2:5]", np::r_(2..5));
    t.check("np.r_[m, m]", np::r_((&m, &m)));
    t.check("np.r_[m, m]", np::r_([&m, &m]));
    t.check("np.r_[['a'], ['bcd']]", np::r_((["a"], ["bcd"])));
    t.fails("np.r_[m, x]", np::r_((&m, &x)));
    t.fails("np.r_[()]", np::r_(Vec::<Array>::new()));
    t.fails(
        "np.r_[np.array([1], 'u1'), 300]",
        np::r_((np::array([1u8]), 300)),
    );
}

#[test]
fn columns() {
    let t = test!(columns);
    let x = t.given("x = np.array([7, 8], dtype='i2')");
    let m = t.given("m = np.arange(6.0).reshape(2, 3)");
    t.check("np.c_[x, x]", np::c_((&x, &x)));
    t.check("np.c_[x, m, 0:2]", np::c_((&x, &m, 0..2)));
    t.check(
        "np.c_[[[1, 2, 3]], 0, 0, [[4]]]",
        np::c_(([[1, 2, 3]], 0, 0, [[4]])),
    );
    t.check("np.c_[0:3, 0:1:3j]", np::c_((0..3, points(0, 1, 3))));
    t.check("np.c_[1, 2]", np::c_((1, 2)));
    t.check("np.c_[0:3]", np::c_(0..3));
    t.check(
        "np.c_[np.ones((2, 2, 1)), np.zeros((2, 2, 2))]",
        np::c_([
            np::ones((2, 2, 1), ()).unwrap(),
            np::zeros((2, 2, 2), ()).unwrap(),
        ]),
    );
    t.fails("np.c_[x, 0]", np::c_((&x, 0)));
}

#[test]
fn open_mesh() {
    let t = test!(open_mesh);
    let a = t.given("a = np.arange(10).reshape(2, 5)");
    t.check("np.ix_([0, 1], [2, 4])", np::ix_(([0, 1], [2, 4])));
    t.check(
        "a[np.ix_([0, 1], [2, 4])]",
        a.get(np::ix_(([0, 1], [2, 4])).unwrap()),
    );
    t.check(
        "np.ix_([True, True], [2, 4], [1])",
        np::ix_(([true, true], [2, 4], [1])),
    );
    t.check(
        "np.ix_([False, False, True], [2, 4])",
        np::ix_(([false, false, true], [2, 4])),
    );
    t.check("np.ix_([1.5, 2])", np::ix_([[1.5, 2.0]]));
    t.check("np.ix_()", np::ix_(Vec::<Array>::new()));
    t.fails("np.ix_([[1, 2]])", np::ix_([[[1, 2]]]));
    t.fails("np.ix_(3)", np::ix_([3]));
    t.check(
        "np.ix_([], [1])",
        np::ix_((np::zeros(0, np::int64).unwrap(), [1])),
    );
}

#[test]
fn diagonals() {
    let t = test!(diagonals);
    let filled = |shape: &[usize], dtype: &str, val: np::Array, wrap: bool| {
        let mut a = np::zeros(shape, dtype)?;
        np::fill_diagonal(&mut a, val, wrap)?;
        Ok::<_, np::Error>(a)
    };
    t.given(
        "z = [f := lambda shape, dtype, val, wrap=False: \
         (a := np.zeros(shape, dtype), np.fill_diagonal(a, val, wrap))[0], 0][1]",
    );
    t.check(
        "f((3, 3), 'i4', 5)",
        filled(&[3, 3], "i4", np::array(5), false),
    );
    t.check(
        "f((3, 5), 'f8', 5)",
        filled(&[3, 5], "f8", np::array(5), false),
    );
    t.check(
        "f((5, 3), 'f8', 5)",
        filled(&[5, 3], "f8", np::array(5), false),
    );
    t.check(
        "f((8, 3), 'f8', 5, True)",
        filled(&[8, 3], "f8", np::array(5), true),
    );
    t.check(
        "f((3, 8), 'f8', 5, True)",
        filled(&[3, 8], "f8", np::array(5), true),
    );
    t.check(
        "f((5, 5), 'i8', [1, 2])",
        filled(&[5, 5], "i8", np::array([1, 2]), false),
    );
    t.check(
        "f((3, 3), 'i8', [[1, 2], [3, 4]])",
        filled(&[3, 3], "i8", np::array([[1, 2], [3, 4]]), false),
    );
    t.check(
        "f((3, 3, 3), 'i8', 4)",
        filled(&[3, 3, 3], "i8", np::array(4), false),
    );
    t.check(
        "f((2, 2, 2, 2), 'i8', 4)",
        filled(&[2, 2, 2, 2], "i8", np::array(4), false),
    );
    t.check(
        "f((0, 3), 'i8', 4)",
        filled(&[0, 3], "i8", np::array(4), false),
    );
    t.check(
        "f((3, 3), 'i8', [])",
        filled(&[3, 3], "i8", np::array([0.0; 0]), false),
    );
    t.check(
        "f((2, 2), 'U2', 'abc')",
        filled(&[2, 2], "U2", np::array("abc"), false),
    );
    t.check(
        "f((2, 2), 'i8', 1.9)",
        filled(&[2, 2], "i8", np::array(1.9), false),
    );
    t.fails("f((3,), 'i8', 4)", filled(&[3], "i8", np::array(4), false));
    t.fails(
        "f((3, 3, 2), 'i8', 4)",
        filled(&[3, 3, 2], "i8", np::array(4), false),
    );
    // The strides of a part, and a view that shares its memory with the values.
    let mut a = t.given("a = np.arange(16).reshape(4, 4)");
    let values = a.clone();
    np::fill_diagonal(
        &mut a.slice_mut((1..3, 1..3)).unwrap(),
        values.get((0, ..)).unwrap(),
        FillDiagonal::new(),
    )
    .unwrap();
    t.check(
        "[a[0, :].copy(), np.fill_diagonal(a[1:3, 1:3], a[0, :].copy()), a][2]",
        &a,
    );
    np::fill_diagonal(&mut a.transpose_mut(()).unwrap(), [100, 200, 300, 400], ()).unwrap();
    t.check("[np.fill_diagonal(a.T, [100, 200, 300, 400]), a][1]", &a);

    t.check("np.diag_indices(4)", np::diag_indices(4, ()));
    t.check("np.diag_indices(2, 3)", np::diag_indices(2, 3));
    t.check("np.diag_indices(2, 0)", np::diag_indices(2, 0));
    let cube = np::zeros((3, 3, 3), ()).unwrap();
    t.check(
        "np.diag_indices_from(np.zeros((3, 3, 3)))",
        np::diag_indices_from(&cube),
    );
    t.fails(
        "np.diag_indices_from(np.array([1, 2]))",
        np::diag_indices_from([1, 2]),
    );
    t.fails(
        "np.diag_indices_from(np.array([[1, 2]]))",
        np::diag_indices_from([[1, 2]]),
    );
    let _: Arrays = np::diag_indices(4, ()).unwrap();
}
