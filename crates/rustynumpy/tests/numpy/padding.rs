//! Adding elements around an array.

use np::{Array, ArrayView, Pad, ReflectType};
use rustynumpy as np;
use std::collections::{BTreeMap, HashMap};

/// All modes with some widths, as in the Python code of the tests.
fn all_modes(array: &ArrayView<'_>) -> Vec<np::Result<Array>> {
    let modes = [
        "constant",
        "edge",
        "linear_ramp",
        "maximum",
        "mean",
        "median",
        "minimum",
        "reflect",
        "symmetric",
        "wrap",
    ];
    let widths = [(1, 1), (2, 0), (0, 3), (7, 9)];
    let pad = |mode| widths.map(|width| np::pad(array, width, mode));
    modes.into_iter().flat_map(pad).collect()
}

#[test]
fn widths() {
    let t = test!(widths);
    let a = t.given("a = np.arange(1, 7).reshape(2, 3)");
    t.check("np.pad(a, 2)", np::pad(&a, 2, ()));
    t.check("np.pad(a, [2])", np::pad(&a, [2], ()));
    t.check("np.pad(a, (1, 2))", np::pad(&a, (1, 2), ()));
    t.check("np.pad(a, ((1, 2),))", np::pad(&a, ((1, 2),), ()));
    t.check(
        "np.pad(a, ((1, 2), (3, 0)))",
        np::pad(&a, ((1, 2), (3, 0)), ()),
    );
    t.check(
        "np.pad(a, [(1, 2), (3, 0)], 'edge')",
        np::pad(&a, [(1, 2), (3, 0)], "edge"),
    );
    t.check("np.pad(a, [[1], [2]])", np::pad(&a, [[1], [2]], ()));
    t.check(
        "np.pad(a, np.array([[0, 1], [1, 0]]))",
        np::pad(&a, np::array([[0, 1], [1, 0]]), ()),
    );
    t.check(
        "np.pad(a, [(2, 1), (0, 1)])",
        np::pad(&a, vec![(2usize, 1), (0, 1)], ()),
    );
    t.check(
        "np.pad(a, {1: (1, 2)})",
        np::pad(&a, HashMap::from([(1, (1, 2))]), ()),
    );
    t.check(
        "np.pad(a, {-1: 2, 0: 1})",
        np::pad(&a, &BTreeMap::from([(-1, 2), (0, 1)]), ()),
    );
    t.check("np.pad(5, 3)", np::pad(5, 3, ()));
    t.check("np.pad(a, 0, 'wrap')", np::pad(&a, 0, "wrap"));
    t.fails("np.pad(a, -1)", np::pad(&a, -1, ()));
    t.fails("np.pad(a, (1, -1))", np::pad(&a, (1, -1), ()));
    t.fails(
        "np.pad(a, ((1, 1), (1, -1)))",
        np::pad(&a, ((1, 1), (1, -1)), ()),
    );
    t.fails("np.pad(a, 1.5)", np::pad(&a, 1.5, ()));
    t.fails(
        "np.pad(a, ((1, 2), (3, 4), (5, 6)))",
        np::pad(&a, ((1, 2), (3, 4), (5, 6)), ()),
    );
    t.fails("np.pad(a, (1, 2, 3))", np::pad(&a, (1, 2, 3), ()));
    t.fails(
        "np.pad(a, np.array([], int))",
        np::pad(&a, Vec::<i64>::new(), ()),
    );
}

#[test]
fn modes() {
    let t = test!(modes);
    let whole = t.given("whole = rng.integers(-50, 50, size=(3, 4))");
    t.check(
        "[np.pad(whole, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&whole),
    );
    let floats = t.given("floats = rng.normal(size=(2, 3, 2)).astype('f4')");
    t.check(
        "[np.pad(floats, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&floats),
    );
    let bytes = t.given("bytes = rng.integers(0, 256, size=5, dtype='u1')");
    t.check(
        "[np.pad(bytes, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&bytes),
    );
    let complex = t.given("complex = rng.normal(size=4) + 1j");
    t.check(
        "[np.pad(complex, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&complex),
    );
    let single = t.given("single = np.array([[3], [4]])");
    t.check(
        "[np.pad(single, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&single),
    );
    let missing = t.given("missing = np.array([1.0, np.nan, 3.0])");
    t.check(
        "[np.pad(missing, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&missing),
    );
    let masks = t.given("masks = np.array([True, False, True])");
    t.check(
        "[np.pad(masks, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&masks),
    );
    let scalar = t.given("scalar = np.array(2.5)");
    t.check(
        "[np.pad(scalar, w, m) for m in 'constant edge linear_ramp maximum mean median minimum reflect symmetric wrap'.split() for w in ((1, 1), (2, 0), (0, 3), (7, 9))]",
        all_modes(&scalar),
    );
    let transposed = whole.t().copy().unwrap();
    for (padded, expected) in all_modes(&transposed.t())
        .into_iter()
        .zip(all_modes(&whole))
    {
        let padded = padded.unwrap();
        assert!(padded.is_f_contiguous());
        assert_eq!(padded, expected.unwrap());
    }
    t.check(
        "np.pad(['ab', 'c'], 1, 'edge')",
        np::pad(["ab", "c"], 1, "edge"),
    );
    t.check(
        "np.pad(['ab', 'c'], 3, 'reflect')",
        np::pad(["ab", "c"], 3, "reflect"),
    );
    t.check(
        "np.pad(np.array(['2020-01-01', '2020-01-05'], 'M8[D]'), 3, 'wrap')",
        np::pad(
            np::array(["2020-01-01", "2020-01-05"])
                .astype("M8[D]")
                .unwrap(),
            3,
            "wrap",
        ),
    );
    assert_eq!(np::pad([1, 2], 1, "empty").unwrap(), [0, 1, 2, 0]);
    t.fails("np.pad([1], 1, 'round')", np::pad([1], 1, "round"));
}

#[test]
fn options() {
    let t = test!(options);
    let a = t.given("a = rng.integers(-50, 50, size=(3, 4))");
    let small = t.given("small = np.array([1, 2, 3], 'u1')");
    let half = t.given("half = np.array([[1.5, 2.5], [7.0, 9.0]], 'f4')");
    t.check(
        "np.pad(a, 1, constant_values=9)",
        np::pad(&a, 1, Pad::constant(9)),
    );
    t.check(
        "np.pad(a, 1, constant_values=(8, 9.7))",
        np::pad(&a, 1, Pad::constant((8, 9.7))),
    );
    t.check(
        "np.pad(a, 1, constant_values=((1, 2), (3, 4)))",
        np::pad(&a, 1, Pad::constant(((1, 2), (3, 4)))),
    );
    t.check(
        "np.pad(a, 1, constant_values=[[1], [2]])",
        np::pad(&a, 1, Pad::constant([[1], [2]])),
    );
    t.check(
        "np.pad(small, 1, constant_values=300)",
        np::pad(&small, 1, Pad::constant(300)),
    );
    t.fails(
        "np.pad(small, 1, constant_values=(((300, 1),),))",
        np::pad(&small, 1, Pad::constant((((300, 1),),))),
    );
    t.fails(
        "np.pad(a, 1, constant_values=((300, 1), (2, 3), (4, 5)))",
        np::pad(&a, 1, Pad::constant(((300, 1), (2, 3), (4, 5)))),
    );
    t.check(
        "np.pad(['ab', 'c'], 1, constant_values='x')",
        np::pad(["ab", "c"], 1, Pad::constant("x")),
    );
    t.check(
        "np.pad([True], 1, constant_values=True)",
        np::pad([true], 1, Pad::constant(true)),
    );
    t.check(
        "np.pad(a, 3, 'linear_ramp', end_values=5)",
        np::pad(&a, 3, Pad::linear_ramp(5)),
    );
    t.check(
        "np.pad(half, ((2, 3), (4, 1)), 'linear_ramp', end_values=((-4, 5.5), (1, 2)))",
        np::pad(
            &half,
            ((2, 3), (4, 1)),
            Pad::linear_ramp(((-4.0, 5.5), (1.0, 2.0))),
        ),
    );
    t.check(
        "np.pad(half, 7, 'linear_ramp', end_values=(0.1, 0.7))",
        np::pad(&half, 7, Pad::linear_ramp((0.1, 0.7))),
    );
    let statistic = |mode, length| Pad::new().mode(mode).stat_length(length);
    t.check(
        "[[np.pad(a, (2, 1), m, stat_length=n) for n in (1, 2, 3, 99)] for m in ('maximum', 'mean', 'median', 'minimum')]",
        ["maximum", "mean", "median", "minimum"]
            .map(|mode| [1, 2, 3, 99].map(|length| np::pad(&a, (2, 1), statistic(mode, length)))),
    );
    t.check(
        "np.pad(a, 2, 'mean', stat_length=((1, 2), (3, 4)))",
        np::pad(&a, 2, Pad::new().mode("mean").stat_length(((1, 2), (3, 4)))),
    );
    t.fails(
        "np.pad(a, 2, 'maximum', stat_length=0)",
        np::pad(&a, 2, statistic("maximum", 0)),
    );
    t.check(
        "np.pad(half, 2, 'median', stat_length=0)",
        np::pad(&half, 2, statistic("median", 0)),
    );
    t.check(
        "np.pad(half, 2, 'mean', stat_length=0)",
        np::pad(&half, 2, statistic("mean", 0)),
    );
    t.fails(
        "np.pad(a, 2, 'mean', stat_length=-1)",
        np::pad(&a, 2, statistic("mean", -1)),
    );
    let odd = |mode| Pad::new().mode(mode).reflect_type(ReflectType::Odd);
    t.check(
        "[[np.pad(a, w, m, reflect_type='odd') for w in ((1, 1), (2, 0), (0, 3), (7, 9))] for m in ('reflect', 'symmetric')]",
        ["reflect", "symmetric"]
            .map(|mode| [(1, 1), (2, 0), (0, 3), (7, 9)].map(|width| np::pad(&a, width, odd(mode)))),
    );
    t.check(
        "np.pad(small, 4, 'symmetric', reflect_type='odd')",
        np::pad(&small, 4, odd("symmetric")),
    );
    t.fails(
        "np.pad(a, 1, 'edge', stat_length=1)",
        np::pad(&a, 1, statistic("edge", 1)),
    );
    t.fails(
        "np.pad(a, 1, 'mean', constant_values=1)",
        np::pad(&a, 1, Pad::constant(1).mode("mean")),
    );
}

#[test]
fn empty_arrays() {
    let t = test!(empty_arrays);
    let a = t.given("a = np.zeros((0, 2))");
    t.check(
        "np.pad(a, 1, constant_values=3)",
        np::pad(&a, 1, Pad::constant(3)),
    );
    t.check(
        "np.pad(a, ((0, 0), (1, 1)), 'edge')",
        np::pad(&a, ((0, 0), (1, 1)), "edge"),
    );
    t.fails("np.pad(a, 1, 'edge')", np::pad(&a, 1, "edge"));
    t.fails(
        "np.pad(a, ((1, 0), (0, 0)), 'mean')",
        np::pad(&a, ((1, 0), (0, 0)), "mean"),
    );
}

#[test]
fn functions() {
    let t = test!(functions);
    let a = t.given("a = np.arange(1, 7).reshape(2, 3)");
    t.check(
        "np.pad(a, ((1, 2), (0, 1)), lambda v, w, axis, options: v.__setitem__(slice(None), v[::-1] + axis + w[1]))",
        np::pad_with(&a, ((1, 2), (0, 1)), |mut vector, (_, after), axis| {
            let new = np::flip(&vector, ())? + axis + after;
            vector.assign(new)
        }),
    );
    let mut calls = Vec::new();
    np::pad_with(&a, 1, |vector, widths, axis| {
        calls.push((vector.size(), widths, axis));
        Ok(())
    })
    .unwrap();
    assert_eq!(calls.len(), 5 + 4);
    assert_eq!((calls[0], calls[8]), ((4, (1, 1), 0), (5, (1, 1), 1)));
}
