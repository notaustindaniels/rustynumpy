//! Helpers for functions that take axes.

use np::lib::array_utils::{
    NormalizeAxis, byte_bounds, normalize_axis_index, normalize_axis_tuple,
};
use rustynumpy as np;

#[test]
fn axes() {
    let t = test!(axes);
    t.check(
        "np.lib.array_utils.normalize_axis_index(-1, 3)",
        normalize_axis_index(-1, 3, ()),
    );
    t.check(
        "np.lib.array_utils.normalize_axis_index(1, 3, 'name')",
        normalize_axis_index(1, 3, "name"),
    );
    t.fails(
        "np.lib.array_utils.normalize_axis_index(3, 3)",
        normalize_axis_index(3, 3, ()),
    );
    t.fails(
        "np.lib.array_utils.normalize_axis_index(-4, 3, 'name')",
        normalize_axis_index(-4, 3, "name"),
    );
    t.check(
        "np.lib.array_utils.normalize_axis_tuple(-1, 3)",
        normalize_axis_tuple(-1, 3, ()),
    );
    t.check(
        "np.lib.array_utils.normalize_axis_tuple((2, -3), 3)",
        normalize_axis_tuple((2, -3), 3, ()),
    );
    t.check(
        "np.lib.array_utils.normalize_axis_tuple((1, -2), 3, None, True)",
        normalize_axis_tuple((1, -2), 3, NormalizeAxis::new().allow_duplicate(true)),
    );
    t.fails(
        "np.lib.array_utils.normalize_axis_tuple((1, -2), 3)",
        normalize_axis_tuple((1, -2), 3, ()),
    );
    t.fails(
        "np.lib.array_utils.normalize_axis_tuple((1, -2), 3, 'name')",
        normalize_axis_tuple((1, -2), 3, "name"),
    );
    t.fails(
        "np.lib.array_utils.normalize_axis_tuple((1, 5), 3, 'name')",
        normalize_axis_tuple((1, 5), 3, "name"),
    );
}

#[test]
fn bounds() {
    let t = test!(bounds);
    let a = t.given("a = np.arange(12, dtype='i4').reshape(3, 4)");
    // The addresses are other ones: only the distances from the first element can be compared.
    let offsets = |part: &np::ArrayView<'_>| {
        let (low, high) = byte_bounds(part);
        let start = byte_bounds(&a).0;
        (low - start, high - start)
    };
    t.check(
        "[int(x) for x in np.subtract(np.lib.array_utils.byte_bounds(a), a.ctypes.data)]",
        offsets(&a),
    );
    t.check(
        "[int(x) for x in np.subtract(np.lib.array_utils.byte_bounds(a[1:, ::-2]), a.ctypes.data)]",
        offsets(&a.get(np::s![1:, ::-2]).unwrap()),
    );
    t.check(
        "[int(x) for x in np.subtract(np.lib.array_utils.byte_bounds(a.T[1:3]), a.ctypes.data)]",
        offsets(&a.t().get(1..3).unwrap()),
    );
}
