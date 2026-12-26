"""Functions of numpy.ma.extras: scenarios written by hand, those of numpy/ma/tests/test_extras.py
and test_subclassing.py among them."""

import warnings

import golden
import numpy as np
from ma_arrays import AB, AB_MASK, ARRAYS, GRID, INTS, INTS_MASK, X
from ma_extras import AXES, GRID as SLICE, LANES
from ma_scenario import DATA, MASKED, NOMASK, L, R, S, T, run

warnings.simplefilter("ignore")
TOPICS = {}
TOPIC = None


def topic(name):
    global TOPIC
    TOPIC = name


def dtype_kinds(v):
    if isinstance(v, dict):
        return set().union(*map(dtype_kinds, v.values()))
    if isinstance(v, (tuple, list)):
        return set().union(*map(dtype_kinds, v))
    if isinstance(v, np.dtype):
        return set().union(*(dtype_kinds(v[n]) for n in v.names)) if v.names else {v.base.kind}
    if isinstance(v, (np.ndarray, np.generic)):
        return dtype_kinds(v.dtype)
    if isinstance(v, int) and not -(2**63) <= v < 2**64:
        return {"O"}
    return set()


def scenario(*steps):
    """Objects and times are in files of their own, as they need other parts of the library."""
    kinds = dtype_kinds([(s[3], s[4]) for s in steps])
    name = TOPIC
    if "O" in kinds:
        name = "ma_extras_objects"
    elif kinds & {"M", "m"}:
        name = "ma_extras_times"
    elif kinds & {"S", "U", "T"}:
        name = "ma_extras_text"
    if name not in TOPICS:
        TOPICS[name] = golden.Golden("ma", name, duplicates="skip")
    TOPICS[name].case("scenario", run, *steps)


def new(data, to="x", **kwargs):
    return S("new", data, to=to, on=None, **kwargs)


def E(name, *args, to=None, **kwargs):
    return S("e." + name, *args, on=None, to=to, **kwargs)


def m(*values):
    """A mask."""
    return np.array(values, bool)


x = new(GRID, **X)
y = new(INTS, to="y", mask=INTS_MASK, fill_value=-1)
CUBE = np.arange(24.0).reshape(2, 3, 4)
cube = new(CUBE, to="c", mask=np.arange(24).reshape(2, 3, 4) % 5 == 0)
records = new(AB, to="r", mask=AB_MASK)
MORE = [
    (np.array(["b", "a", "c"]), dict(mask=m(0, 1, 0))),
    (AB, dict(mask=AB_MASK)),
    (AB, {}),
    (AB[:2].reshape(2, 1), dict(mask=AB_MASK[:2].reshape(2, 1))),
    (np.array(["2000-01-01", "NaT", "2001-01-01"], "M8[D]"), dict(mask=m(0, 0, 1))),
    (np.array([1, 5, 1, 0], "m8[s]"), dict(mask=m(0, 1, 0, 0))),
    (np.array([1, "a", None, 2.5], object), dict(mask=m(0, 1, 0, 0))),
    (np.array([1, 5, 3, 0], object), dict(mask=m(0, 1, 0, 0))),
    (np.array([[3, 1], [2, 0]], ">i2"), dict(mask=m([0, 1], [0, 0]))),
    (CUBE, dict(mask=CUBE % 5 == 0)),
]
ALL = ARRAYS + MORE
LISTS = [L(3, MASKED, 1), L(L(1.5, 2), L(MASKED, 4)), 5, 2.5, MASKED, [1, 2, 3], [[1, 2], [3, 4]], True]
PLAIN = [GRID, INTS, np.float32(2.5), np.array(3)]

topic("ma_extras")

# --- one array ------------------------------------------------------------------

ONE = "atleast_1d atleast_2d atleast_3d diagflat masked_all_like count_masked unique ediff1d ndenumerate vander".split()
ONE += "compress_nd compress_rowcols compress_rows compress_cols mask_rowcols mask_rows mask_cols average median cov corrcoef".split()
ONE += "flatnotmasked_edges notmasked_edges flatnotmasked_contiguous notmasked_contiguous clump_masked clump_unmasked".split()
WITH_AXIS = "count_masked compress_nd compress_rowcols mask_rowcols average median notmasked_edges notmasked_contiguous".split()
for name in ONE:
    for data, kwargs in ALL:
        scenario(new(data, **kwargs), E(name, R("x"), to="z"))
    for v in LISTS + PLAIN:
        scenario(E(name, v, to="z"))
for name in WITH_AXIS:
    for data, kwargs in ALL:
        n = np.ndim(data)
        axes = [0, 1, -1, 2, (), (0, 1), (1, 0), (0, 0), (0, 5), (-1,), None]
        if name in ("notmasked_edges", "notmasked_contiguous"):
            axes = [0, 1, -1, 2, -2, -3, None]
        if n == 3:
            axes += [(0, 2), (2, 0, 1), -3]
        for axis in axes:
            scenario(new(data, **kwargs), E(name, R("x"), axis, to="z"))

for data, kwargs in ALL:
    base = new(data, **kwargs)
    scenario(base, E("ndenumerate", R("x"), compressed=False))
    scenario(base, E("diagflat", R("x"), 1), E("diagflat", R("x"), k=-2))
    for n in (0, 2, 5, -1):
        scenario(base, E("vander", R("x"), n))
    for index in (False, True):
        for inverse in (False, True):
            scenario(base, E("unique", R("x"), return_index=index, return_inverse=inverse))
    for sections in (1, 2, 3, 0, [1], [1, 2], [0, 2], [-1], []):
        scenario(base, E("hsplit", R("x"), sections, to="z"))
    for begin, end in ((None, 0), (MASKED, None), (L(1, 2), MASKED), (R("x"), 2.5), (np.array([7, 8]), np.array([[1], [2]]))):
        scenario(base, E("ediff1d", R("x"), to_begin=begin, to_end=end, to="z"))
        scenario(base, E("ediff1d", R("x"), end, begin, to="z"))
for v in LISTS + PLAIN:
    scenario(E("ndenumerate", v, compressed=False))
    scenario(E("hsplit", v, 1))
    for index in (False, True):
        scenario(E("unique", v, return_index=index, return_inverse=True))

# NaN, infinity and signs of zero among masked elements.
NANS = np.array([np.nan, 1, np.nan, -0.0, np.inf, 0.0, 1, np.nan, -np.inf])
for dtype in ("f8", "f4", "f2", "c16", "c8", ">f8"):
    data = NANS.astype(dtype)
    for mask in (0, 1, 2, 4, 8, 16, 128, 5, 133, 511, 256 + 64, 47, 463):
        mask = m(*(mask >> i & 1 for i in range(9)))
        base = new(data, mask=mask)
        scenario(base, E("unique", R("x")), E("unique", R("x"), return_index=True), E("unique", R("x"), return_inverse=True))
        scenario(base, E("median", R("x")), E("median", R("x"), keepdims=True))
        scenario(base, E("ediff1d", R("x"), to="z"), E("average", R("x"), returned=True))
        for op in ("intersect1d", "setxor1d", "union1d", "setdiff1d", "in1d"):
            scenario(base, E(op, R("x"), data[:4]), E(op, data[:4], R("x")))
z = np.array([[np.nan, 1 + 2j, complex(1, np.nan)], [1 + 2j, complex(np.nan, 3), 1 - 2j]])
for mask in (NOMASK, m([0, 1, 0], [0, 0, 0]), m([1, 0, 0], [0, 1, 1])):
    base = new(z, mask=mask)
    scenario(base, E("unique", R("x"), return_index=True, return_inverse=True), E("unique", R("x")))
    scenario(base, E("median", R("x"), 0), E("average", R("x"), 1))

# --- masked_all -----------------------------------------------------------------

for dtype in (None, "f4", "i8", "?", "S3", "U2", "O", "M8[s]", "i4,f8", "f8,(2,)i4", [("a", "i2"), ("b", [("c", "f8"), ("d", "S2")])], ">i4"):
    for shape in ((), 3, (2, 2), (0, 3), (1, 0)):
        args = (shape,) if dtype is None else (shape, np.dtype(dtype))
        scenario(E("masked_all", *args, to="z"), S("set", ..., MASKED, on="z"))
        if dtype is not None:
            data = np.zeros(shape, dtype)
            scenario(E("masked_all_like", data, to="z"))
            scenario(new(data, hard_mask=True), E("masked_all_like", R("x"), to="z"))
scenario(E("masked_all", (2, 2), to="z"), S("set", (0, 0), 1.0, on="z"), S("count", on="z"))
scenario(E("masked_all_like", np.asfortranarray(GRID), to="z"), S("ravel", "K", on="z"))


# --- joining --------------------------------------------------------------------

JOINS = "vstack row_stack hstack column_stack dstack stack".split()
OTHER = np.array([[1, 2, 3]])
LISTS_OF_ARRAYS = [
    (x, L(R("x"), R("x"))),
    (x, T(R("x"), GRID.astype("i4"))),
    (x, L(OTHER, R("x"))),
    (x, L(R("x"))),
    (x, L(R("x"), L(1, 2))),
    (y, L(R("y"), R("y"))),
    (y, L(R("y"), L(1, 2, MASKED, 4, 5))),
    (y, L(R("y"), np.arange(3))),
    (y, L(R("y"), INTS.astype("f4"))),
    (y, L(MASKED, 1, 2.5)),
    (y, L(R("y"), MASKED)),
    (y, L()),
    (y, [INTS, INTS]),
    (y, [1, 2]),
    (y, R("y")),
    (cube, L(R("c"), CUBE)),
    (cube, L(R("c"), R("c"), R("c"))),
    (records, L(R("r"), R("r"))),
    (records, L(R("r"), AB)),
    (records, L(R("r"), R("r"), INTS[:3])),
    (new(np.array(["ab", "c"]), mask=m(0, 1)), L(R("x"), np.array(["def", "g"]))),
    (new(np.array([1, 2], "M8[s]"), mask=m(0, 1)), L(R("x"), np.array([3, 4], "M8[D]"))),
    (new(np.array([1, None], object), mask=m(0, 1)), L(R("x"), np.array([3, 4]))),
]
for name in JOINS:
    for base, arrays in LISTS_OF_ARRAYS:
        if arrays == R("y"):
            continue
        scenario(base, E(name, arrays, to="z"))
        if name in ("vstack", "row_stack", "hstack", "stack"):
            for kwargs in (dict(dtype=np.dtype("f4")), dict(dtype=np.dtype("f4"), casting="unsafe"), dict(dtype=np.dtype("i8"), casting="safe"), dict(casting="no"), dict(dtype=np.dtype("S3"), casting="unsafe"), dict(dtype=np.dtype("?"), casting="unsafe")):
                scenario(base, E(name, arrays, to="z", **kwargs))
for base, arrays in LISTS_OF_ARRAYS:
    if arrays != R("y"):
        for axis in (0, 1, -1, 2, 5, None):
            scenario(base, E("stack", arrays, axis, to="z"))
two = L(R("x"), GRID)
for shape, axis in (((2, 2, 3), 0), ((2, 3, 2), 2), ((2, 3), 0)):
    for dtype in ("f8", "i4", "?", "f4"):
        scenario(x, E("stack", two, axis, out=np.zeros(shape, dtype), to="z"))
        for casting in ("unsafe", "safe", "no"):
            scenario(x, E("stack", two, axis, out=np.zeros(shape, dtype), casting=casting, to="z"))
        for mask in (NOMASK, False, True):
            out = new(np.zeros(shape, dtype), to="o", mask=mask, fill_value=7)
            scenario(x, out, E("stack", two, axis, out=R("o"), to="z"))
scenario(x, E("stack", two, 0, out=np.zeros((2, 2, 3)), dtype=np.dtype("f8")))
scenario(x, E("vstack", two, to="z"), S("set", (0, 0), 99.0, on="z"), S("harden", on="z"))
scenario(x, E("atleast_3d", R("x"), to="z"), S("set", (0, 0, 0), MASKED, on="z"), S("set", (1, 1, 0), 99.0, on="z"))

# --- averages -------------------------------------------------------------------

for data, kwargs in ALL:
    base = new(data, **kwargs)
    n = np.ndim(data)
    for axis in (None, 0, 1, (0, 1), (1, 0)):
        for keepdims in (False, True):
            scenario(base, E("average", R("x"), axis, returned=True, keepdims=keepdims))
        weights = np.ones(np.shape(data)) * 2
        scenario(base, E("average", R("x"), axis, weights, returned=True))
        scenario(base, E("average", R("x"), axis, weights=weights.astype("f4"), returned=True, keepdims=True))
        scenario(base, E("average", R("x"), axis, weights=R("x"), returned=True))
        for weights in ([1, 2], [3, 0, 1], L(1, MASKED), L(1, 0, MASKED), 2, np.zeros(3), np.arange(6).reshape(3, 2), np.arange(6).reshape(2, 3), [1j, 2, 3], []):
            scenario(base, E("average", R("x"), axis, weights, returned=True))
ott = new(np.array([0.0, 1, 2, 3]), to="o", mask=m(1, 0, 0, 0))
scenario(ott, E("average", R("o"), axis=0), E("average", R("o"), weights=[1.0, 1, 2, 1]))
scenario(ott, E("average", R("o"), weights=[1.0, 1, 2, 1], returned=True))
grid = new(np.arange(6.0).reshape(3, 2), mask=m([0, 0], [0, 0], [1, 0]))
for w in ([[1, 2], [3, 4], [5, 6]], [1.0, 2, 3], [0.25, 0.75], np.arange(6)):
    for axis in (None, 0, 1, (0, 1), (1,), 2):
        for keepdims in (False, True):
            scenario(grid, E("average", R("x"), axis, w, returned=True, keepdims=keepdims))
c2 = np.arange(24.0).reshape(2, 3, 4)
for axis, shape in ((2, (4,)), ((0, 1), (2, 3)), ((1, 0), (3, 2)), ((2, 0), (4, 2)), ((-1, 1), (4, 3)), (None, (2, 3, 4)), ((0, 0), (2, 2)), ((0, 3), (2, 2))):
    w = np.arange(np.prod(shape)).reshape(shape) % 5
    for keepdims in (False, True):
        scenario(cube, E("average", R("c"), axis, w, returned=True, keepdims=keepdims))
        scenario(E("average", c2, axis, w, returned=True, keepdims=keepdims))
        scenario(cube, new(w, to="w", mask=w == 2), E("average", R("c"), axis, R("w"), returned=True, keepdims=keepdims))
for dtype in ("?", "i1", "u8", "f2", "f4", "f8", "c8"):
    data = np.array([1, 0, 1, 1], dtype)
    for w in (None, np.array([1, 2, 3, 4], "f2"), np.array([1, 2, 3, 4], "i4"), np.array([0.1, 0.2, 0.3, 0.4], "f4"), np.array([1, 1, 0, 1], "?")):
        scenario(new(data, mask=m(0, 0, 1, 0)), E("average", R("x"), weights=w, returned=True))
        scenario(E("average", data, weights=w, returned=True))
        scenario(new(data.reshape(2, 2), mask=m([0, 0], [1, 1])), E("average", R("x"), 1, weights=None if w is None else w.reshape(2, 2), returned=True))

# --- medians --------------------------------------------------------------------

MEDIANS = [
    ([1.0, np.nan, np.inf, 3], [0, 0, 0, 0]),
    ([np.nan, 1, 2], [0, 1, 1]),
    ([np.nan, 1, 2, 3], [1, 0, 0, 0]),
    ([np.nan, np.nan, 2, 3], [1, 0, 0, 0]),
    ([np.inf, 3, np.inf], [0, 1, 1]),
    ([np.inf, np.inf, 1], [0, 0, 1]),
    ([np.inf, 1], [0, 0]),
    ([-np.inf, np.inf, 1, 1], [0, 0, 1, 1]),
    ([3.0, 3, 4], [1, 1, 1]),
    ([4.0, 3, np.inf, np.inf], [0, 1, 0, 1]),
    ([1e308, 1.5e308], [0, 0]),
    ([1.0], [0]),
    ([1.0], [1]),
    ([5.0, 1, 4, 2, 3], [0, 0, 0, 0, 1]),
]
for data, mask in MEDIANS:
    for dtype in ("f8", "f4", "c16", "i4", "u1"):
        with np.errstate(all="ignore"):
            a = np.array(data).astype(dtype)
        two = np.stack([a, a[::-1]])
        masks = m(mask, mask[::-1])
        for keepdims in (False, True):
            scenario(new(a, mask=m(*mask)), E("median", R("x"), keepdims=keepdims))
            for axis in (0, 1, None, (0, 1)):
                scenario(new(two, mask=masks), E("median", R("x"), axis, keepdims=keepdims))
        scenario(new(a), E("median", R("x")), E("median", R("x"), 0, overwrite_input=True))
        scenario(new(a, mask=m(*mask)), E("median", R("x"), overwrite_input=True), S("copy", on="x"))
        scenario(new(two, mask=masks), E("median", R("x"), 1, overwrite_input=True), S("copy", on="x"))
        for out in (np.zeros(()), np.zeros((), "f4"), np.zeros((), "i4")):
            scenario(new(a, mask=m(*mask)), E("median", R("x"), out=out))
            for omask in (NOMASK, False, True):
                scenario(new(a, mask=m(*mask)), new(out, to="o", mask=omask, fill_value=3), E("median", R("x"), out=R("o")))
                scenario(new(out, to="o", mask=omask, fill_value=3), E("median", a, out=R("o")))
                kept = new(out.reshape(1), to="o", mask=omask, fill_value=3)
                scenario(kept, E("median", a, out=R("o"), keepdims=True))
                rows = new(np.zeros((2, 1), out.dtype), to="o", mask=omask, fill_value=3)
                scenario(rows, E("median", two, 1, out=R("o"), keepdims=True))
for full in ([[3, 3, 255], [3, 3, 255]], [[255, 3, 1], [255, 255, 3]]):
    for mask in (m([1, 1, 0], [1, 1, 0]), m([0, 1, 0], [0, 0, 1]), m([0, 1, 1], [0, 1, 1])):
        for axis in (None, 0, 1, (0, 1)):
            for keepdims in (False, True):
                scenario(new(np.array(full, "u1"), mask=mask), E("median", R("x"), axis, keepdims=keepdims))
for data, kwargs in ALL:
    base = new(data, **kwargs)
    for axis in (None, 0, 1, -1, (0, 1), (-1, 0)):
        scenario(base, E("median", R("x"), axis, keepdims=True))
        scenario(base, E("median", R("x"), axis, overwrite_input=True), S("copy", on="x"))
        try:
            shape = np.zeros(np.shape(data)).sum(axis).shape
        except ValueError:
            continue
        kept = np.zeros(np.shape(data)).sum(axis, keepdims=True).shape
        for keepdims, shape in ((False, shape), (True, kept)):
            for dtype in ("f8", "f4", "i8"):
                scenario(base, E("median", R("x"), axis, out=np.zeros(shape, dtype), keepdims=keepdims))
                for mask in (NOMASK, False, True):
                    scenario(base, new(np.zeros(shape, dtype), to="o", mask=mask, fill_value=3), E("median", R("x"), axis, out=R("o"), keepdims=keepdims))
for v in LISTS + PLAIN:
    for kwargs in (dict(axis=0), dict(keepdims=True), dict(axis=(0, 1)), dict(out=np.zeros(()))):
        scenario(E("median", v, **kwargs))
scenario(new(np.zeros(()), to="o"), E("median", GRID, out=R("o")), E("median", np.array([np.inf, 1.0, np.inf]), out=R("o")))
scenario(new(np.zeros(3), to="o"), E("median", GRID, 0, out=R("o"), to="z"))
for shape in ((0,), (0, 3), (3, 0), (2, 0, 3)):
    for dtype in ("f8", "i4", "f2"):
        for mask in (NOMASK, False):
            for axis in (None, 0, 1, (0, 1)):
                for keepdims in (False, True):
                    scenario(new(np.zeros(shape, dtype), mask=mask), E("median", R("x"), axis, keepdims=keepdims))
rng = np.random.default_rng(1)
for k in range(8):
    data = rng.integers(0, 10, (3, 4, 5)).astype(["f8", "i4"][k % 2])
    base = new(data, mask=rng.random((3, 4, 5)) < 0.1 * k)
    for axis in (None, 0, 1, 2, -1, (0, 1), (0, -1), (2, 0), (0, 1, 2), (1,), (), (3,), (0, 0)):
        scenario(base, E("median", R("x"), axis), E("median", R("x"), axis, keepdims=True))

# --- rows and columns -----------------------------------------------------------

nine = np.arange(9).reshape(3, 3)
for mask in ([1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 0, 1], [0] * 9):
    mask = m(*mask).reshape(3, 3)
    for hard in (False, True):
        base = new(nine, mask=mask, hard_mask=hard, fill_value=5)
        for name in ("mask_rowcols", "compress_rowcols", "compress_nd"):
            for axis in (None, 0, 1, -1):
                scenario(base, E(name, R("x"), axis, to="z"))
        scenario(base, E("mask_rows", R("x"), to="z"), S("set", (0, 1), 77, on="z"), S("write_data", (2, 2), 5, on="z"))
        scenario(base, E("mask_cols", R("x"), to="z"), S("set", (0, 1), MASKED, on="z"))
        for axis in (None, 0, 1):
            scenario(base, E("mask_rows", R("x"), axis=axis), E("mask_cols", R("x"), axis))
for mask in (np.zeros((2, 3, 4), bool), np.arange(24).reshape(2, 3, 4) == 7, np.ones((2, 3, 4), bool), np.isin(np.arange(24), [0, 23]).reshape(2, 3, 4)):
    for axis in (None, 0, 1, 2, -1, (0, 1), (2, 0), (0, 0), 3, ()):
        scenario(new(CUBE, mask=mask), E("compress_nd", R("x"), axis))
scenario(new(np.arange(10), mask=np.arange(10) % 3 == 0), E("compress_nd", R("x")), E("compress_nd", R("x"), 0))
five = np.arange(3 * 4 * 5 * 6 * 2).reshape(3, 4, 5, 6, 2)
scenario(new(five.astype("i2"), mask=np.isin(five, [0, 5, 700])), E("compress_nd", R("x")), E("compress_nd", R("x"), (0, 3)))

# --- sets -----------------------------------------------------------------------

SETS = [
    (new([1, 2, 5, 7, -1], mask=m(0, 0, 0, 0, 1)), new([1, 2, 3, 4, 5, -1], to="y", mask=m(0, 0, 0, 0, 0, 1))),
    (new([1, 2, 5, 7, -1], mask=m(0, 0, 0, 0, 1)), new([1, 2, 3, 4, 5, -1], to="y", mask=m(0, 0, 0, 0, 0, 0))),
    (new([1, 3, 3, 3], mask=m(0, 0, 0, 1)), new([3, 1, 1, 1], to="y", mask=m(0, 0, 0, 1))),
    (new([1, 3, 2, 1, 3], mask=m(0, 1, 0, 1, 1), fill_value=7), new([2.5, 1, 3], to="y", hard_mask=True)),
    (new(np.array([0, 3, 7, 1, 2, 4]).reshape(2, 3), mask=m([0, 0, 1], [0, 0, 0])), new([[1, 7], [9, 0]], to="y", mask=m([0, 1], [0, 0]))),
    (new([]), new([], to="y")),
    (new([]), new([1, 2], to="y", mask=m(0, 1))),
    (new(np.zeros(0, "i4"), mask=np.zeros(0, bool)), new(np.zeros(0, "i8"), to="y")),
    (new([5, 5], mask=True), new([4], to="y", mask=True)),
    (new([5, 5], mask=True), new([4], to="y")),
    (new([999999, 1], mask=m(1, 0)), new([999999, 2], to="y")),
    (new(3), new([1, 3], to="y")),
    (new(3, mask=True), new(3, to="y")),
    (new(np.array([True, False, True]), mask=m(0, 1, 0)), new(np.array([False]), to="y")),
    (new([1 + 2j, 1, 2], mask=m(0, 0, 1)), new([1, 1 + 2j], to="y", mask=m(1, 0))),
    (new(np.array(["a", "b", "a"]), mask=m(0, 1, 0)), new(np.array(["b", "ccc", "a"]), to="y")),
    (new(AB, mask=AB_MASK), new(AB[:2], to="y")),
    (new(np.array([3, 1, 2], "M8[D]"), mask=m(0, 1, 0)), new(np.array([1, 2], "M8[D]"), to="y")),
    (new(np.array([3, 1, 2], object), mask=m(0, 1, 0)), new(np.array([1, 2], object), to="y")),
]
for a, b in SETS:
    for op in ("intersect1d", "setxor1d", "setdiff1d", "in1d", "isin", "union1d"):
        for one, two in ((R("x"), R("y")), (R("y"), R("x")), (R("x"), DATA("y")), (DATA("x"), DATA("y")), (R("x"), R("x"))):
            scenario(a, b, E(op, one, two, to="z"))
            if op != "union1d":
                scenario(a, b, E(op, one, two, assume_unique=True, to="z"))
            if op in ("in1d", "isin"):
                scenario(a, b, E(op, one, two, invert=True, to="z"))
                scenario(a, b, E(op, one, two, True, True, to="z"))
for op in ("intersect1d", "setxor1d", "setdiff1d", "in1d", "isin", "union1d"):
    for one, two in (([1, 2, 1], 2), (3, [3, 4]), (L(1, MASKED), L(MASKED, 2.5)), (MASKED, MASKED), (MASKED, [1.0]), ([[1, 2], [3, 1]], [1, 3]), ([1], ["a"]), ([], [])):
        scenario(E(op, one, two, to="z"))
        if op != "union1d":
            scenario(E(op, one, two, assume_unique=True, to="z"))
scenario(new([[1, 2], [2, 3]], mask=m([0, 1], [0, 0])), E("unique", R("x"), return_inverse=True))
scenario(new([1, 2], mask=m(0, 1), fill_value=9, hard_mask=True), E("unique", R("x"), to="z"), E("unique", DATA("x"), to="w"))
scenario(new([1, 2], fill_value=9, hard_mask=True), E("unique", R("x"), to="z"), S("fill_value", on="z"))
scenario(new([1.0, 2], mask=m(0, 0), fill_value=9, hard_mask=True), E("unique", R("x"), to="z"))

# --- places ---------------------------------------------------------------------

line = np.arange(10)
for mask in (NOMASK, True, False, (line < 3) | (line > 8) | (line == 5), line == 0, line == 9, line % 2 == 0, line % 2 == 1, line < 9):
    scenario(new(line, mask=mask), *(E(f, R("x")) for f in ("flatnotmasked_edges", "notmasked_edges", "flatnotmasked_contiguous", "notmasked_contiguous", "clump_masked", "clump_unmasked")))
grid12 = np.arange(12).reshape(3, 4)
for mask in (NOMASK, True, False, (grid12 > 3) & (grid12 < 8), grid12 == 5, m([1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0])):
    base = new(grid12, mask=mask)
    for axis in (None, 0, 1, -1, -2):
        scenario(base, E("notmasked_edges", R("x"), axis), E("notmasked_contiguous", R("x"), axis))
    for f in ("flatnotmasked_edges", "flatnotmasked_contiguous", "clump_masked", "clump_unmasked", "ndenumerate"):
        scenario(base, E(f, R("x")), S("T", on="x", to="t"), E(f, R("t")))
for axis in ((0, 1), (0, 2), (1,), ()):
    scenario(cube, E("notmasked_edges", R("c"), axis))
    scenario(new(grid12), E("notmasked_contiguous", R("x"), axis))
for shape in ((0,), (0, 2), (2, 0)):
    for mask in (NOMASK, False):
        base = new(np.zeros(shape), mask=mask)
        for f in ("flatnotmasked_edges", "flatnotmasked_contiguous", "clump_masked", "clump_unmasked", "ndenumerate"):
            scenario(base, E(f, R("x")))
        for axis in (None, 0, 1):
            scenario(base, E("notmasked_edges", R("x"), axis))
            scenario(base, E("notmasked_contiguous", R("x"), axis))

# --- covariances ----------------------------------------------------------------

rng = np.random.default_rng(2)
line = rng.random(12)
SAMPLES = [
    new(line),
    new(line, mask=line > 0.7),
    new(line.reshape(3, 4)),
    new(line.reshape(3, 4), mask=line.reshape(3, 4) > 0.8),
    new(line.reshape(3, 4), mask=line.reshape(3, 4) > 0.4),
    new(line.reshape(6, 2), mask=line.reshape(6, 2) > 0.6),
    new(line.astype("f4").reshape(4, 3), mask=line.reshape(4, 3) > 0.8),
    new(np.arange(6).reshape(2, 3) ** 2, mask=m([0, 0, 1], [0, 0, 0])),
    new(line.reshape(3, 4), mask=True),
    new(line.reshape(2, 6), mask=m([1] * 6, [0] * 6)),
    new(np.zeros((0, 3))),
    new(np.zeros((3, 0))),
    new(np.zeros(0)),
    new(CUBE, mask=CUBE % 5 == 0),
    new(np.array([[1 + 2j, 3], [4, 5j]])),
    new(3.0),
    new(np.array([[1.0, np.nan, 2], [np.inf, 1, 0]]), mask=m([0, 0, 1], [0, 0, 0])),
]
for base in SAMPLES:
    for f in ("cov", "corrcoef"):
        for rowvar in (True, False):
            for allow in (True, False):
                kwargs = dict(rowvar=rowvar, allow_masked=allow)
                scenario(base, E(f, R("x"), **kwargs))
                scenario(base, E(f, R("x"), R("x"), **kwargs))
                scenario(base, S("copy", on="x", to="y"), S("set", 0, MASKED, on="y"), E(f, R("x"), R("y"), **kwargs))
    for kwargs in (dict(bias=True), dict(ddof=0), dict(ddof=2), dict(ddof=2.0, bias=True), dict(ddof=np.float64(1)), dict(ddof=5), dict(ddof=0.5), dict(ddof=np.nan), dict(ddof=np.inf), dict(ddof=-1)):
        scenario(base, E("cov", R("x"), **kwargs))
        scenario(base, E("cov", R("x"), rowvar=False, **kwargs))
for v in LISTS + PLAIN:
    for w in (None, 2.0, [1, 5, 3], [1, 2]):
        scenario(E("cov", v, w), E("corrcoef", v, w))
scenario(SAMPLES[3], new([1.0, 2, 3, 4], to="y", mask=m(0, 1, 0, 0)), E("cov", R("x"), R("y")), E("corrcoef", R("x"), R("y")))
scenario(SAMPLES[3], new([1.0, 2, 3], to="y", mask=m(0, 1, 0)), E("cov", R("x"), R("y"), False), E("cov", R("x"), R("y")))
data = [[0.0, 0.1, 0.2, 0.3], [2.7, np.nan, 3.0, -1.0]]
for f in ("cov", "corrcoef"):
    scenario(new(np.array(data), mask=np.isnan(data)), E(f, R("x")), E(f, R("x"), None, False))

# --- mr_ ------------------------------------------------------------------------

ab = new(m(1, 0, 0, 1, 1) * 1.0, to="a", mask=m(1, 0, 0, 0, 1))
MR = [
    (R("a"), 0, 0, R("a")),
    ("1", R("x"), R("x")),
    ("1", R("x"), GRID),
    (R("x"), GRID),
    ("0,2", R("a"), R("a")),
    ("0,2,0", R("a"), R("a")),
    ("1,2,0", R("a"), [1, 2, 3, 4, 5]),
    ("0,3,-2", R("a"), R("a")),
    ("1,3,1", R("a"), R("a")),
    ("-1,2", R("x"), R("x")),
    ("r", R("a"), 1),
    ("c", R("a"), 1),
    ("r", R("x")),
    ("c", R("x")),
    ("r", R("c")),
    ("r", INTS),
    ("c", 1, 2),
    ("x", R("a")),
    ("1,x", R("a")),
    ("1,2,3,4", R("a")),
    ("5", R("a")),
    (R("a"), "r"),
    ("1",),
    (),
    (MASKED,),
    (MASKED, 1),
    (1, 2),
    (1, 2.5, MASKED),
    (L(1, MASKED), 3),
    ([1, 2], [3.5]),
    ([[1, 2]], 3),
    (np.int8(3), 300),
    (np.array([1, 2], "i1"), 3),
    (np.array([1, 2], "i1"), np.int16(3)),
    (np.array([1, 2], "f4"), 3.5, R("a")),
    
    (SLICE(1, 4), R("a")),
    (SLICE(None, 4), SLICE(0, 10, 3)),
    (SLICE(2, 3, 5j), R("a")),
    ("0,2", SLICE(1, 4), SLICE(4, 7)),
    ("1,2,0", SLICE(1, 4), SLICE(4, 7)),
    (R("r"), R("r")),
    ("0,2", R("r"), R("r")),
    ("r", R("r")),
    (np.array(["a", "bc"]), np.array(["def"])),
    (R("a"), np.array([1, 2], "M8[s]")),
    (np.array([1, 2], "M8[D]"), np.array([1, 2], "M8[s]")),
    (R("a"), np.array([1, None], object)),
]
for items in MR:
    scenario(x, ab, cube, records, E("mr_", *items, to="z"))
scenario(new(np.arange(4), mask=False), E("mr_", "r", R("x"), to="z"), E("mr_", R("x"), R("x"), to="w"))

# --- apply ----------------------------------------------------------------------

topic("ma_extras_apply")
for data, kwargs in ALL:
    n = np.ndim(data)
    for axis in range(-1, 3):
        for name in LANES:
            scenario(new(data, **kwargs), E("apply_along_axis", name, axis, R("x"), to="z"))
    for axis in (0, 1, -1, (0, 1), (1, 0), (), (0, -1), None, 3):
        for name in AXES:
            scenario(new(data, **kwargs), E("apply_over_axes", name, R("x"), axis, to="z"))
for v in LISTS + PLAIN:
    for name in ("first", "same", "sum"):
        scenario(E("apply_along_axis", name, 0, v))
    for name in ("sum", "total"):
        scenario(E("apply_over_axes", name, v, 0), E("apply_over_axes", name, v, [0, 1]))
scenario(cube, E("apply_over_axes", "sum", R("c"), [0, 2]), E("apply_over_axes", "cumsum", R("c"), [0, 2]))
two = new(np.array([[0, 1], [1, 2]]))
VALUES = [
    True, 3, -1, 2.5, 1 + 2j, "ab", b"xyz", "a" * 21, MASKED, 2**63, 2**65,
    np.int8(-1), np.uint8(200), np.float32(0.1), np.float16(0.1), np.complex64(1 + 2j), np.float32(np.inf), np.int64(2**53 + 1), np.uint64(2**63),
    np.float64(np.nan), np.array(1.5), np.array(3, "u1"), np.str_("12"), np.bool(True), np.datetime64("2000-01-02"), np.timedelta64(3, "h"),
]  # fmt: skip
ROWS = [
    [1, 2], [1.5, 2], L(1, MASKED), np.array([1, 2], "i1"), np.array([200, 3], "u1"), np.array([0.1, 2], "f4"), np.array([0.1, 2], "f2"),
    np.array([1 + 2j, 3], "c8"), np.array(["1", "22"]), np.array([b"1", b"x"]), np.array([True, False]), np.array([[1, 2]]), np.array([5]), np.array([1, 2, 3]),
    np.array([2**63, 1], "u8"), np.array([np.nan, 1]), np.array([[1], [2]]), np.array([1, 2], ">f8"), np.array(["2000-01-01", "NaT"], "M8[D]"),
    np.array(["2000-01-01", "NaT"], "M8[h]"), np.array(["2000-01-01", "NaT"], "M8[ns]"), np.array([5, 6], "m8[h]"), np.array([5, 6], "m8[ns]"), np.array([5, 6], "m8[M]"), np.array([1, None], object),
]  # fmt: skip
for one in VALUES + ROWS:
    for other in VALUES + ROWS:
        scenario(two, E("apply_along_axis", "table", 1, R("x"), one, other, to="z"))
rows = new(np.array([[1, 2], [3, 4]]), to="v", mask=m([0, 1], [0, 0]))
wide = new(np.zeros((2, 2, 3)), to="w")
scenario(rows, two, E("apply_along_axis", "table", 1, R("x"), R("v"), DATA("v")), E("apply_along_axis", "table", 1, R("x"), DATA("v"), R("v")))
scenario(records, two, E("apply_along_axis", "table", 1, R("x"), R("r"), R("r")), E("apply_along_axis", "table", 1, R("x"), AB[0], AB[1]))
scenario(records, two, E("apply_along_axis", "table", 1, R("x"), MASKED, AB[1]), E("apply_along_axis", "table", 1, R("x"), AB, AB))
for axis in (0, 1, 2):
    values = [R("v"), DATA("v"), 7, MASKED, L(5, 6), 2.5]
    scenario(rows, wide, E("apply_along_axis", "table", axis, R("w"), *values, to="z"))

for t in TOPICS.values():
    t.save()
