"""What `numpy/ma/tests/test_core.py` and `test_regression.py` do with creation, indexing, records,
fill values, views, conversions and the constant `masked`, as scenarios."""

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, T, run

g = golden.Golden("ma", "masked_numpy_tests", duplicates="skip")
objects = golden.Golden("ma", "masked_numpy_tests_objects", duplicates="skip")
times = golden.Golden("ma", "masked_numpy_tests_times", duplicates="skip")


def scenario(*steps, to=g):
    to.case("scenario", run, *steps)


def new(data, *args, to="x", **kwargs):
    return S("new", data, *args, to=to, on=None, **kwargs)


def f(op, *args, to="r", **kwargs):
    return S(op, *args, to=to, on=None, **kwargs)


def get(index, to="y", on="x"):
    return S("get", index, on=on, to=to)


# --- TestMaskedArray -------------------------------------------------------------------------

X = np.array([1.0, 1.0, 1.0, -2.0, np.pi / 2.0, 4.0, 5.0, -10.0, 10.0, 1.0, 2.0, 3.0])
M1 = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
M2 = [0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1]
for mask in (NOMASK, True, False, 1):
    scenario(new(0, mask=mask), S("str"), S("filled"), S("count"), S("T"), S("copy", to="y"))
scenario(new(X, mask=M1), S("set_fill_value", 1e20), S("filled"), f("ma_filled", R("x"), 1e20), f("isMaskedArray", X), f("isMaskedArray", R("x")))
for shape in ((4, 3), (6, 2)):
    scenario(new(X, mask=M2), S("reshape", shape, to="x"), S("count"), S("count", axis=0), S("filled", 1e20), S("str"))
scenario(new([1, 2, 3], mask=[1, 0, 0], ndmin=2), new([1, 2, 3]), S("set", -1, MASKED), new(R("x"), ndmin=2, dtype=np.dtype(float), to="y"))
scenario(new(np.arange(24.0)), S("set", [3, 6, 15], MASKED), new(R("x"), to="y"), new(R("y"), mask=[1, 0, 0, 0] * 6, to="z"))
scenario(new([1, 2, 3], mask=True), new([1, 2, 3], mask=MASK("x"), copy=False, to="y"), S("write_mask", 0, False), new([1, 2, 3], mask=MASK("x"), copy=True, to="z"), S("write_mask", 1, False))
scenario(new([1, 2, 3], mask=None), f("ma_array", 1, mask=[1]), f("ma_array", L(3.0, MASKED)), f("ma_array", L(3, MASKED), dtype=np.dtype(int)))
scenario(new(np.arange(5), mask=[1, 0, 0, 0, 0]), get(slice(None, None, -1)), f("ma_array", T(R("x"), R("y"))), S("set_mask", NOMASK), get(slice(None, None, -1)), f("ma_array", T(R("x"), R("y"))))
scenario(new(["a", "b"], mask=[True, False]), f("asarray", L(R("x"), np.arange(2)), dtype=np.dtype("U21")))
scenario(new(np.array([("A", 0)], {"names": ["f0", "f1"], "formats": ["S4", "i8"], "offsets": [0, 8]})), f("ma_array", R("x")))
scenario(new(X, mask=M1, fill_value=-9999, hard_mask=True), f("asarray", R("x")), f("asanyarray", R("x")))
scenario(f("asarray", np.eye(3).T), f("asarray", np.eye(3).T, order="C"), f("asarray", np.eye(3).T, order="F"), f("asanyarray", np.eye(3).T))
scenario(new([np.nan, 0.0, 1.0], mask=[0, 0, 1]), f("fix_invalid", R("x")))
scenario(new(np.arange(6)), S("set", 1, MASKED), get(1), f("ma_filled", MASKED, 0), f("ma_filled", 1, 0))
scenario(new([1, 2, 4, 3], mask=[1, 0, 0, 0]), *(get(i) for i in (1, 0, 2, slice(2, 5), slice(None), slice(1, None))), S("set", 2, 9), S("set", slice(1, 3), 99),
         S("set", 1, MASKED), S("set", slice(1, 3), MASKED), S("set", slice(None), [1, 2, 4, 3]), S("set", 1, MASKED))  # fmt: skip
for mask in ([0, 1, 0, 1], NOMASK):
    scenario(new([1, 2, 4, 3], mask=mask), new([1, 2, 3, 4], [0, 1, 1, 0], to="v"), S("set", slice(None), R("v")))
scenario(new(np.array([1, "hello", 2, 3], object)), get(1), get(0), to=objects)
scenario(new(np.array([None], object)), S("set", 0, "ab"), get(0), S("str"), to=objects)
scenario(new([10], mask=True), new([20], to="y"), get(np.array([True]), on="y", to="z"), S("set", np.array([True]), R("z")))
COPY = [0, 0, 1, 0, 0]
scenario(new(np.arange(5), mask=np.array(COPY, bool)), f("ma_array", R("x"), to="y"), S("set", 2, 9, on="y"), new(R("x"), copy=True, to="z"), S("set", 2, 8, on="z"), S("set", 1, MASKED, on="z"))
scenario(new(np.arange(4)), S("set", 2, MASKED), S("repeat", (2, 2, 2, 2), 0, to="y"), S("repeat", 2, 0, to="z"), S("copy", to="z"), f("ma_copy", [1, 2, 3]), f("ma_copy", (1, 2, 3)))
scenario(new(43, mask=True), S("copy", to="y"), S("T", to="z"))
a = np.arange(2000)
scenario(new(a), S("set", slice(1, 50), MASKED), S("repr"), S("str"), S("repr", options={"legacy": "1.13"}))
scenario(new(np.array([[1, 2, 3], [4, 5, 6]], "i1")), S("set", (1, 1), MASKED), S("repr"), get(slice(1)), S("repr", on="y"), S("astype", np.dtype(int), to="z"), S("repr", on="z"))
scenario(new("caf\xe9"), S("str"), S("repr"), new("caf\xe9", mask=True), S("str"), S("repr"), new("Unicode"), S("repr"))
scenario(new([1, 3, 2], mask=[1, 0, 1]), get(0), get(1), S("count"))
FLEXI = np.array([(1, 1, 1)], [("i", int), ("s", "S8"), ("f", float)])
scenario(new(FLEXI), S("set", 0, MASKED), S("filled"), S("filled", 1), S("filled", (1, "x", 2)))
scenario(new((1, 2.0), mask=[(0, 1)], dtype=np.dtype([("a", int), ("b", float)])), f("mvoid", (1, 2.0), mask=[(0, 1)], dtype=np.dtype([("a", int), ("b", float)])))
NESTED = np.dtype([("A", int), ("B", [("BA", int), ("BB", int)])])
scenario(new([(1, (1, 1)), (2, (2, 2))], mask=[(0, (1, 0)), (0, (0, 1))], dtype=NESTED), S("filled", 0), get("B"), S("filled", 0, on="y"), S("filled", on="y"))
scenario(new(np.zeros(2, [("A", "(2,2)i1,(2,2)i1", (2, 2))])), S("fill_value"), S("full_mask"))
scenario(new(np.array([(0, 1, 2), (4, 5, 6)], order="F"), mask=np.array([(0, 0, 1), (1, 0, 0)], order="F"), order="F"), S("filled", 0))
FANCY = np.dtype([("x", int), ("y", [("t", int), ("s", float)])])
scenario(new([(1, (2, 3.0)), (4, (5, 6.0))], mask=[(1, (0, 1)), (0, (1, 0))], dtype=FANCY), S("str"), S("repr"), S("record_str", 0), S("record_tolist", 1))
scenario(new((0, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.0), mask=(False, [[True, False, True], [False, False, True]], False), dtype=np.dtype("int, (2,3)float, float")), S("str"), S("repr"))
INTS = np.dtype([("a", int), ("b", int)])
for mask in ([(0, 0), (1, 0)], NOMASK):
    x = new([(1, 2), (3, 4)], mask=mask, dtype=INTS)
    scenario(x, *(S("record_get", i, k) for i in (0, 1) for k in (0, "a", "b", 1)), S("record_iter", 0), S("record_iter", 1), S("record_len", 0))
EXOTIC = np.dtype([("A", ">i2", (2,))])
scenario(new([([0, 1],)], mask=[([True, False],)], dtype=EXOTIC), S("record_get", 0, "A", to="y"), get("A", to="z"), get(0, on="z", to="z"))
scenario(new(np.array([(1, 1), (2, 2)], INTS)), get("b"), S("set", 0, MASKED, on="y"), S("record_str", 0, display="-X-"), S("record_repr", 0, display="-X-"))
scenario(new(np.array([(1,), (2,)], [("a", "O")])), S("record_str", 0), to=objects)
for d, data, mask in (("i4,(3,)i4", (1, [1, 2, 3]), (False, [False, True, False])), ("(2,2)i4,f8", ([[1, 2], [3, 4]], 1), ([[False, True], [True, False]], False)),
                      ([("a", "i4"), ("b", "i4,i4")], (1, (1, 1)), (True, (True, False))), ([("a", "i4", (3,))], ([1, 2, 3],), ([False, True, False],))):  # fmt: skip
    scenario(new([data], mask=[mask], dtype=np.dtype(d)), S("record_str", 0), S("record_repr", 0), S("str"), S("repr"))
scenario(new([1, 2, 3], mask=[False, True, False]), S("tofile"))
scenario(new((1, (b"", b"")), dtype=np.dtype([("x", int), ("y", [("i", "V1"), ("j", "V1")])])), S("fill_value"))
scenario(new([(1, 1.0), (2, 2.0), (3, 3.0)], dtype=np.dtype("i4,f4")), get([]), get(slice(0)))
scenario(new([[0, 1], [2, 3]]), S("tobytes", None, "F"), S("T", to="y"), S("tobytes", on="y"))
scenario(new([1], mask=False), S("repeat", 10, None, to="y"))

# --- TestMaskedArrayAttributes ---------------------------------------------------------------

scenario(new([1, 2, 3], mask=[1, 0, 0]), new(R("x"), to="y"), new(R("x"), mask=[0, 1, 0], keep_mask=False, to="z"), new(R("x"), mask=[0, 1, 0], keep_mask=True, to="y"))
for hard in (True, False):
    d = [new(np.arange(10), mask=[0, 0, 0, 0, 0, 0, 0, 0, 1, 1], hard_mask=hard)]
    scenario(*d, S("set", slice(1, 4), [10, 20, 30]), S("set", 9, 1), S("set", slice(None, 4), MASKED), S("set", slice(None), 5), S("soften"), S("set", 0, 7), S("harden"))
    grid = [new(np.arange(9).reshape(3, 3), mask=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], hard_mask=hard)]
    scenario(*grid, S("set", (0, 1), MASKED), S("set", (0, 0), 10), S("set", 1, 9), S("set", (slice(None), 2), MASKED), S("set_mask", [[0, 0, 0]] * 3), S("set_mask", NOMASK))
scenario(new([1, 2, 3, 4], mask=[0, 0, 0, 1], hard_mask=True), S("set", slice(None), 0), S("set_mask", [1, 0, 0, 0]), S("set_mask", True))
scenario(new([1, 2, 3], mask=[0, 0, 0]), S("shrink"), S("fill_value"), S("shrink"))
FLAT = new(np.arange(6).reshape(2, 3), mask=[[0, 1, 0], [0, 0, 1]])
scenario(FLAT, S("flat_iter"), S("flat_set", 0, 9), S("flat_set", slice(1, 3), MASKED), S("flat_get", slice(1, 4), to="y"), S("set_flat", 7), S("set_flat", MASKED))
for d in ("i4", "f4", "i2,i2", "i2"):
    scenario(new(np.zeros(4, "i4"), mask=[1, 0, 1, 0]), S("set_dtype", np.dtype(d)), S("set_fill_value", 1), S("set_shape", (2, -1)))
scenario(new(np.zeros(4, "f8,f8")), S("set_dtype", np.dtype(float)), S("set_dtype", np.dtype((float, 2))))

# --- TestFillingValues -----------------------------------------------------------------------

ABC = np.dtype([("a", int), ("b", float), ("c", "S3")])
for d, fills in (("i8", (0, None, 1e20, "stuff", np.nan)), ("S3", (0, None, "abcdef")), (ABC, ([-999, -12345678.9, "???"], None, 999, (9, 1, "???"))),
                 ([("a", int)], (-999999999, None, [5])), ("int, (2,3)float, float", (0, None, (1, 2, 3))), ([("f0", float, (2, 2))], (0, None))):  # fmt: skip
    for v in fills:
        scenario(new(np.zeros(2, np.dtype(d))), S("set_fill_value", v), S("fill_value"), S("set_fill_value", None), new(np.zeros(1, np.dtype(d)), fill_value=v, to="y"))
for names in ("abc", "ABC"):
    other = np.array((-999, -12345678.9, "???"), [(names[0], int), (names[1], float), (names[2], "S3")])
    scenario(new(np.zeros(2, ABC)), S("set_fill_value", other), get("b"), get("c", to="z"))
scenario(new([b"3", b"4", b"5"]), new(R("x"), dtype=np.dtype(int), to="y"), S("fill_value", on="y"), new(R("x"), dtype=np.dtype(float), to="y"), S("astype", np.dtype(int), to="z"),
         S("astype", np.dtype([("a", "S3")]), to="z"), S("get", "a", on="z", to="y"), S("fill_value", on="y"))  # fmt: skip
scenario(new([1, 2, 3], fill_value=-999), get([0, 2, 1]), S("fill_value", on="y"), S("view", to="z"), S("view", fill_value=2, to="z"), S("view", dtype=np.dtype("i4"), to="z"), S("fill_value", on="z"))
FS = np.array([(1, "a"), (2, "b"), (np.pi, "pi")], [("f", float), ("s", "S3")])
scenario(new(FS), S("set_fill_value", 999), get("f"), get("s", to="z"), S("set_fill_value", (9, "???")), get("f"), get("s", to="z"))
scenario(new([1, 2, 3.1]), S("set_fill_value", 999), S("fill_value"))
scenario(new(FLEXI), get(["i", "f"]), S("fill_value", on="y"), get(["s"]), S("fill_value", on="y"))
scenario(new(np.zeros((), "int, (2,3)float, float")), get("f1"), S("fill_value", on="y"))
for fill in ((-999, -999), None):
    scenario(new([(1, 4), (2, 5), (3, 6)], fill_value=fill, dtype=INTS), get("a"), S("set_fill_value", 10, on="y"), S("fill_value"), S("ma_set_fill_value", -10, on="y"), S("fill_value"))
scenario(new([(1.0,), (2.0,)], mask=[(False,), (False,)], fill_value=(np.nan,), dtype=np.dtype([("a", float)])), new(np.zeros(2, "f8,f8"), to="y"), get("f0", on="y", to="z"), S("set_fill_value", np.nan, on="z"), S("fill_value", on="y"))
scenario(new(np.zeros(3, "(2,)S3,(2,)U3")), get("f0"), S("fill_value", on="y"), get("f1"), S("fill_value", on="y"))
scenario(new(["a", "b", "c"], mask=[1, 0, 0]), S("set_fill_value", "X"), S("filled"))
scenario(new(np.array([(1, (2, 3)), (4, (5, 6))], NESTED)), S("fill_value"), get("B"), S("fill_value", on="y"), get("BA", on="y", to="z"), S("fill_value", on="z"))
for unit in ("as", "ns", "ms", "s", "m", "h", "D", "W", "M", "Y"):
    for kind in "Mm":
        d = np.dtype(f"{kind}8[{unit}]")
        scenario(new(np.zeros(2, d), mask=[0, 1]), S("fill_value"), S("filled"), S("str"), to=times)
scenario(new(np.array([("2025-04-01",)], [("foo", "M8[D]")])), S("fill_value"), get("foo"), S("set", 0, MASKED), S("filled"), to=times)

# --- TestMaskedFields ------------------------------------------------------------------------

BASE = new(list(zip([1, 2, 3, 4, 5], [1.1, 2.2, 3.3, 4.4, 5.5], ["one", "two", "three", "four", "five"])), mask=[0, 1, 0, 0, 1], dtype=np.dtype([("a", int), ("b", float), ("c", "S8")]))
scenario(BASE, *(S("set_mask", m) for m in (NOMASK, MASKED, False, True, [0, 0, 0, 1, 1])), S("recordmask"))
for index in (0, slice(None, 3)):
    scenario(BASE, S("set", index, (np.pi, np.pi, "pi")), get("a"), get("b"), get("c"))
scenario(BASE, S("set", 0, MASKED), get("a"), get("b"), get("c"), *(S("record_len", i) for i in range(2)), S("recordmask"))
TWO = np.dtype([("a", float), ("b", float)])
scenario(new(np.zeros(3, TWO)), S("full_mask"), S("set", slice(None), MASKED), S("full_mask"))
PAIRS = np.arange(20.0).view(TWO)
for view in (np.dtype(float), np.dtype((float, 2)), np.dtype([("A", float), ("B", float)]), np.dtype("f4"), None):
    steps = [S("view", to="y")] if view is None else [S("view", dtype=view, to="y")]
    scenario(new(PAIRS), S("write_mask", 0, (1, 0)), *steps, S("set", 1, MASKED, on="y"))
MASKS = [(0, 1), *[(0, 0)] * 7, (1, 1), (1, 0)]
scenario(new(PAIRS), S("set_mask", np.array(MASKS, "?,?")), *(get(i) for i in (1, (1, ...), 0, (0, ...), -2, (-2, ...))))
FI = np.dtype([("a", float), ("b", int)])
scenario(new([(1.0, 1), (2.0, 2)], dtype=FI), get("a"), S("set", 1, 3.0, on="y"), S("record_set", 1, "a", 4.0))
for hard in (False, True):
    masked_all = new(np.zeros(2, FI), mask=True, hard_mask=hard)
    scenario(masked_all, get("a"), S("set", 0, 2, on="y"))
    scenario(masked_all, S("record_set", 0, "a", 2))
scenario(new(1, mask=True, to="y"), new(np.arange(3)), S("set", 0, R("y")))

# --- TestMaskedConstant ----------------------------------------------------------------------

scenario(f("ma_array", MASKED), S("set", (), 1, on="r"), S("str", on="r"), S("repr", on="r"))
scenario(new(MASKED, copy=False), S("set", (), 1), S("write_data", (), 1), S("write_mask", (), False), S("set_mask", False))
scenario(new(MASKED), S("set", (), 1), S("fill_value"), f("asarray", MASKED), f("getdata", MASKED), f("ma_copy", MASKED))
scenario(new([1.0, 2.0]), S("write_data", 0, 5), S("set", 0, MASKED), S("tolist"), S("tolist", 0))

# --- TestMaskedArrayMethods, TestMaskedArrayFunctions ----------------------------------------

scenario(new([[1, 2, 3], [4, 5, 6]]), S("set", (0, 1), MASKED), S("T", to="y"), S("set", (1, 0), 10, on="y"), S("set", (0, 1), MASKED, on="y"), S("T", on="y", to="z"))
scenario(new(np.zeros((3, 3))), S("set", (0, 0), 10), S("set", (1, 1), MASKED), S("set", (2, 2), 20), S("diagonal", to="y"), S("set", (1, 1), 15), S("diagonal", to="z"))
scenario(new([[1, 2, 3, 4, 5]], mask=[0, 0, 1, 0, 0]), S("T", to="y"), S("ravel", to="z"), S("squeeze", to="z"), S("swapaxes", 0, 1, to="z"))
for order in "CFAK":
    for data in (np.arange(12).reshape(3, 4), np.arange(12).reshape(3, 4).T):
        scenario(new(data, mask=data % 5 == 0), S("ravel", order, to="y"), S("flatten", order, to="z"))
x = [new(np.arange(12)), S("set", [1, -2], MASKED)]
scenario(*x, S("tolist"), S("reshape", (3, 4), to="x"), S("tolist"))
scenario(new([(1, 1.1, "one"), (2, 2.2, "two"), (3, 3.3, "thr")], dtype=np.dtype([("a", int), ("b", float), ("c", "S8")])), S("set", -1, MASKED), S("tolist"), S("toflex"))
scenario(new([(0, 1), (2, 3)], dtype=INTS), S("record_tolist", 0), S("write_mask", 0, (0, 1)), S("record_tolist", 0), S("record_tolist", 1), S("tolist"))
for d in ("i8", "i4,S3,f8", "int, (2,3)float, float"):
    data = np.zeros(10, d)
    scenario(new(data), S("toflex"), S("set", [0, 1, 2, -1], MASKED), S("toflex"), S("torecords"))
FLEX = np.array([(1, 0), (2, 0), (3, 1)], [("_data", int), ("_mask", bool)])
scenario(f("fromflex", FLEX), f("fromflex", np.zeros(2, "i4,?")), f("fromflex", np.zeros(2, [("_data", INTS), ("_mask", "?,?")])))
scenario(f("masked_where", np.array([0, 1, 0], bool), np.array([1, 2, 3])), f("masked_equal", [1, 2, 3], 3), f("masked_not_equal", [1, 2, 3], 3), f("masked_equal", [1, 2, 3], 2, to="y"), S("fill_value", on="y"))
scenario(f("masked_where", [[1, 0, 0], [0, 0, 0]], np.zeros((2, 2))), f("masked_where", np.zeros((2, 3), bool), np.zeros((3, 2))), f("masked_where", False, np.float64(1.0)))
scenario(f("masked_where", [0, 1], np.zeros(2, TWO)), f("masked_where", np.array([(0, 1), (0, 0)], "?,?"), np.zeros(2, TWO)))
for op, args in (("masked_greater", (2,)), ("masked_greater_equal", (2,)), ("masked_less", (2,)), ("masked_less_equal", (2,)), ("masked_not_equal", (2,)), ("masked_equal", (2,)),
                 ("masked_inside", (1, 3)), ("masked_outside", (1, 3)), ("masked_inside", (3, 1)), ("masked_outside", (3, 1))):  # fmt: skip
    x, y = new(np.arange(5), mask=[1, 0, 0, 0, 0]), new([1, 2, 3, 4, 5], mask=[1, 0, 0, 0, 0], to="y")
    # `masked_inside` and `masked_outside` make an array remember its default fill value.
    scenario(f(op, np.arange(5), *args), x, S("fill_value"), f(op, R("x"), *args), y, S("fill_value", on="y"), f(op, R("y"), *args))
for full in ([[1.0, 2], [3, 4]], [[np.nan, 2], [3, np.inf]]):
    for copy in (True, False):
        scenario(new(full), f("masked_invalid", R("x"), copy=copy) if copy else f("masked_invalid", np.array(full), copy=copy), S("set", (0, 0), MASKED, on="r"))
scenario(f("masked_invalid", np.array([1, 2], object)), to=objects)

# --- TestMaskedWhereAliases ------------------------------------------------------------------

scenario(f("masked_values", np.array([-32768.0]), np.int16(-32768)), f("masked_values", np.inf, np.inf), f("masked_values", np.inf, -np.inf), f("masked_values", [1, 2, 3, 4], 5, shrink=True), f("masked_values", [1, 2, 3, 4], 5, shrink=False))
for mask in (NOMASK, [1, 0, 0, 0]):
    scenario(new([1, 2, 3, 4], mask=mask), S("mask_where", [False, False, True, False]), S("mask_where", DATA("x")))
for a in (np.array([[1, 2], [3, 4]]), np.arange(1, 9).reshape(2, 2, 2)):
    scenario(new(a, mask=a % 2 == 0), get(0), get(1, to="z"), get(0, on="y", to="v"), get(1, on="z", to="v"))

g.save()
objects.save()
times.save()
