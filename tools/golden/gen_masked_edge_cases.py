"""Masked arrays: rare input whose result depends on the order of NumPy's checks, on conversions
of single values, or on arrays without elements, axes or bytes."""

import itertools

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, T, run

g = golden.Golden("ma", "masked_edge_cases", duplicates="skip")
AB = np.dtype([("a", "i4"), ("b", "f8")])
SUB = np.dtype([("s", "i4", (2, 2))])
INNER = np.dtype([("n", [("x", "i4"), ("y", "f8")], (2,))])
VOIDS = np.array([b"abc", b"de"], "V3")
NAN = float("nan")


def scenario(*steps):
    g.case("scenario", run, *steps)


def new(data, to="x", op="new", **kwargs):
    return S(op, data, to=to, on=None, **kwargs)


# --- shapes and dtypes ---------------------------------------------------------

for shape, axis, mask in itertools.product([(), (2,), (2, 3)], [(0,), (), -1, (0, 0), (5,)], [NOMASK, False]):
    scenario(new(np.zeros(shape), mask=mask), S("count", axis=axis), S("count", axis=axis, keepdims=True))
for source, to, shape in itertools.product(["i4", "i4,f8"], ["i4,i4", "f8", "f8,f8"], [(0,), (0, 2)]):
    scenario(
        new(np.zeros(shape, source), mask=np.zeros(shape, np.ma.make_mask_descr(np.dtype(source)))),
        S("astype", np.dtype(to), to="y"),
        S("filled", on="y"),
        S("set_mask", True, on="y"),
    )
# The fill value is converted before the data.
scenario(new(np.array([1e300, 1]), fill_value=1e200), S("astype", np.dtype("f4"), to="y"))
scenario(new(np.array([1j, NAN]), fill_value=2j), S("astype", np.dtype("i4,i4"), to="y"))
scenario(new(np.array([1e300, 1]), fill_value=1e200), new(R("x"), to="y", dtype=np.dtype("f4")))
scenario(new(np.array(["1", "2"]), fill_value="7"), S("astype", np.dtype("i2"), to="y"), S("fill_value", on="y"))
scenario(new(np.array(["1", "2"]), fill_value="q"), S("astype", np.dtype("i2"), to="y"))
scenario(new(np.zeros((), AB), mask=False), new(L(R("x"), R("x")), to="y"), new(L(R("x"), R("x")), to="y", dtype=AB))
# Byte orders in lists.
scenario(new(np.array([1.5, 2], ">f8")), new(L(R("x"), R("x")), to="y"))
scenario(new(np.array([1, 2], ">i2")), new(np.array([1, 2], "<i4"), to="z"), new(L(R("x"), R("z")), to="y"))
for d in ("V0", "V3"):
    scenario(new(np.zeros(2, d), mask=[1, 0]), new(L(R("x"), R("x")), to="y"))
# The mask of a copy is writeable, that of a view may not be.
for shape, kwargs in itertools.product([(0, 2), (3, 2)], [{}, {"copy": True}]):
    scenario(
        new(np.zeros(shape), mask=np.zeros(shape, bool)),
        S("diagonal", 0 if shape[0] == 0 else 2, to="y"),
        S("masked_invalid", R("y"), to="z", on=None, **kwargs),
        S("masked_greater", R("y"), 0, to="z", on=None, **kwargs),
        S("set", (), MASKED, on="z"),
        S("set", (), MASKED, on="y"),
    )

# --- records and elements without fields ---------------------------------------

for mask, i in itertools.product([NOMASK, [1, 0]], [0, 1]):
    scenario(
        new(VOIDS, mask=mask),
        *[S("record_get", i, j) for j in (0, "a", -1, ["a"], [])],
        S("record_len", i),
        S("record_filled", i),
        S("record_filled", i, b"x"),
        S("record_tolist", i),
        S("record_set", i, 0, 1),
        S("record_set", i, "a", 1),
    )
for d in (AB, SUB, INNER, np.dtype([("n", [("m", [("k", "i4"), ("l", "f8")]), ("c", "u1")])])):
    scenario(new(np.zeros(3, d), mask=[1, 0, 0]), S("recordmask"), S("set_mask", [0, 1, 0]), S("recordmask"))
for d in ("V0", "V3"):
    a = np.zeros(3, d)
    for value in (np.zeros((), d), np.array(3), 3, b"ab", 1j, MASKED, R("x")):
        for i in (0, [0], [0, -1], np.array([True, False, True]), slice(None), ()):
            scenario(new(a, mask=[1, 0, 0]), S("set", i, value))

# --- fill values ---------------------------------------------------------------

FILLS = [
    None, 1, 2.7, 300, -1, NAN, float("inf"), "a", b"q", "12", "é", True, 1j, np.float32(3.3), np.int8(-3), np.array(3),
    np.array([1, 2]), np.str_("5"), (1, 2), [1, 2], (1, (2, 3)), ("a", "b"), (300, "7"), ([1, 2], (3, 4)), ([1], 2), (1,),
    (1, 2, 3), [], MASKED, L(1, MASKED), T(1, MASKED), R("w"),
]  # fmt: skip
for d in ("f2,i1", "S1,U1", "(2,)i1,f2", "i1,(2,2)f4", "?,u8", [("a", "S2", (2,)), ("b", [("c", "u1"), ("d", "f2")])]):
    for fill in FILLS:
        scenario(new(np.array((3,), "i4"), to="w"), new(np.zeros(2, d), mask=True, fill_value=fill), S("filled"), S("set_fill_value", fill))
for d in ("u1", "f2", "S1", "U3", "?", "q", "Q", ">i4", "V3"):
    for fill in FILLS:
        if d == "V3" and fill is None:
            continue
        scenario(new(np.array(3), mask=True, to="w"), new(np.zeros(2, d), mask=[1, 0], fill_value=fill), S("filled", fill), S("set_fill_value", fill))
scenario(new(np.zeros(2, "q")), S("fill_value"), new(np.zeros(2, "Q"), to="y"), S("fill_value", on="y"), S("repr"), S("repr", on="y"))
for d in ("i4", AB):
    empty = np.zeros(0, d)
    scenario(new(empty, mask=np.zeros(0, bool)), S("get", 0), S("fill_value"), S("get", slice(None), to="y"), S("fill_value", on="y"))
scenario(new(np.zeros(0, AB)), S("get", "a", to="y"), S("fill_value", on="y"))

# --- masks ---------------------------------------------------------------------

MASKS = [None, NOMASK, True, [1, 0], [True], [], "a", 1j, [1.5, NAN], np.array([[1], [0]]), L(1, MASKED), L(L(1, 2), MASKED), R("x"), b"a"]
for m, d, hard, before in itertools.product(MASKS, ["i4", AB], [True, False], [NOMASK, True]):
    scenario(new(np.zeros(2, d), mask=before, hard_mask=hard), S("set_mask", m))
    scenario(new(np.zeros((), d), mask=before, hard_mask=hard), S("set_mask", m))
for m, d, op in itertools.product(MASKS, ["i4", AB], ["new", "ma_array"]):
    scenario(new([5, 6], to="x"), new(np.zeros(2, d), mask=m, op=op, to="y"))
    scenario(new([5, 6], to="x"), S("masked_where", m, np.zeros(2, d), to="y", on=None))
    scenario(new(5, to="x"), new(np.zeros((), d), mask=m, op=op, to="y"))
for d in (AB, "i4"):
    scenario(new(np.zeros(2, d), mask=True), new(R("x"), to="y", op="ma_array", keep_mask=False), S("repr", on="y"), S("mask_where", [1, 0], on="y"))
    scenario(new(np.array(1), mask=False), new(R("x"), to="y", dtype=np.dtype(d)), S("set_mask", True, on="y"))
for copy in (True, False):
    scenario(new(np.zeros(2, "i4,i4"), mask=[1, 0]), S("masked_where", [False, True], R("x"), to="y", on=None, copy=copy))
    scenario(new([1, 2, 3], mask=[1, 0, 0]), S("masked_where", [False, True, False], R("x"), to="y", on=None, copy=copy))

# --- lists with masked values --------------------------------------------------

INDEXES = [0, (), ..., slice(None), slice(0, 1), [0], [0, 1], [5], [0, 5], np.array([True, False]), np.array([[0, 1]]), None, True, 5, (0, 0)]
VALUES = [
    L(MASKED, 2), L(2, MASKED), T(2, MASKED), L(MASKED, "a"), L("a", MASKED), L(1, "a", MASKED), L(L(1, MASKED), 2), L(L(MASKED), L(1)),
    L(MASKED, MASKED, 3), L(MASKED), L(1, MASKED, R("y")), L(R("one"), 2), L(R("y"), R("y")), L(R("y"), MASKED), L([1, 2], [3]),
]  # fmt: skip
for d, value, i in itertools.product(["f8", "i4", "S2", AB], VALUES, INDEXES):
    if d not in ("f8", "i4") and not isinstance(i, int):
        continue
    scenario(
        new([1.5, 2.5], mask=[0, 1], to="y"),
        new(3.5, mask=True, to="one"),
        new(np.array([10, 20], "i8").astype(d), mask=[1, 0]),
        S("set", i, value),
    )
for d, value in itertools.product([AB, SUB, INNER, np.dtype("U2,i8"), np.dtype("i4,S3")], VALUES + [T(MASKED, 1.5), T(1.5, MASKED), T("a", 1, 2)]):
    a = np.zeros(2, d)
    names = list(a.dtype.names)
    for i in (0, slice(None), [0], [5], "nope", names[0], names[:1], names[::-1]):
        if isinstance(i, int) or d == AB:
            scenario(new([1.5, 2.5], mask=[0, 1], to="y"), new(3.5, mask=True, to="one"), new(a, mask=True), S("set", i, value))
for d, value in itertools.product([None, "f8", "i4", "S3", AB], VALUES):
    kwargs = {} if d is None else {"dtype": np.dtype(d)}
    scenario(new([1.5, 2.5], mask=[0, 1], to="y"), new(3.5, mask=True, to="one"), new(value, **kwargs))

# --- comparisons with masked arrays ---------------------------------------------

LIMITS = [R("one"), R("rec"), R("text"), R("x"), 2, "a", b"a", 1j, MASKED, np.float32(1.5), np.array([1, 2, 3]), np.array("a")]
COMPARISONS = ["masked_greater", "masked_greater_equal", "masked_less", "masked_less_equal", "masked_equal", "masked_not_equal"]
START = [
    new(2.5, mask=True, to="one"),
    new(np.zeros((), AB), mask=True, to="rec"),
    new(np.array("b"), mask=False, to="text"),
]
for limit in LIMITS:
    for op, source in itertools.product(COMPARISONS, [np.array([1, 2, 3]), np.array(["a", "b", "c"])]):
        scenario(*START, new(source, mask=[0, 1, 0]), S(op, R("x"), limit, to="y", on=None))
    for other in LIMITS:
        for op in ("masked_inside", "masked_outside"):
            scenario(*START, new([1, 2, 3], mask=[0, 1, 0]), S("fill_value"), S(op, R("x"), limit, other, to="y", on=None))
    if limit is not MASKED:
        scenario(*START, new([1, 2, 3], mask=[0, 1, 0]), S("masked_values", R("x"), limit, to="y", on=None))

# --- texts ----------------------------------------------------------------------

for data, mask, threshold in itertools.product([1.5, np.zeros((), AB), [1, 2]], [False, True, NOMASK], [0, 1]):
    scenario(new(data, mask=mask), *[S(op, options={"threshold": threshold}) for op in ("repr", "str")])

g.save()
