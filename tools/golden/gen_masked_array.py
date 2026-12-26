"""Masked arrays: scenarios written by hand, many of them after numpy/ma/tests/test_core.py."""

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, T, run

g = golden.Golden("ma", "masked_array", duplicates="skip")
SL = slice(None)
AB = np.dtype([("a", "i4"), ("b", "f8")])
NESTED = np.dtype([("a", "i2"), ("n", [("x", "f4"), ("y", "S2")]), ("s", "f8", (2,))])
SUB = np.dtype([("u", "i4", (2,)), ("v", "?")])


def scenario(*steps):
    g.case("scenario", run, *steps)


def new(data, *args, to="x", op="new", **kwargs):
    return S(op, data, *args, to=to, on=None, **kwargs)


def records(dtype, n=3):
    out = np.zeros(n, dtype)
    for i, name in enumerate(out.dtype.names):
        field = out[name]
        if field.dtype.names:
            field["x"] = np.arange(n) + 0.5
            field["y"] = [b"p", b"qq", b"r"][:n]
        else:
            field[...] = (np.arange(n) * 2 + i).reshape((n,) + (1,) * (field.ndim - 1))
    return out


INTS = np.array([1, 2, 3, 4, 5], "i4")
FLOATS = np.array([1.5, -2.0, 3.25, 0.0])
GRID = np.arange(6.0).reshape(2, 3)
GRID_MASK = np.array([[1, 0, 0], [0, 0, 1]], bool)
DATA_OF = {
    "ints": INTS,
    "floats": FLOATS,
    "grid": GRID,
    "fortran": np.asfortranarray(GRID),
    "bools": np.array([True, False, True]),
    "u2": np.array([7, 8], "u2"),
    "f4": np.array([[1.5], [2.5]], "f4"),
    "c8": np.array([1 + 2j, 3], "c8"),
    "bytes": np.array([b"ab", b"c", b""]),
    "text": np.array(["ab", "c", "def"]),
    "void": np.array([b"abc", b"de"], "V3"),
    "zero_d": np.array(5),
    "empty": np.zeros((0, 2)),
    "ab": records(AB),
    "nested": records(NESTED),
    "sub": records(SUB, 2),
    "ab_0d": records(AB)[1:2].reshape(()),
}

# --- constructor ---------------------------------------------------------------

for name, a in DATA_OF.items():
    n = a.size
    some = (np.arange(n) % 2).reshape(a.shape).astype(bool)
    for op in ("new", "ma_array"):
        scenario(new(a, op=op), S("fill_value"), S("full_mask"), S("recordmask"))
        for mask in (some, True, False, None, [1] * n, some.astype(int).ravel(), [1], MASKED, 0):
            scenario(new(a, mask=mask, op=op), S("filled"), S("recordmask"))
    scenario(new(a, mask=some, copy=True), new(R("x"), to="y"), new(R("x"), to="z", copy=True))
    scenario(
        new(a, mask=some, hard_mask=True, fill_value=None),
        new(R("x"), to="y", op="ma_array"),
        new(R("x"), to="z", ndmin=3),
        S("set_mask", True, on="y"),
        S("unshare", on="y"),
        S("set_mask", False, on="y"),
        S("set_mask", False),
    )
    scenario(
        new(a, mask=some),
        new(R("x"), to="y", mask=~some),
        new(R("x"), to="y", mask=~some, keep_mask=False),
        new(R("x"), to="y", keep_mask=False),
        new(R("x"), to="y", keep_mask=False, shrink=False),
        new(DATA("x"), to="y", keep_mask=False, shrink=False),
        new(R("x"), to="y", mask=NOMASK),
        new(R("x"), to="y", mask=np.array(True)),
        new(R("x"), to="y", mask=np.bool(True), copy=True),
        new(DATA("x"), to="y", mask=MASK("x")),
        new(DATA("x"), to="y", mask=MASK("x"), copy=True),
        new(DATA("x"), to="y", mask=R("x")),
    )
    for f in ("asarray", "asanyarray"):
        scenario(
            new(a, mask=some, hard_mask=True),
            S(f, a, to="y"),
            S(f, R("x"), to="y"),
            S(f, R("x"), a.dtype, to="y"),
            S(f, R("x"), order="F", to="y"),
            S(f, R("x"), order="C", to="y"),
            S(f, R("x"), "S7", to="y"),
            S("ma_copy", a, to="z"),
            S("ma_copy", R("x"), to="z"),
            S("getdata", R("x")),
            S("getdata", a),
        )

for a in (INTS, GRID, DATA_OF["ab"], DATA_OF["fortran"][:, ::2]):
    for order in ("C", "F", "A", "K"):
        for copy in (False, True):
            scenario(
                new(a, mask=True, order=order, copy=copy),
                new(R("x"), to="y", order=order, copy=copy, ndmin=2),
                S("copy", order, to="z"),
                S("ravel", order, to="z"),
                S("flatten", order, to="z"),
            )

for mask in ([1, 0], [[1, 0, 1], [0, 0, 0]], [1, 0, 1, 1, 0, 0], np.zeros((3, 2), bool), [], "ab"):
    scenario(new(GRID, mask=mask))
    scenario(new(records(AB), mask=mask))
for mask in (
    [(1, 0), (0, 0), (1, 1)],
    [True, False, True],
    [0, 1, 0],
    np.array([(1, 0), (0, 0), (1, 1)], "?,?"),
    (1, 0),
    [(1, 0)],
    [(1, 0), (0, 1)],
    1.5,
    np.array([1.5, 0, 0]),
):
    for a in (records(AB), records(SUB, 3), records(NESTED)):
        scenario(new(a, mask=mask), S("filled"))

for dtype in ("i1", "f4", ">f8", "c8", "?", "S2", "U3", "i4,f8"):
    for data in (INTS, [1, 2, 3], (1.5, 2.5), GRID):
        scenario(new(data, mask=[1] + [0] * (len(np.ravel(data)) - 1), dtype=np.dtype(dtype), fill_value=3))
    scenario(
        new(INTS, mask=[1, 0, 0, 1, 0], fill_value=77),
        new(R("x"), to="y", dtype=np.dtype(dtype)),
        S("astype", np.dtype(dtype), to="z"),
        S("fill_value", on="z"),
    )

# Lists with masked values in them.
for data in (
    L(1, MASKED, 3),
    L(1.5, MASKED),
    L(MASKED, MASKED),
    T(1, MASKED),
    L([1, 2], [3, 4]),
    L(L(1, MASKED), L(3, 4)),
    L(1j, MASKED),
    L("abc", MASKED),
    L(b"abc", MASKED),
    L(True, MASKED),
    L(True, False),
):
    scenario(new(data), S("filled", 7))
    scenario(new(data, mask=True))
    scenario(new(data, keep_mask=False))
    for dtype in ("i4", "f4", "?", "c16", "S3", "U3"):
        if dtype != "i4" or data != L("abc", MASKED):
            scenario(new(data, dtype=np.dtype(dtype)))
scenario(
    new([1, 2], mask=[0, 1]),
    new([3.5, 4], mask=[1, 0], to="y"),
    new(L(R("x"), R("y")), to="z"),
    new(L(R("x"), [5, 6]), to="z"),
    new(L([5, 6], R("x")), to="z", dtype=np.dtype("f4")),
    new(T(R("x"), R("y"), R("x")), to="z"),
    new(L(DATA("x"), MASK("y")), to="z"),
    new(L(R("x"), [1, 2, 3]), to="z"),
)
scenario(
    new(3.5, mask=True),
    new(3.5, mask=False, to="y"),
    new(L(R("x"), R("y"), 1), to="z"),
    new(L(R("y"), R("y"), 1), to="z"),
    new(L(R("x"), R("y"), 1), to="z", dtype=np.dtype("i4")),
)
scenario(new(L(T(1, MASKED), T(2, 3)), dtype=np.dtype("i4,f8")))
scenario(new(L(T(MASKED, 1.5), T(2, 3)), dtype=np.dtype("i4,f8")))
scenario(new(MASKED), S("set_mask", False), S("set", (), 1), S("fill_value"))
scenario(new(MASKED, copy=True), S("set_mask", False), S("set", (), 1), S("set", (), MASKED))
scenario(S("ma_copy", MASKED), S("ma_filled", MASKED), S("ma_filled", MASKED, 3), S("getdata", MASKED))
scenario(new(2.5), new(7, to="y"), new("text", to="z"), S("get", ()), S("get", ...))
scenario(S("ma_filled", [1, 2], 3), S("ma_filled", 5), S("ma_filled", INTS, 1))

# --- fill values ---------------------------------------------------------------

VALUES = [
    None, 0, 1.5, -1, 2**40, 1e30, 1j, True, "N/A", "7", b"xy", [1, 2], [], (1, 2.5), np.float32(2.5),
    np.array(9), np.array([3, 4]), np.array("5"), MASKED, np.str_("8"), [[1, 2], [3]], np.void(b"abc"),
    ("a", 1), (1, (2.5, "zz"), 3), ((1, 2), (3, 4)), np.array((3, 4.5), AB), np.array([1.5, 2.5]),
]  # fmt: skip
for name in ("ints", "floats", "bools", "u2", "f4", "c8", "bytes", "text", "void", "ab", "nested", "sub"):
    a = DATA_OF[name]
    mask = [True] + [False] * (len(a) - 1)
    for v in VALUES:
        numeric_to_void = name == "void" and not isinstance(v, (bytes, np.void, type(None)))
        if numeric_to_void or (name == "void" and isinstance(v, np.void)):
            continue
        scenario(
            new(a, mask=mask, fill_value=v),
            S("filled"),
            S("get", slice(0, 2), to="y"),
            S("set_fill_value", v),
            S("fill_value", on="y"),
            S("filled", v),
        )
        scenario(new(a, mask=mask), S("set_fill_value", v), S("filled"), S("set_fill_value", 1))
scenario(
    new(INTS, mask=[1, 0, 0, 0, 1]),
    S("fill_value"),
    S("get", slice(1, None), to="y"),
    S("reshape", (5, 1), to="z"),
    S("set_fill_value", 5, on="y"),
    S("view", to="w"),
    S("set_fill_value", 6, on="w"),
    S("copy", to="c"),
    S("set_fill_value", 7, on="c"),
    S("set_fill_value", 2.75),
    S("set_fill_value", None),
    S("ma_set_fill_value", 11),
    S("filled"),
)
scenario(
    new(INTS, fill_value=3),
    new(FLOATS, fill_value=3, to="y"),
    new(INTS, to="z"),
    S("fill_value", on="z"),
    S("common_fill_value", R("x"), R("y")),
    S("common_fill_value", R("x"), R("z")),
    S("common_fill_value", R("z"), INTS),
    S("common_fill_value", R("z"), 5),
    S("common_fill_value", FLOATS, 5.5),
    S("common_fill_value", R("x"), L(1, 2)),
    S("common_fill_value", MASKED, 5.5),
)
scenario(
    new(records(AB), mask=[1, 0, 1], fill_value=(-9, -1.5)),
    S("get", "a", to="y"),
    S("set_fill_value", 77, on="y"),
    S("fill_value"),
    S("get", ["b", "a"], to="z"),
    S("get", ["b"], to="z"),
    S("set_fill_value", (1, 2)),
    S("filled"),
    S("filled", (5, 6)),
)
scenario(
    new(records(SUB), fill_value=((1, 2), True)),
    S("get", "u", to="y"),
    S("fill_value", on="y"),
    S("record_get", 0, "u"),
    S("record_get", 0, 0),
    S("record_get", 0, 1),
)
scenario(
    new(records(SUB), fill_value=np.array(([1, 2], True), SUB), mask=[1, 0, 1]),
    S("get", "u", to="y"),
    S("fill_value", on="y"),
    S("record_get", 0, "u"),
    S("filled"),
    S("record_filled", 0),
    S("record_filled", 0, 4),
)
for dtype in ("i4", "f8", "S3", "?"):
    scenario(
        new(np.array([1, 0, 3]), mask=[0, 1, 0], fill_value=5),
        S("view", dtype=np.dtype(dtype), to="y"),
        S("fill_value", on="y"),
        S("view", fill_value=8, to="z"),
        S("view", dtype=np.dtype("u8"), fill_value=9, to="z"),
        S("astype", np.dtype(dtype), to="w"),
        S("fill_value", on="w"),
    )

# --- indexing ------------------------------------------------------------------

BOOLS = np.array([True, False, True, False, True])
ONE_D = [
    0, -1, 5, slice(1, 4), slice(None, None, -2), ..., None, (), (0, ...), (..., 0), np.array(2), np.int8(3),
    np.array([0, 3, 3]), [4, 1], BOOLS, np.arange(5) == 0, np.array([], int), True,
    (None, slice(2)), np.array([[0, 1], [2, 3]]), np.zeros(5, bool), (1, 2), "a", ["a"], np.zeros(4, bool),
]  # fmt: skip
SET = [
    9, 2.5, MASKED, R("y"), [7, 8], L(MASKED, 7), NOMASK, [], "3", np.array([5, 6]), np.array(True), L(MASKED),
]  # fmt: skip
for hard in (False, True):
    for mask in (NOMASK, [0, 1, 1, 0, 0]):
        for index in ONE_D:
            steps = [new(INTS, mask=mask, hard_mask=hard, fill_value=-5), S("get", index, to="z")]
            for value in (3, MASKED, [7, 8]):
                steps.append(S("set", index, value))
            scenario(*steps, S("fill_value"))
        for value in SET:
            for index in (0, slice(1, 3), np.array([4, 0]), BOOLS, ..., slice(1, 2)):
                scenario(
                    new(INTS, mask=mask, hard_mask=hard),
                    new([10, 20], mask=[1, 0], to="y"),
                    S("set", index, value),
                    S("set", index, 1),
                )
for index in (
    0, (0, 1), (1, 2), (SL, 1), (..., 2), (0, ...), GRID_MASK, ([0, 1], [2, 2]), (None, 1), (0, None, 2),
    (np.array(0), np.array(1)), (slice(None, None, -1), slice(1, None)), (0, slice(5, 9)), (2, 0), (0, 1, 2),
    (np.array([True, False]), 1), (np.array([[0], [1]]), np.array([0, 2])), np.array([0]), (0, slice(0, 1)),
):  # fmt: skip
    for hard in (False, True):
        for a in (GRID, DATA_OF["fortran"]):
            scenario(
                new(a, mask=GRID_MASK, hard_mask=hard),
                S("get", index, to="y"),
                S("set", index, -1.5),
                S("write_mask", ..., False),
                S("get", index, to="z"),
                S("set", index, MASKED),
                S("set", index, R("y")),
                S("set", (), R("x")),
            )
# Masked arrays as indices.
scenario(
    new(INTS, mask=[0, 1, 0, 0, 1]),
    new([0, 1, 4], mask=[0, 1, 0], to="i"),
    new([True, True, False, False, True], mask=[0, 0, 0, 1, 1], to="b"),
    S("get", R("i"), to="y"),
    S("get", R("b"), to="y"),
    S("set", R("i"), 7),
    S("set", R("i"), R("i")),
    S("set", R("b"), 8),
    S("set", R("b"), MASKED),
    S("harden"),
    S("set", R("i"), 9),
    S("set", R("b"), 10),
    S("set", R("b"), L(MASKED, 1, 2)),
)
scenario(new(np.array(4)), S("get", ()), S("set", (), MASKED), S("get", ()), S("get", ..., to="y"), S("set", (), 5))
scenario(new(np.array(4), hard_mask=True, mask=True), S("set", (), 3), S("set", ..., 3), S("get", ()))

# Views and sharing.
scenario(
    new(GRID, mask=GRID_MASK),
    S("get", (0, SL), to="y"),
    S("set", 1, MASKED, on="y"),
    S("set", 0, 5, on="y"),
    S("unshare", on="y"),
    S("set", 0, MASKED, on="y"),
    S("T", to="z"),
    S("set", (2, 1), 4, on="z"),
    S("get", [1, 0], to="w"),
    S("set", ..., MASKED, on="w"),
    S("reshape", -1, to="r"),
    S("set", 3, MASKED, on="r"),
    S("shrink"),
    S("set_mask", False),
    S("shrink"),
    S("set", (0, 0), MASKED, on="y"),
    S("set", (0, 0), MASKED),
)
scenario(
    new(FLOATS),
    S("get", slice(2), to="y"),
    S("set", 0, MASKED, on="y"),
    S("set", 1, 9, on="y"),
    S("get", slice(2), to="y"),
    S("set_mask", [0, 1, 1, 0]),
    S("get", slice(2), to="y"),
    S("set_mask", 0, on="y"),
    S("set_flat", 3),
    S("set_flat", L(1, 2, 3, MASKED)),
)
scenario(new(GRID[:, ::2], mask=True), S("set_flat", 3), S("get", (SL, slice(1)), to="y"), S("set_flat", 4, on="y"))

# --- masks ---------------------------------------------------------------------

MASKS = [
    True, False, 1, 0, 2.5, MASKED, NOMASK, [1, 0, 1, 0], [1, 0], [], [1, 0, 1, 0, 1, 1], [[1, 0], [0, 1]],
    np.bool(True), np.array(True), np.array([1, 1, 0, 0]), np.array([1.5, 0, 0, 0]), R("y"), MASK("y"), "a", 1j,
    np.array([True, False, True, False]), np.int8(3), [True, True, False, False], np.array([1, 0], bool),
]  # fmt: skip
for hard in (False, True):
    for start in (NOMASK, [0, 1, 0, 1]):
        for mask in MASKS:
            scenario(
                new(FLOATS, mask=start, hard_mask=hard),
                new(INTS[:4], mask=[1, 1, 0, 0], to="y"),
                S("view", to="z"),
                S("set_mask", mask),
            )
for hard in (False, True):
    for a in (records(AB), records(SUB), records(NESTED), DATA_OF["ab_0d"]):
        n = a.size
        dtype = np.ma.make_mask_descr(a.dtype)
        full = np.ones(a.shape, dtype)
        for mask in (
            True, False, 1, 0, MASKED, [1, 0, 1][:n], [True, False, False][:n], full, np.array(True), 2.5,
            (1, 0), [(1, 0), (0, 1), (0, 0)][:n], [], np.array([1, 0, 0][:n]), full.ravel()[:1], "a",
        ):  # fmt: skip
            scenario(new(a, hard_mask=hard), S("set_mask", mask), S("set_mask", False), S("recordmask"))
scenario(new(INTS), S("set_recordmask", [1]), S("harden"), S("soften"), S("recordmask"), S("shrink"))
for shape in ((2, 0), (0, 2), (0,), (2, 2), (), (1,)):
    scenario(new(np.zeros(shape, AB)), S("recordmask"), S("set_mask", True), S("recordmask"), S("filled"))

# --- records -------------------------------------------------------------------

FIELD_VALUES = [5, MASKED, [1, 2, 3], R("y"), L(MASKED, 1, 2), np.array([7.5, 8.5, 9.5]), [1, 2]]
for hard in (False, True):
    for a, names in ((records(AB), ["a", "b"]), (records(NESTED), ["a", "n", "s"]), (records(SUB), ["u"])):
        for name in names:
            for value in FIELD_VALUES:
                if name in ("s", "u") and isinstance(value, dict) and "list" in value:
                    continue
                scenario(
                    new(a, mask=[0, 1, 0], hard_mask=hard),
                    new([4, 5, 6], mask=[1, 0, 0], to="y"),
                    S("get", name, to="z"),
                    S("set", name, value),
                    S("filled", 9),
                )
for a, value in (
    (records(AB), (9, 9.5)),
    (records(NESTED), (9, (9.5, b"z"), 4)),
    (records(SUB), ([8, 9], True)),
):
    for hard in (False, True):
        for index in (1, slice(1, None), ..., [0, 2], np.array([True, False, True]), "zz", ["a", "a"]):
            if type(index) is list and "a" in index and "u" in a.dtype.names:
                continue
            scenario(
                new(a, mask=[0, 1, 0], hard_mask=hard),
                S("get", index, to="y"),
                S("set", index, MASKED),
                S("set", index, value),
                S("set", index, 3),
                S("set", index, R("x")),
            )
scenario(new(records(AB)), S("get", ["a"], to="y"), S("set", 0, 5, on="y"), S("set", ["a"], MASKED), S("set", ["a"], 5))
for hard in (False, True):
    for i in (0, 1):
        for field in ("a", "b", "s", 0, 1, 2, -1, 3, -5, ["a", "b"], "zz", "n"):
            for value in (7, MASKED, R("y"), [1, 2], R("one"), b"4"):
                scenario(
                    new(records(NESTED) if field in ("s", "n", 2) else records(AB), mask=[1, 0, 0], hard_mask=hard),
                    new([4, 5], mask=[1, 0], to="y"),
                    new(4.5, mask=True, to="one"),
                    S("get", i),
                    S("record_get", i, field),
                    S("record_set", i, field, value),
                    S("record_get", i, field),
                    S("record_filled", i),
                    S("record_filled", i, 3),
                )
scenario(new(DATA_OF["void"], mask=[1, 0]), S("get", 0), S("get", 1), S("record_get", 0, 0), S("record_get", 0, "a"))
scenario(new(DATA_OF["void"]), S("get", 0), S("set", 1, MASKED), S("filled"), S("set", 1, b"zz"), S("fill_value"))

# --- shapes and dtypes ---------------------------------------------------------

CUBE = np.arange(12).reshape(2, 1, 6)
for a in (CUBE, GRID, DATA_OF["fortran"], INTS, np.array(3), records(NESTED), GRID[:, ::-2]):
    mask = (np.arange(a.size) % 3 == 0).reshape(a.shape)
    for hard, m in ((False, mask), (True, mask), (False, NOMASK)):
        steps = [new(a, mask=m, hard_mask=hard, fill_value=None), S("fill_value")]
        for op, args in (
            ("T", ()), ("mT", ()), ("transpose", (None,)), ("transpose", ((1, 0),)), ("transpose", ((0, 2, 1),)),
            ("swapaxes", (0, -1)), ("swapaxes", (0, 3)), ("squeeze", ()), ("squeeze", (1,)), ("squeeze", (0,)),
            ("flatten", ()), ("flatten", ("F",)), ("ravel", ()), ("ravel", ("F",)), ("ravel", ("K",)),
            ("ravel", ("A",)), ("copy", ()), ("copy", ("F",)), ("copy", ("K",)), ("repeat", (2, None)),
            ("repeat", (2, 0)), ("repeat", ([1, 0], 0)), ("diagonal", ()), ("diagonal", (1,)),
            ("diagonal", (0, -1, 0)), ("reshape", (-1,)), ("reshape", ((3, 2),)), ("reshape", ((2, -1),)),
            ("reshape", ((7,),)), ("resize", ((3,),)), ("compressed", ()), ("view", ()),
            ("count", ()), ("count", (0,)), ("count", (-1,)), ("count", (1,)), ("count", ((0, 1),)), ("count", ((0, 0),)),
            ("count", ((),)),
        ):  # fmt: skip
            if op == "count" and args and a.ndim == 0 and type(args[0]) is tuple:
                continue
            steps.append(S(op, *args, to="y"))
        steps += [S("reshape", (3, 2), order=o, to="y") for o in "CFA"]
        steps += [S("reshape", (3, 2), copy=c, to="y") for c in (True, False)]
        steps += [S("count", axis=ax, keepdims=k) for ax in (None, 0, -1) for k in (True, False)]
        for s in steps[2:]:
            scenario(*steps[:2], s)
scenario(new(GRID, mask=GRID_MASK), S("set_shape", (3, 2)), S("set_shape", 6), S("set_shape", (4,)), S("set_shape", (1, -1)))
scenario(new(GRID), S("set_shape", (3, 2)), S("set_shape", -1))
scenario(new(DATA_OF["fortran"], mask=GRID_MASK), S("set_shape", (3, 2)), S("set_shape", 6))
for d in ("f4", "i8", "u8", "f4,f4", "c16", "S8", ">f8", "V8", "i4,i4", "2f4"):
    for a, m in ((GRID, GRID_MASK), (GRID, NOMASK), (records(np.dtype("i4,i4")), [1, 0, 1]), (DATA_OF["fortran"], GRID_MASK)):
        scenario(new(a, mask=m, fill_value=1), S("view", dtype=np.dtype(d), to="y"), S("set_dtype", np.dtype(d)))
for d in ("f4", "i4", ">i2", "?", "S2", "U5", "f4,f4", "c8"):
    for a in (INTS, GRID, DATA_OF["fortran"], np.array(["1", "2"]), records(AB)):
        for kw in ({}, {"copy": False}, {"order": "F"}, {"casting": "safe"}):
            if a.dtype.names and "," not in d:
                continue
            scenario(
                new(a, mask=(np.arange(a.size) % 2).reshape(a.shape), fill_value=7, hard_mask=True),
                S("astype", np.dtype(d), to="y", **kw),
                S("fill_value", on="y"),
            )
scenario(new(np.array(["a", "b"]), fill_value="zz"), S("fill_value"), new(np.array(["1", "2"]), fill_value="zz", to="y"), S("astype", np.dtype("i4"), on="y", to="z"), new(R("y"), dtype=np.dtype("i4"), to="z"))

g.save()
