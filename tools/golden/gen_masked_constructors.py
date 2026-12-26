"""Functions that mask what meets a condition: `masked_where`, `masked_equal`, `fix_invalid`, ..."""

import warnings

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, T, run
from numpy import ma
from random_index import pick, relayout, values

g = golden.Golden("ma", "masked_constructors", duplicates="skip")
objects = golden.Golden("ma", "masked_constructors_objects", duplicates="skip")
times = golden.Golden("ma", "masked_constructors_times", duplicates="skip")
texts = golden.Golden("ma", "masked_constructors_texts", duplicates="skip")
AB = np.dtype([("a", "i4"), ("b", "f8")])
VALUES = ["masked_greater", "masked_greater_equal", "masked_less", "masked_less_equal", "masked_equal", "masked_not_equal"]


def scenario(*steps, to=g):
    to.case("scenario", run, *steps)


def new(data, *args, to="x", **kwargs):
    return S("new", data, *args, to=to, on=None, **kwargs)


def f(op, *args, to="r", **kwargs):
    return S(op, *args, to=to, on=None, **kwargs)


FLOATS = np.array([1.5, 2.0, np.nan, -np.inf, 3.0])
INTS = np.array([1, 2, 3, 4, 2])
X = new(FLOATS, mask=[0, 1, 0, 0, 0], fill_value=9)
Y = new(INTS, mask=[1, 0, 0, 0, 0], to="y")
N = new(INTS, to="n")
ONE = [new(3.5, mask=True, to="one"), new(3.5, to="zero"), new(3.5, mask=False, to="false")]
RECORDS = np.array([(1, 2.5), (0, 0), (3, 4)], AB)
REC = new(RECORDS, mask=[(1, 0), (0, 0), (0, 1)], to="rec")
# `masked_inside` and `masked_outside` make an array remember its default fill value. The functions
# of the port get a copy, so that only the result does.
REMEMBER = [S("fill_value", on=name) for name in ("x", "y", "one", "false", "rec")]
ALL = [X, Y, N, *ONE, REC, *REMEMBER]


def is_text(v):
    return not isinstance(v, dict | tuple) and np.asarray(v).dtype.kind in "SU"


def each(op, *calls):
    """Calls with these registers, a few per case."""
    # Texts are compared by functions that come later than those for numbers.
    compared = [op != "masked_where" and is_text(c[0][0]) and any(map(is_text, c[0][1:])) for c in calls]
    for flag, to in ((False, g), (True, texts)):
        some = [f(op, *args, **kwargs) for (args, kwargs), text in zip(calls, compared) if text is flag]
        for i in range(0, len(some), 5):
            scenario(*ALL, *some[i : i + 5], to=to)


def same(x, y):
    """Do both stand for the same register?"""
    return isinstance(x, dict) and x == y


def unmasked(x):
    """Is this a register without a mask? With `copy=False`, NumPy gives it one, for which the port
    has `mask_where`."""
    return same(x, R("n")) or same(x, R("zero"))


def call(*args, **kwargs):
    return args, kwargs


INPUTS = [R("x"), R("y"), R("n"), R("one"), R("zero"), R("false"), R("rec"), MASKED, 3, 2.0, np.float32(2), [1, 2, 3, 4, 2],
          [1.5, np.nan], ["a", "b"], "a", np.array(2), np.array([[1, 2, 3]]), [], L(1, MASKED, 2), RECORDS, INTS.astype("u1"),
          FLOATS.reshape(5, 1), np.array([b"a", b"c"]), (1, 2), True, 1j, np.array([1 + 1j, 2]), np.array([True, False])]  # fmt: skip

# --- masked_where --------------------------------------------------------------

CONDITIONS = [True, False, NOMASK, MASKED, None, "a", 0, 2.5, [1, 0, 1, 0, 0], [0] * 5, [1, 0], [[1, 0, 1]], [], R("x"), R("y"),
              MASK("x"), R("one"), np.array(True), np.bool(False), [(1, 0), (0, 0), (0, 1)], MASK("rec"), DATA("rec"), R("rec"),
              np.array([[1, 0, 1, 0, 1]], bool).T, L(1, 0, MASKED, 0, 0)]  # fmt: skip
each("masked_where", *(call(c, x) for x in INPUTS[:14] + [RECORDS] for c in CONDITIONS))
each("masked_where", *(call([1, 0, 1, 0, 0], x, copy=c) for x in INPUTS for c in (True, False) if not unmasked(x)))
each("masked_where", *(call(False, x, copy=False) for x in INPUTS if not unmasked(x)))
for hard in (False, True):
    for mask in ([1, 0, 0], NOMASK):
        for condition in ([0, 1, 0], [0, 0, 0], True, NOMASK, [1, 0]):
            scenario(
                new([1, 2, 3], mask=mask, hard_mask=hard, fill_value=5),
                S("view", to="y"),
                S("mask_where", condition),
                S("set", 0, 7),
                S("get", slice(1, 3), to="z"),
                S("mask_where", [1, 0], on="z"),
                S("mask_where", True, on="y"),
            )
            if mask is not NOMASK:
                scenario(
                    new([1, 2, 3], mask=mask, hard_mask=hard),
                    f("masked_where", condition, R("x"), copy=False),
                    S("set", 1, 9, on="r"),
                    S("set_mask", True, on="r"),
                    f("masked_where", condition, R("x")),
                    S("set", 1, 8, on="r"),
                )
scenario(new(RECORDS), S("mask_where", [1, 0, 0]), S("mask_where", MASK("x")), S("mask_where", True))
scenario(new(RECORDS, mask=True), f("masked_where", MASK("x"), RECORDS), f("masked_where", [0, 1, 0], RECORDS))
F = np.asfortranarray(np.arange(6.0).reshape(2, 3))
scenario(new(F, mask=F > 4), f("masked_where", F == 1, R("x")), f("masked_where", F == 1, F), f("masked_where", F == 1, R("x"), copy=False))
scenario(new(F[:, ::-2], mask=F[:, ::-2] > 4), f("masked_where", True, R("x")), f("masked_where", F[:, ::-2] == 0, F[:, ::-2]))

# --- comparisons -----------------------------------------------------------------

LIMITS = [2, 2.0, MASKED, [1, 2, 3, 4, 2], R("y"), R("x"), "a", 1j, 300, -1, np.nan, True, np.int8(2), [[1], [2]], b"a", R("one"), R("zero"), [], L(1, MASKED)]
for op in VALUES:
    few = LIMITS if op in ("masked_greater", "masked_equal") else LIMITS[:7]
    each(op, *(call(x, v) for x in INPUTS for v in few))
    each(op, *(call(x, 2, copy=False) for x in INPUTS if not unmasked(x)))
scenario(new(INTS, mask=[0, 0, 0, 0, 1]), f("masked_equal", R("x"), 2, copy=False), S("fill_value"), S("set_fill_value", 4, on="r"), S("fill_value"))

# --- intervals --------------------------------------------------------------------

PAIRS = [(1, 3), (3, 1), (2, 2), (2.5, -np.inf), (np.nan, 2), (2, np.nan), (MASKED, 2), (2, MASKED), (MASKED, MASKED), ("a", 2), (2, "a"),
         ("a", "b"), ("b", "a"), (1j, 2), (2, 1j), ([1], [2]), ([3], [2]), ([1, 2], [1, 3]), ([1, 2, 3, 4, 5], [2, 2, 2, 2, 2]), ([1], 2),
         (np.array([1]), 2), (np.array([1, 2]), 2), (-1, 300), (300, -1), (R("one"), 2), (2, R("zero")), (np.float32(1), 2), (True, 2),
         (b"a", b"b"), (b"a", "b"), (np.array(3), np.array(1)), (2**70, 1), (None, 1)]  # fmt: skip
for op in ("masked_inside", "masked_outside"):
    each(op, *(call(x, *v) for x in INPUTS for v in (PAIRS if same(x, R("x")) or same(x, R("y")) or x is INPUTS[8] else PAIRS[:4])))
    each(op, *(call(x, 1, 2, copy=False) for x in INPUTS if not unmasked(x)))
    each(op, call(["a", "c", "e"], "b", "d"), call(np.array(["a", "c"]), "c", "b"), call(np.array([b"a", b"c"]), b"c", b"b"))

# --- masked_object, masked_values ----------------------------------------------------

for op in ("masked_object", "masked_values"):
    options = [{}, {"shrink": False}, {"copy": False}, {"copy": False, "shrink": False}]
    few = [2, 2.0, 7, MASKED, 300, "a", [1, 2, 3, 4, 2], np.int8(2), np.nan]
    each(op, *(call(x, v) for x in INPUTS for v in few))
    each(op, *(call(x, v, **o) for x in INPUTS for v in (2, 7) for o in options))
CLOSE = np.array([1.0, 1.1, 2.0, 1.1 + 1e-9, 1.1 + 1e-4, 3.0, np.inf])
for d in ("f8", "f4", "f2", "c16"):
    each("masked_values", *(call(CLOSE.astype(d), v) for v in (1.1, 2.1, 1.1001, np.inf, 0)))
    each("masked_values", *(call(CLOSE.astype(d), 1.1, **{k: v}) for k in ("rtol", "atol") for v in (0, 0.1, 1, 1e-3)))
# Masked values. NumPy compares what is left below their masks.
V = new([1.1, 0.0, 2.0, np.nan, 5.0, 3.0, 1.0], mask=[1, 1, 0, 1, 1, 0, 0], fill_value=1, to="v")
W = new([1.1], mask=[1], fill_value=1, to="w")
for d in ("f8", "i4", "f4"):
    x = np.array([1.1, 0.0, 2.0, 0.0, 6.0, 3.0, 2.0]).astype(d)
    for v in ("v", "w"):
        for o in ({}, {"atol": 1.5}, {"rtol": 0.5}, {"shrink": False}):
            scenario(V, W, S("set_fill_value", 1, on="v"), f("masked_values", x, R(v), **o), f("masked_object", x, R(v)))
            scenario(V, W, f("masked_values", x[0], R("w"), **o), f("masked_values", R("v"), x, **o), f("masked_equal", x, R(v)))
each("masked_values", call([1, 2, 3], 2.5, rtol=1), call([1.0, 2], 2, rtol=0, atol=2.0), call(FLOATS, -np.inf, copy=False))
scenario(new(CLOSE), f("masked_values", R("x"), 2.0, copy=False), S("set", 0, 8, on="r"), S("mask_where", True))
scenario(new([1, 2, 3], mask=[1, 0, 0]), f("masked_values", R("x"), 5), f("masked_object", R("x"), 2, copy=False), S("set", 0, 8, on="r"))
# After test_masked_where_oddities and test_masked_where_shape_constraint.
scenario(f("masked_where", np.ones((3, 3, 3), bool), np.ones((3, 3, 3))), f("masked_equal", np.arange(10), 1), f("masked_equal", [1, 2, 3], 3), S("set_fill_value", 4, on="r"))

# --- masked_invalid, fix_invalid ------------------------------------------------------

NOT_A_TIME = np.array(["2001-01-01", "NaT"], "M8[D]")
MORE = [np.array([np.nan, 1], ">f4"), np.array([1, complex(np.nan, 1), complex(0, np.inf)]), np.array(np.nan), np.array([], "f8"), np.nan,
        [[1, np.inf], [2, 3]], L(MASKED, np.nan, 1.0), F, np.array([np.nan, 1], "f2")]  # fmt: skip
for op in ("masked_invalid", "fix_invalid"):
    each(op, *(call(x, **o) for x in INPUTS + MORE for o in ({}, {"copy": False}) if not unmasked(x) or not o))
for op in ("masked_invalid", "fix_invalid"):
    scenario(f(op, NOT_A_TIME), f(op, NOT_A_TIME, copy=False), S("fill_value", on="r"), to=times)
MASKS = [True, False, None, MASKED, [1, 0, 0, 0, 0], [0] * 5, MASK("x"), R("x"), [1, 0]]
each("fix_invalid", *(call(x, mask=m, copy=c) for x in (FLOATS, R("x"), INTS, R("y")) for m in MASKS for c in (True, False)))
FILLS = [0, 7.5, MASKED, "a", "3", [7], [7, 8], [7, 8, 9], None, np.array([1.5, 2]), 1j, R("one"), np.float32(2)]
each("fix_invalid", *(call(x, fill_value=v) for x in (FLOATS, R("x"), INTS) for v in FILLS))
scenario(new(FLOATS, mask=[1, 0, 0, 0, 0]), f("fix_invalid", R("x"), copy=False), S("set", 0, 8, on="r"), f("masked_invalid", R("x"), copy=False))
scenario(new([(1, 2)], dtype=AB), f("fix_invalid", R("x")), f("masked_invalid", R("x")))
# After test_masked_invalid_error, test_masked_invalid_pandas, test_masked_invalid_full_mask and test_fix_invalid.
a = np.arange(5, dtype=float)
a[1] = np.inf
scenario(f("masked_invalid", a.astype("S")), f("masked_invalid", R("r")), new([1, 2, 3], to="a"), f("masked_invalid", R("a")), S("full_mask", on="r"))

# --- random ------------------------------------------------------------------------------

rng = g.rng
OPS = [*VALUES, "masked_inside", "masked_outside", "masked_object", "masked_values", "masked_invalid", "fix_invalid", "masked_where", "mask_where"]
for _ in range(500):
    dtype = np.dtype(pick(rng, ["i4", "f8", "f8", "?", "u1", ">i2", "f4", "S1", "U1", "f2", "u8"]))
    shape = pick(rng, [(), (3,), (4,), (2, 3), (3, 1), (2, 1, 3), (0,), (1,)])

    def array(shape=shape, dtype=dtype):
        a = np.array(values(dtype, shape, int(rng.integers(0, 50))))
        if dtype.kind == "f" and a.size and rng.integers(0, 3) == 0:
            a[(0,) * a.ndim] = pick(rng, [np.nan, np.inf])
        return relayout(rng, a)

    def mask(shape=shape):
        return pick(rng, [NOMASK, rng.random(shape) < 0.4])

    def limit():
        text = pick(rng, ["a", "", "0"])
        plain = text.encode() if dtype.kind == "S" else text if dtype.kind == "U" else pick(rng, [0, 1, 5, 2.5, -1, True])
        return pick(rng, [plain, plain, plain, MASKED, R("y"), array(pick(rng, [shape, ()]))])

    steps = [
        new(array(), mask=mask(), hard_mask=bool(rng.integers(0, 4) == 0)),
        new(array(), mask=mask(), to="y", fill_value=pick(rng, [None, "1" if dtype.kind in "SU" else 1])),
    ]
    regs = "xy"
    for _ in range(4):
        op, name, to = pick(rng, OPS), pick(rng, regs), pick(rng, "xyz")
        x = pick(rng, [R(name), R(name), DATA(name), array()])
        condition = pick(rng, [rng.random(shape) < 0.5, True, False, R(name), MASK("x"), array()])
        kwargs = {"shrink": False} if op in ("masked_object", "masked_values") and rng.integers(0, 2) else {}
        if op == "mask_where":
            steps.append(S(op, condition, on=name))
        elif op == "masked_where":
            steps.append(f(op, condition, x, to=to))
        elif op in ("masked_invalid", "fix_invalid"):
            steps.append(f(op, x, to=to, copy=not same(x, R(name)) or bool(rng.integers(0, 2)) if op == "fix_invalid" else True))
        elif op in ("masked_inside", "masked_outside"):
            steps.append(S("fill_value", on=name))
            steps.append(f(op, x, limit(), limit(), to=to, **kwargs))
        else:
            steps.append(f(op, x, limit(), to=to, **kwargs))
        regs += to
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario(*steps, to=texts if dtype.kind in "SU" else g)

# --- objects ---------------------------------------------------------------------------------

EGGS = np.array(["green_eggs", "ham", None, 3, 2.5], object)
for x in (EGGS, EGGS[:2], R("x"), R("y")):
    for v in ("green_eggs", None, 3, MASKED, "spam", 2.5):
        for op in ("masked_object", "masked_equal", "masked_not_equal", "masked_values", "masked_greater"):
            remember = [S("fill_value")] if op == "masked_values" and v is None else []
            scenario(new(EGGS, mask=[0, 1, 0, 0, 0]), new(EGGS[3:], to="y"), *remember, f(op, x, v), f(op, x, v, copy=False) if not same(x, R("y")) else S("fill_value"), to=objects)
scenario(new([1.5, 2]), *(f(op, R("x"), None) for op in VALUES), to=objects)
scenario(new([1.5, 2]), *(f(op, R("x"), None, 1) for op in ("masked_inside", "masked_outside")), to=objects)
scenario(f("masked_invalid", EGGS), f("fix_invalid", EGGS), f("masked_where", EGGS, EGGS), f("masked_inside", EGGS[3:], 2, 2.7), to=objects)

# --- masked elements as fill values of fields ------------------------------------------------

MASKED_FIVE = R("five")
for d in ("f8", "f4", "i4", "u1", "c16", "S3", "U5", "?", "m8[s]", "M8[s]", "O"):
    a = np.zeros(1, f"i4,{d}")
    for v in ((3, MASKED), L(3, MASKED), (3, MASKED_FIVE), (3, R("two")), (R("two"), R("pair"))):
        fill = [S("fill_value")] if d == "O" else [S("fill_value"), S("set", 0, v, on="x")]
        scenario(new(5, mask=True, to="five"), new(2.0, to="two"), new([1, 2], mask=[1, 0], to="pair"), new(a, fill_value=v), *fill, to=objects if d == "O" else times if "8[" in d else g)

g.save()
objects.save()
texts.save()
times.save()
