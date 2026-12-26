"""Functions and operators of masked arrays: scenarios written by hand, many of them after
numpy/ma/tests/test_core.py, test_old_ma.py and test_arrayobject.py."""

import re

import golden
import ma_operations  # noqa: F401
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, T, run

UNARY = "exp conjugate sin cos arctan arcsinh sinh cosh tanh absolute fabs negative floor ceil".split()
UNARY += "logical_not around sqrt log log2 log10 tan arcsin arccos arccosh arctanh angle abs".split()
BINARY = "add subtract multiply arctan2 equal not_equal less_equal greater_equal less greater".split()
BINARY += "logical_and logical_or logical_xor bitwise_and bitwise_or bitwise_xor hypot".split()
BINARY += "divide true_divide floor_divide remainder fmod mod maximum minimum power".split()
TOPIC = None


def topic(name):
    global TOPIC
    if TOPIC:
        TOPIC.save()
    TOPIC = golden.Golden("ma", name, duplicates="skip")


# Steps with these need loops for strings, which are in a file of their own.
TEXT_STEPS = "allequal allclose sum prod product mean var std anom anomalies cumsum cumprod".split()
TEXT_STEPS = re.compile(r"(np|b|r|i)\.|[fm]\.(%s)($|\.)" % "|".join(UNARY + BINARY + TEXT_STEPS))
TEXT_TOPIC = golden.Golden("ma", "ma_text", duplicates="skip")


def has_text(dtype):
    if dtype.names:
        return any(has_text(dtype[name]) for name in dtype.names)
    return dtype.kind in "SU"


def is_text(v):
    if isinstance(v, (tuple, list)):
        return any(map(is_text, v))
    return isinstance(v, str) or isinstance(v, np.ndarray) and has_text(v.dtype)


def scenario(*steps):
    text = any(is_text(s[3]) for s in steps) and any(TEXT_STEPS.match(s[0]) for s in steps)
    (TEXT_TOPIC if text else TOPIC).case("scenario", run, *steps)


def new(data, to="x", **kwargs):
    return S("new", data, to=to, on=None, **kwargs)


def F(name, *args, to=None, **kwargs):
    return S(name, *args, on=None, to=to, **kwargs)


GRID = np.array([[3.0, 2, 1], [6, 5, 4]])
GRID_MASK = np.array([[0, 1, 0], [0, 0, 0]], bool)
COLUMN_MASK = np.array([[0, 1, 1], [0, 1, 0]], bool)
X = dict(mask=GRID_MASK, fill_value=9)
FLOATS = np.array([1.5, -2.0, 0.0, np.inf, np.nan, -0.0, 0.25, -np.inf])
FLOATS_MASK = np.arange(8) % 3 == 1
INTS = np.array([5, -3, 0, 7, 2])
INTS_MASK = np.array([0, 1, 0, 0, 1], bool)
COMPLEX = np.array([1 + 2j, -1j, 0, 3 - 4j])
COMPLEX_MASK = np.array([0, 1, 0, 0], bool)
AB = np.array([(1, 2.5), (3, 4.5), (1, 2.5)], "i4,f8")
AB_MASK = np.array([(0, 1), (0, 0), (1, 1)], "?,?")

# The arrays that most functions are applied to.
ARRAYS = [
    (GRID, X),
    (GRID, dict(X, hard_mask=True, mask=COLUMN_MASK)),
    (GRID, dict(fill_value=9)),
    (GRID, dict(mask=np.zeros((2, 3), bool))),
    (np.asfortranarray(GRID), X),
    (GRID, dict(mask=True)),
    (INTS, dict(mask=INTS_MASK, fill_value=-1)),
    (INTS, {}),
    (INTS.astype("i1"), dict(mask=INTS_MASK)),
    (INTS.astype("u2"), dict(mask=INTS_MASK)),
    (GRID.astype("f4"), dict(mask=COLUMN_MASK)),
    (GRID.astype("f2"), dict(mask=COLUMN_MASK, fill_value=2)),
    (GRID.astype("f2"), dict(fill_value=2, hard_mask=True)),
    (FLOATS, dict(mask=FLOATS_MASK)),
    (FLOATS, {}),
    (COMPLEX, dict(mask=COMPLEX_MASK, fill_value=1 + 1j)),
    (COMPLEX, dict(hard_mask=True)),
    (np.array([True, False, True]), dict(mask=np.array([0, 0, 1], bool))),
    (np.array([True, False, True]), {}),
    (np.array(3.0), dict(mask=False)),
    (np.array(3.0), dict(mask=True, fill_value=4)),
    (np.array(3), {}),
    (np.zeros((0, 3)), {}),
    (np.zeros((0, 3)), dict(mask=np.zeros((0, 3), bool))),
    (np.arange(8.0).reshape(2, 2, 2), dict(mask=np.arange(8).reshape(2, 2, 2) % 3 == 0)),
]
TEXT = (np.array(["b", "a", "c"]), dict(mask=np.array([0, 1, 0], bool)))
RECORDS = (AB, dict(mask=AB_MASK))


def out(shape, dtype="f8", plain=False, **kwargs):
    data = np.zeros(shape, dtype)
    if plain:
        return data
    return new(data, to="o", **kwargs)


def with_outs(base, op, *args, shape, dtypes=("f8",), **kwargs):
    """The step with every kind of array for the result."""
    for dtype in dtypes:
        scenario(base, S(op, *args, out=np.zeros(shape, dtype), **kwargs))
        for mask in (NOMASK, False, True):
            scenario(
                base,
                out(shape, dtype, mask=mask, fill_value=7),
                S(op, *args, out=R("o"), **kwargs),
            )
        scenario(
            base, out(shape, dtype, mask=False, hard_mask=True), S(op, *args, out=R("o"), **kwargs)
        )


# --- elementwise functions ------------------------------------------------------

topic("ma_ufuncs")

# reduce, accumulate and outer. This comes first: which error NumPy raises for the comparisons
# depends on the calls before.
for name in BINARY[:-9] + ["maximum", "minimum"]:
    f = f"f.{name}."
    for data, kwargs in ARRAYS + [TEXT, RECORDS]:
        x = new(data, **kwargs)
        scenario(x, F(f + "reduce", R("x")))
        for axis in (0, 1, None, -1, 5):
            scenario(x, F(f + "reduce", R("x"), axis))
        if name not in ("maximum", "minimum"):
            scenario(x, F(f + "reduce", R("x"), dtype=np.dtype("f4")), F(f + "accumulate", R("x")))
            scenario(x, F(f + "accumulate", R("x"), 1), F(f + "accumulate", R("x"), None))
    x = new(GRID, **X)
    for a, b in [(R("x"), [1, 2]), ([1, 2], R("x")), ([1, 2], [3, 4]), (1, MASKED), (MASKED, 1), (1, 2), (R("x"), 2)]:
        scenario(x, F(f + "outer", a, b))
    scenario(new(INTS, mask=INTS_MASK), F(f + "outer", R("x"), INTS), F(f + "outer", R("x"), R("x")))
    scenario(new(INTS), F(f + "outer", R("x"), INTS), F(f + "outer", R("x"), R("x")), F(f + "outer", 2, R("x")))
    scenario(F(f + "reduce", MASKED), F(f + "reduce", 3), F(f + "reduce", [1, 2]), F(f + "reduce", [[1, 2], [0, 4]]))
    if name not in ("maximum", "minimum"):
        scenario(F(f + "accumulate", MASKED), F(f + "accumulate", [1, 2]))
for name in ("alltrue", "sometrue"):
    for data, kwargs in ARRAYS + [TEXT]:
        scenario(new(data, **kwargs), F("f." + name, R("x")), F("f." + name, R("x"), axis=None), F("f." + name, R("x"), 1))

UNIT = np.array([0.5, -0.5, 1.0, -1.0, 2.0, 0.0, -3.0, 1e-300])
UNIT_MASK = np.array([0, 0, 0, 0, 0, 0, 1, 1], bool)
for name in UNARY:
    f = "f." + name
    for data, kwargs in [
        (UNIT, dict(mask=UNIT_MASK, fill_value=5)),
        (UNIT, {}),
        (FLOATS, dict(mask=FLOATS_MASK, hard_mask=True)),
        (INTS, dict(mask=INTS_MASK, fill_value=5)),
        (GRID.astype("f4"), dict(mask=COLUMN_MASK)),
        (COMPLEX, dict(mask=COMPLEX_MASK)),
        (np.array([True, False]), dict(mask=np.array([0, 1], bool))),
        (np.array(0.5), dict(mask=False)),
        (np.array(0.5), dict(mask=True)),
        (np.array(-2.0), {}),
        TEXT,
        (np.zeros((0, 2)), {}),
    ]:
        scenario(new(data, **kwargs), F(f, R("x"), to="y"), F(f, DATA("x")))
    scenario(F(f, MASKED), F(f, 1), F(f, -2.0), F(f, [1.0, 4.0]), F(f, L(1.0, MASKED)), F(f, np.float32(2)))
    if name in ("angle", "around"):
        continue
    x = new(UNIT, mask=UNIT_MASK, fill_value=5)
    for dtype in ("f8", "f4", "i8"):
        scenario(x, F(f, R("x"), out=np.zeros(8, dtype)), F(f, DATA("x"), out=np.ones(8, dtype)))
        scenario(x, out(8, dtype, mask=True), F(f, R("x"), out=R("o")), F(f, DATA("x"), out=R("o")))
        scenario(x, out(8, dtype), F(f, R("x"), out=R("o")), F(f, DATA("x"), out=R("o")))
    scenario(F(f, -0.5, out=np.zeros(())), F(f, MASKED, out=np.zeros(())))
    # Outside of the domain, NumPy fails to negate `masked`.
    scenario(out((), mask=False), F(f, 1.0 if name == "arccosh" else 0.5, out=R("o")))
    scenario(x, F(f, R("x"), where=np.arange(8) % 2 == 0, out=np.ones(8)), F(f, R("x"), dtype=np.dtype("f4")))
scenario(new(COMPLEX, mask=COMPLEX_MASK), F("f.angle", R("x"), True), F("f.angle", R("x"), deg=False))
scenario(F("f.angle", 1j, True), F("f.angle", [1.0, -1.0], True), F("f.angle", np.array([1j], "c8"), True))

OPERANDS = [
    2,
    0,
    -1.5,
    MASKED,
    np.float32(2),
    [1, 0, 2],
    np.array([[1.0], [0.0]]),
    L(1, MASKED, 0),
    R("x"),
    R("y"),
    R("z"),
    1j,
    True,
]
for name in BINARY:
    f = "f." + name
    y = new(np.array([2.0, 0.0, 3.0]), to="y", mask=np.array([0, 0, 1], bool), fill_value=4)
    z = new(np.array(2.0), to="z", mask=True, hard_mask=True)
    for data, kwargs in ARRAYS[:7] + [ARRAYS[10], (GRID.astype("i4"), X)]:
        if data.ndim == 1:
            continue
        x = new(data, **kwargs)
        for v in OPERANDS:
            scenario(x, y, z, F(f, R("x"), v, to="a"))
            scenario(x, y, z, F(f, v, R("x"), to="a"))
    ints = new(INTS, mask=INTS_MASK, fill_value=8)
    for v in (2, 0, MASKED, R("x"), INTS[::-1].copy(), np.uint8(3), 1.5, -1):
        scenario(ints, F(f, R("x"), v), F(f, v, R("x")))
        scenario(new(INTS), F(f, R("x"), v), F(f, v, R("x")))
    floats = new(FLOATS, mask=FLOATS_MASK)
    for v in (2.0, 0.0, FLOATS[::-1].copy(), 1e-320, 1e300, MASKED):
        scenario(floats, F(f, R("x"), v), F(f, v, R("x")))
    scenario(F(f, 1, 2), F(f, 1, 0), F(f, 1.0, MASKED), F(f, MASKED, 1), F(f, [1, 2], [2, 0]), F(f, "a", "b"))
    scenario(new(TEXT[0], **TEXT[1]), F(f, R("x"), "a"), F(f, R("x"), R("x")))
    scenario(new(RECORDS[0], **RECORDS[1]), F(f, R("x"), R("x")))
    scenario(new(np.array(3.0)), F(f, R("x"), 2), F(f, R("x"), [1, 2]), F(f, [1, 2], R("x")))
    scenario(new(np.array(3.0), mask=True), F(f, R("x"), 2), F(f, R("x"), [1, 2]), F(f, [1, 2], R("x")))
    scenario(new(GRID, **X), F(f, R("x"), [1, 2]))
    scenario(new(np.ones((0, 2))), F(f, R("x"), 2))
    if name in ("maximum", "minimum", "power"):
        continue
    x = new(GRID, **X)
    v = [2, 0, 1]
    for dtype in ("f8", "f4", "i8", "?"):
        scenario(x, F(f, R("x"), v, out=np.ones((2, 3), dtype)), F(f, DATA("x"), v, out=np.ones((2, 3), dtype)))
        for mask in (NOMASK, True):
            o = out((2, 3), dtype, mask=mask, fill_value=1, hard_mask=True)
            scenario(x, o, F(f, R("x"), v, out=R("o")))
            scenario(x, o, F(f, DATA("x"), v, out=R("o")))
            scenario(x, y, o, F(f, DATA("x"), R("y"), out=R("o")))
    scenario(F(f, 1, 2, out=np.zeros(())), F(f, 1, MASKED, out=np.zeros(())), F(f, 1, 0, out=np.zeros(())))
    scenario(out(()), F(f, 1, 2, out=R("o")), F(f, 4, 3, out=R("o")))
    scenario(x, F(f, R("x"), 2, where=np.array([True, False, True]), out=np.ones((2, 3))))
    scenario(x, F(f, R("x"), 2, dtype=np.dtype("f4")), F(f, R("x"), 2, casting="no"), F(f, R("x"), 2, order="F"))

# the ufuncs of NumPy
NP = "add subtract multiply divide floor_divide remainder fmod power arctan2 hypot maximum minimum equal less logical_or bitwise_and".split()
for name in NP:
    f = "np." + name
    for v in (2, 0, 1.5, MASKED, R("y"), R("x"), [1, 0, 2], np.float32(2)):
        y = new(np.array([2.0, 0.0, 3.0]), to="y", mask=np.array([0, 0, 1], bool), fill_value=4)
        for data, kwargs in [ARRAYS[0], ARRAYS[2], ARRAYS[5], (GRID.astype("i4"), X), (GRID.astype("f4"), {})]:
            scenario(new(data, **kwargs), y, F(f, R("x"), v, to="a"), F(f, v, R("x"), to="a"))
    x = new(GRID, **X)
    scenario(x, F(f, R("x"), 2, out=np.zeros((2, 3))))
    scenario(x, out((2, 3), mask=True, fill_value=3), F(f, R("x"), 2, out=R("o")), F(f, GRID, 2, out=R("o")))
    scenario(x, out((2, 3), "i4"), F(f, R("x"), [2, 0, 1], out=R("o"), casting="unsafe"))
    scenario(x, F(f, R("x"), 2, dtype=np.dtype("f4")), F(f, R("x"), 2, where=np.array([True, False, True]), out=np.zeros((2, 3))))
    scenario(new(np.array(3.0)), F(f, R("x"), 2), F(f, R("x"), 0), F(f, R("x"), MASKED))
    scenario(new(np.array(3.0), mask=True), F(f, R("x"), 2), F(f, 2, R("x")))
NP = "sqrt log tan arcsin arccosh arctanh absolute negative positive floor sign square isnan isfinite signbit conjugate invert logical_not modf frexp divmod".split()
for name in NP:
    f = "np." + name
    args = (2,) if name == "divmod" else ()
    for data, kwargs in ARRAYS + [TEXT]:
        if name not in ("log", "tan", "arcsin", "arccosh", "arctanh", "sqrt") or data.dtype.kind != "c":
            scenario(new(data, **kwargs), F(f, R("x"), *args))
    if name not in ("modf", "frexp", "divmod"):
        scenario(new(GRID, **X), out((2, 3), mask=False, fill_value=3), F(f, R("x"), out=R("o"), casting="unsafe"))
        scenario(new(GRID, **X), F(f, R("x"), out=np.zeros((2, 3)), casting="unsafe"))
scenario(new(GRID, **X), F("np.add", R("x"), 1, out=np.zeros((2, 2))), F("np.modf", R("x"), 1, 1, 1))

# --- operators ---------------------------------------------------------------

topic("ma_operators")

OPERATORS = "add sub mul truediv floordiv mod pow and or xor lshift rshift matmul".split()
COMPARISONS = "eq ne lt le gt ge".split()
KINDS = [
    ARRAYS[0],
    ARRAYS[1],
    ARRAYS[2],
    ARRAYS[4],
    ARRAYS[5],
    (GRID.astype("i4"), X),
    (GRID.astype("i4"), {}),
    (GRID.astype("f4"), dict(mask=COLUMN_MASK, hard_mask=True)),
    (GRID > 3, dict(mask=GRID_MASK)),
]
for name in OPERATORS + COMPARISONS:
    y = new(np.array([2, 0, 3]), to="y", mask=np.array([0, 0, 1], bool), fill_value=4)
    z = new(np.array(2), to="z", mask=True)
    for data, kwargs in KINDS:
        x = new(data, **kwargs)
        for v in (2, 0, 1.5, MASKED, [1, 0, 2], R("x"), R("y"), R("z"), np.float32(2), np.array([[3], [6]]), L(MASKED, 1, 0)):
            sides = ["b"] if name in COMPARISONS or v is MASKED else ["b", "r"]
            if isinstance(v, dict) and "list" in v and name in ("mod", "and", "or", "xor", "lshift", "rshift"):
                continue  # NumPy converts the list more often, with a warning each time
            for side in sides:
                scenario(x, y, z, S(f"{side}.{name}", v, to="a"))
    scenario(new(INTS, mask=INTS_MASK), S("b." + name, 2), S("b." + name, INTS[::-1].copy()), S("b." + name, True))
    scenario(new(FLOATS, mask=FLOATS_MASK), S("b." + name, 2.0), S("b." + name, FLOATS[::-1].copy()))
    scenario(new(COMPLEX, mask=COMPLEX_MASK, fill_value=1), S("b." + name, 2), S("b." + name, R("x")), S("b." + name, 1j))
    scenario(new(COMPLEX, hard_mask=True), S("b." + name, 2), S("b." + name, R("x")))
    scenario(new(TEXT[0], **TEXT[1]), S("b." + name, "a"), S("b." + name, R("x")), S("b." + name, 1))
    scenario(new(TEXT[0]), S("b." + name, "a"), S("b." + name, R("x")), S("b." + name, 1), S("b." + name, MASKED))
    scenario(new(GRID, **X), S("b." + name, [1, 2]))
    for mask in (NOMASK, False, True):
        x = new(np.array(3), mask=mask, fill_value=6)
        for v in (3, 1.5, MASKED, [3, 4], np.array(3), R("x")):
            scenario(x, S("b." + name, v))
    scenario(new(np.zeros((0, 3))), S("b." + name, 1), S("b." + name, R("x")))
for name in ("neg", "pos", "abs", "invert"):
    for data, kwargs in ARRAYS + [TEXT]:
        scenario(new(data, **kwargs), S("b." + name, to="y"))

for name in OPERATORS[:-1]:
    y = new(np.array([2, 0, 3]), to="y", mask=np.array([0, 0, 1], bool), fill_value=4)
    z = new(np.array(2), to="z", mask=True)
    for data, kwargs in KINDS + [(GRID, dict(mask=False)), (np.asfortranarray(GRID), {})]:
        x = new(data, **kwargs)
        for v in (2, 0, 1.5, -1, MASKED, [1, 0, 2], R("x"), R("y"), R("z"), np.float32(2), np.array([[3], [6]])):
            if name == "pow" and isinstance(v, int) and v < 0 and data.dtype.kind == "i":
                continue  # an error, but some elements are whatever was in a buffer
            scenario(x, y, z, S("i." + name, v), S("i." + name, v))
    scenario(new(INTS, mask=INTS_MASK), S("i." + name, 2), S("i." + name, INTS[::-1].copy()), S("i." + name, True))
    scenario(new(FLOATS, mask=FLOATS_MASK, fill_value=3), S("i." + name, 2.0), S("i." + name, FLOATS[::-1].copy()))
    scenario(new(FLOATS), S("i." + name, FLOATS[::-1].copy()), S("i." + name, 0.5))
    scenario(new(COMPLEX, mask=COMPLEX_MASK), S("i." + name, 2), S("i." + name, 1j), S("i." + name, R("x")))
    scenario(new(TEXT[0], **TEXT[1]), S("i." + name, "ab"), S("i." + name, R("x")), S("i." + name, 1))
    for mask in (NOMASK, False, True):
        x = new(np.array(3), mask=mask, fill_value=6)
        for v in (3, 0, 1.5, MASKED, R("x"), [1]):
            scenario(x, S("i." + name, v))
    # A shared mask changes for everybody, a view too.
    x = new(np.arange(6), mask=np.arange(6) % 3 == 0)
    scenario(x, S("get", slice(1, 5), to="y"), S("i." + name, L(1, 2, MASKED, 3), on="y"), S("i." + name, 2, on="y"))
    scenario(new(np.arange(4)), S("get", slice(1, 3), to="y"), S("i." + name, L(1, MASKED), on="y"))
    scenario(new(GRID, **X), S("i." + name, [1, 2]), S("i." + name, np.ones((2, 2, 3))))

nested = np.dtype([("a", "i4"), ("b", [("c", "f4"), ("d", "S2")])])
records = np.array([(1, (2.5, b"x")), (3, (4.5, b"y"))], nested)
for op in COMPARISONS:
    x = new(AB, mask=AB_MASK)
    for v in (R("x"), AB, AB[0:1], np.array((1, 2.5), "i4,f8"), 1, MASKED, "a", [1, 2, 3], L(1, 2)):
        scenario(x, S("b." + op, v))
        scenario(new(AB), S("b." + op, v))
        scenario(new(AB[1:2].reshape(()), mask=True), S("b." + op, v))
    scenario(x, new(AB, to="y", mask=[(1, 0), (0, 0), (0, 1)]), S("b." + op, R("y")), S("b." + op, R("x"), on="y"))
    scenario(x, S("get", slice(0, 1), to="y"), S("b." + op, R("y")), S("b." + op, R("x"), on="y"))
    scenario(new(records, mask=[(0, (1, 0)), (1, (1, 1))]), S("b." + op, R("x")), S("b." + op, records))
    scenario(new(AB), S("b." + op, records), S("b." + op, AB.astype("i8,f4")))

for data, kwargs in ARRAYS + [TEXT, RECORDS]:
    x = new(data, **kwargs)
    for name in ("real", "imag", "conjugate", "iscontiguous", "__float__", "__int__"):
        if not (data.dtype.names and name == "conjugate"):
            scenario(x, S("m." + name, to="y"))
for v in (np.array([2.75]), np.array([[-3]]), np.array(2 + 1j), np.array("12"), np.array(["1.5"]), np.array([True]), np.array(np.nan), np.array(np.inf), np.array(2**63, "u8")):
    for mask in (NOMASK, False, True):
        scenario(new(v, mask=mask), S("m.__float__"))
        if v.dtype.kind != "u":  # the result in Rust is an i64
            scenario(new(v, mask=mask), S("m.__int__"))
scenario(new(COMPLEX, mask=COMPLEX_MASK), S("m.real", to="y"), S("write_data", 0, 9.0, on="y"), S("m.imag", to="z"), S("write_data", 0, 8.0, on="z"))

# --- reductions ----------------------------------------------------------------

topic("ma_reductions")

NAMES = "sum prod product mean var std anom anomalies min max ptp all any argmin argmax cumsum cumprod".split()
KEEPDIMS = "sum prod mean var std min max ptp all any argmin argmax".split()
OUTS = "sum prod mean var std min max ptp all any argmin argmax cumsum cumprod".split()
for name in NAMES:
    m, f = "m." + name, "f." + name
    if name in ("product", "anomalies"):
        m = "m.prod" if name == "product" else "m.anom"
    for data, kwargs in ARRAYS + [TEXT, RECORDS]:
        x = new(data, **kwargs)
        for axis in (None, 0, 1, -1, 5):
            scenario(x, S(m, axis=axis, to="y"), S("fill_value"))
            if name in KEEPDIMS:
                scenario(x, S(m, axis=axis, keepdims=True, to="y"))
        if name not in ("argmin", "argmax", "cumsum", "cumprod"):
            for axis in ((0, 1), (), (0, 0), (-1,)):
                scenario(x, S(m, axis=axis, to="y"))
        scenario(x, F(f, R("x")), F(f, DATA("x")), F(f, DATA("x"), 0))
    scenario(F(f, MASKED), F(f, [1, 2, 4]), F(f, 3), F(f, L(1, MASKED, 3)), F(f, [[1.5, 2], [3, 4]], 1))
    if name in ("sum", "prod", "mean", "var", "std", "anom", "cumsum", "cumprod"):
        for dtype in ("f4", "f8", "i4", "c16", "?", "f2"):
            for data, kwargs in ARRAYS[:3] + ARRAYS[6:8] + ARRAYS[10:13] + ARRAYS[15:18]:
                scenario(new(data, **kwargs), S(m, axis=0, dtype=np.dtype(dtype)), S(m, dtype=np.dtype(dtype)))
    if name in OUTS:
        integer = name in ("argmin", "argmax", "all", "any")
        dtypes = ["i8", "?"] if integer else ["f8", "i8", "f4"]
        for data, kwargs in ARRAYS[:4] + ARRAYS[5:6] + [(GRID.astype("i4"), X)]:
            x = new(data, **kwargs)
            shape = (2, 3) if name.startswith("cum") else (3,)
            with_outs(x, m, axis=0, shape=shape, dtypes=dtypes)
            if name.startswith("cum"):
                with_outs(x, m, shape=(6,), dtypes=dtypes[:1])
            else:
                with_outs(x, m, shape=(), dtypes=dtypes)
        scenario(new(GRID, **X), S(m, axis=0, out=np.zeros(2, dtypes[0])))
        scenario(new(GRID, **X), out(2, dtypes[0]), S(m, axis=0, out=R("o")))
        for mask in (True, False):
            # NumPy crashes if it accumulates into an array without dimensions.
            shape = (1,) if name.startswith("cum") else ()
            with_outs(new(np.array(3.0), mask=mask), m, shape=shape, dtypes=dtypes)
for name in ("min", "max", "ptp", "argmin", "argmax"):
    for fill in (0, 100, -100, None, np.nan):
        for data, kwargs in ARRAYS[:3] + ARRAYS[6:9] + ARRAYS[13:14]:
            scenario(new(data, **kwargs), S("m." + name, fill_value=fill), S("m." + name, axis=0, fill_value=fill, to="y"))
for name in ("var", "std"):
    m = "m." + name
    for data, kwargs in ARRAYS + [(np.array([1e200, -1e200]), {}), (np.array([1e200, -1e200]), dict(mask=False))]:
        x = new(data, **kwargs)
        for ddof in (1, 2, 5, 0.5):
            scenario(x, S(m, axis=0, ddof=ddof), S(m, ddof=ddof), S(m, axis=0, ddof=ddof, keepdims=True))
    for data, kwargs in ARRAYS[:4]:
        x = new(data, **kwargs)
        scenario(x, S(m, axis=0, ddof=np.array([0, 1, 2])), S(m, ddof=np.array(1)))
        mean = S("m.mean", axis=0, keepdims=True, to="y")
        scenario(x, mean, S(m, axis=0, mean=R("y")), S(m, axis=0, mean=2.5), S(m, axis=0, mean=MASKED))
        scenario(x, mean, S(m, axis=0, mean=R("y"), ddof=1, keepdims=True))
        for ddof in (1, 2):
            with_outs(x, m, axis=0, ddof=ddof, shape=(3,), dtypes=["f8", "i8", "f4"])
            with_outs(x, m, ddof=2 + ddof, shape=(), dtypes=["f8", "i8"])
        scenario(x, S(m, ddof=9, out=np.zeros(())))
        scenario(x, out((), mask=False), S(m, ddof=9, out=R("o")))
for name in ("trace",):
    cube = (np.arange(24.0).reshape(2, 3, 4), dict(mask=np.arange(24).reshape(2, 3, 4) % 5 == 0, fill_value=3))
    for data, kwargs in ARRAYS[:6] + [cube, (cube[0], {}), (cube[0].astype("i4"), cube[1]), (COMPLEX.reshape(2, 2), {}), (INTS, {})]:
        x = new(data, **kwargs)
        scenario(x, S("m.trace", to="y"), S("m.trace", 1), S("m.trace", -1), S("m.trace", 0, 1, 0), S("m.trace", dtype=np.dtype("i4")))
        scenario(x, S("m.trace", dtype=np.dtype("f4"), to="y"), F("f.trace", R("x"), 1), S("m.trace", 5), S("m.trace", 0, 0, 0))
        if data.ndim == 2 and data.dtype == float:
            with_outs(x, "m.trace", shape=(), dtypes=["f8", "i8", "f4"])
            with_outs(x, "m.trace", dtype=np.dtype("i4"), shape=(), dtypes=["f8", "i8"])
        if data.ndim == 3:
            with_outs(x, "m.trace", 0, 0, 1, shape=(4,), dtypes=["f8", "i8"])
    scenario(F("f.trace", [[1, 2], [3, 4]]), F("f.trace", MASKED))
decimals = np.array([[1.25, 2.675, -3.45], [15.5, 25.5, 1234.5678]])
for data, kwargs in ARRAYS + [(decimals, X), (decimals, {}), (decimals.astype("f4"), X), (decimals * (1 + 1j), X), ((decimals * 100).astype("i4"), X), TEXT, RECORDS]:
    x = new(data, **kwargs)
    for n in (0, 1, -1, 2):
        scenario(x, S("m.round", n, to="y"), F("f.round", R("x"), n, to="z"), F("f.around", R("x"), n))
    scenario(x, F("f.round", DATA("x"), 1), F("f.around", DATA("x"), 1), F("f.round_", R("x")))
    if data.ndim == 2:
        for op in ("m.round", "f.round"):
            args = () if op == "m.round" else (R("x"),)
            for n in (0, 1, -1):
                with_outs(x, op, *args, n, shape=(2, 3), dtypes=["f8", "i4", "f4"] if n >= 0 else ["f8"])
        for n in (0, 1):
            with_outs(x, "f.around", R("x"), n, shape=(2, 3), dtypes=["f8", "c16"])
        scenario(x, S("m.round", 1, out=np.zeros((3, 2))), S("m.round", 1, out=np.zeros(5)))
        scenario(x, out((3, 2)), S("m.round", 1, out=R("o")), out(5), S("m.round", 1, out=R("o")))
scenario(F("f.round", 2.5), F("f.round", [1.234, 5.678], 1), F("f.round", MASKED), F("f.around", 2.5), F("f.around", MASKED), F("f.round_", 1.5))
for name in ("amax", "amin"):
    f = "f." + name
    for data, kwargs in ARRAYS:
        x = new(data, **kwargs)
        scenario(x, F(f, R("x")), F(f, R("x"), 0, to="y"), F(f, DATA("x")), F(f, DATA("x"), 0, keepdims=True))
        scenario(x, F(f, R("x"), 0, initial=2), F(f, DATA("x"), 0, initial=2))
    x = new(GRID, **X)
    scenario(x, F(f, R("x"), where=GRID > 2), F(f, DATA("x"), where=GRID > 2, initial=-1), F(f, DATA("x"), where=GRID > 2))
    with_outs(x, f, R("x"), 0, shape=(3,), dtypes=["f8", "i8"])
    with_outs(x, f, DATA("x"), 0, shape=(3,), dtypes=["f8"])
    scenario(F(f, MASKED), F(f, [1, 2]), F(f, 3))
for data, kwargs in ARRAYS + [TEXT]:
    x = new(data, **kwargs)
    scenario(x, F("f.count", R("x")), F("f.count", R("x"), 0), F("f.count", DATA("x"), 0), S("m.nonzero"), F("f.nonzero", R("x")))
TOPIC.case("scenario", run, F("f.count", MASKED), F("f.count", [1, 2]), F("f.nonzero", [[1, 0], [0, 2]]), F("f.nonzero", MASKED))

# --- functions ---------------------------------------------------------------

topic("ma_functions")

SORTED = ARRAYS + [
    TEXT,
    RECORDS,
    (np.array([3, 1, 2, 1, 3, 2]), dict(mask=[0, 1, 0, 0, 0, 1])),
    (np.array([3, 2**63 - 1, 2, 1]), dict(mask=[0, 0, 0, 1])),
    (np.array([np.nan, 1, np.inf, 0]), dict(mask=[0, 0, 0, 1])),
    (np.array([np.nan, 1, np.inf, 0]), {}),
]
for data, kwargs in SORTED:
    x = new(data, **kwargs)
    for axis in (-1, 0, None, 1, 7):
        scenario(x, S("m.sort", axis=axis), S("m.argsort", axis=axis))
        scenario(x, F("f.sort", R("x"), axis, to="y"), F("f.argsort", R("x"), axis), F("f.sort", DATA("x"), axis))
    scenario(x, S("m.argsort"), F("f.argsort", R("x")), F("f.argsort", DATA("x")), S("m.sort"))
    for options in (
        dict(endwith=False),
        dict(fill_value=2),
        dict(kind="stable"),
        dict(kind="heapsort", endwith=False),
        dict(stable=True),
        dict(descending=True),
        dict(stable=False, descending=False),
        dict(kind="stable", stable=False),
    ):
        scenario(x, S("m.argsort", axis=-1, **options), S("m.sort", **options))
        scenario(x, F("f.sort", R("x"), **options), F("f.argsort", R("x"), axis=-1, **options))
        scenario(x, F("f.sort", DATA("x"), **options), F("f.argsort", DATA("x"), axis=-1, **options))
    scenario(x, S("harden"), S("m.sort"), S("soften"), S("m.sort", endwith=False))
    if data.ndim == 1 and data.size > 2:
        scenario(x, S("m.argpartition", 1, to="y"), S("m.partition", 1), S("m.argpartition", [0, 2]), S("m.partition", 9))
scenario(new(GRID, **X), S("m.partition", 1), S("m.partition", 1, 0), S("m.argpartition", 1, 0), S("m.partition", 2, None), S("m.argpartition", 2, None))
scenario(new(AB, mask=AB_MASK), S("m.sort", order="f1"), S("m.argsort", axis=0, order=["f1", "f0"]), S("m.partition", 1, order="f1"))
scenario(new(np.arange(6)[::-1].copy(), mask=[0, 1, 0, 0, 1, 0]), S("get", slice(1, 5), to="y"), S("m.sort", on="y"))
scenario(F("f.sort", [2, 1]), F("f.sort", MASKED), F("f.argsort", MASKED), F("f.sort", L(3, MASKED, 1)), F("f.argsort", [[2, 1], [0, 3]]), F("f.sort", 3))

BIG = (np.arange(12.0).reshape(3, 4), dict(mask=np.arange(12).reshape(3, 4) % 5 == 1, fill_value=3, hard_mask=True))
for data, kwargs in ARRAYS + [TEXT, RECORDS, BIG]:
    x = new(data, **kwargs)
    for indices in (0, [0, 1], np.array([[1, 0]]), -1, L(0, MASKED), 9, MASKED, []):
        for axis in (None, 0):
            scenario(x, S("m.take", indices, axis, to="y"), F("f.take", R("x"), indices, axis, to="z"))
    scenario(x, S("m.take", 7, mode="wrap"), S("m.take", [7, -9], mode="clip"), F("f.take", DATA("x"), [0]))
    for condition in ([1, 0], [True, True, False], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1], True, MASKED):
        scenario(x, S("m.compress", condition, to="y"), S("m.compress", condition, 0, to="z"), F("f.compress", condition, R("x"), -1))
    scenario(x, F("f.compress", [1, 0], DATA("x")), F("f.compressed", R("x")), F("f.compressed", DATA("x")))
x = new(GRID, **X)
for base in (x, new(GRID)):
    with_outs(base, "m.take", [0, 1, 5], shape=(3,), dtypes=["f8", "i8"])
    with_outs(base, "m.take", 1, shape=(), dtypes=["f8"])
    with_outs(base, "m.take", 0, shape=(), dtypes=["f8"])
    with_outs(base, "m.compress", [0, 1], 0, shape=(1, 3), dtypes=["f8", "i8"])
i = new(np.array([0, 1, 1]), to="i", mask=[0, 0, 1])
for base in (x, new(GRID)):
    scenario(base, i, S("m.take", R("i"), to="y"), S("m.take", R("i"), 0, to="z"))

for kwargs in ({}, dict(mask=INTS_MASK), dict(mask=INTS_MASK, hard_mask=True), dict(hard_mask=True), dict(mask=True)):
    x = new(INTS, **kwargs)
    for at in ([0, 1], 1, [4, 0, 1], np.array([1, 4]), -1, 9, np.array([[0, 1]]), [], [0, 0]):
        for v in ([7, 8], 7, MASKED, L(7, MASKED), np.array([7, 8]), np.array(9), R("v"), R("w"), 7.5, [], np.array([1.5, 2])):
            v1 = new(np.array([70, 80]), to="v", mask=[0, 1])
            w1 = new(np.array([70, 80]), to="w")
            scenario(x, v1, w1, S("m.put", at, v))
    scenario(x, S("m.put", [9, -7], [1, 2], mode="wrap"), F("f.put", R("x"), [9, -7], 5, mode="clip"), F("f.put", R("x"), 0, MASKED))
for kwargs in ({}, X, dict(X, hard_mask=True), dict(hard_mask=True), dict(mask=True)):
    x = new(GRID, **kwargs)
    scenario(x, S("m.put", [0, 1, 5], [7, 8, 9]), S("m.put", 1, MASKED))
    v1 = new(np.arange(6.0).reshape(2, 3) * 10, to="v", mask=[[1, 0, 0], [0, 1, 1]])
    for where in (GRID > 2, [1, 0, 1], True, np.array([[1], [0]]), MASK("v"), [1, 0]):
        for v in (5, R("v"), DATA("v"), MASKED, [1, 2, 3], [1, 2], 1j):
            scenario(x, v1, F("f.putmask", R("x"), where, v))
scenario(new(INTS), F("f.putmask", R("x"), INTS > 1, 1.5), F("f.putmask", R("x"), INTS > 1, "a"))
scenario(new(AB, mask=AB_MASK), new(AB[::-1].copy(), to="y", mask=AB_MASK), F("f.putmask", R("x"), [1, 0, 1], R("y")))
scenario(new(AB), new(AB[::-1].copy(), to="y", mask=AB_MASK), F("f.putmask", R("x"), [1, 0, 1], R("y")))

for data, kwargs in ARRAYS + [TEXT, RECORDS]:
    x = new(data, **kwargs)
    y = new(data[::-1].copy() if data.ndim else data, to="y", mask=True)
    c = new(np.resize([1, 0, 1, 1], data.shape), to="c", mask=np.resize([0, 0, 1], data.shape).astype(bool))
    for condition in (R("c"), DATA("c"), True, MASKED, MASK("c")):
        for a, b in [(R("x"), R("y")), (R("x"), MASKED), (MASKED, R("x")), (R("x"), 1), (DATA("x"), R("x"))]:
            scenario(x, y, c, F("f.where", condition, a, b, to="z"))
    scenario(x, F("f.where", R("x")), F("f.where", DATA("x")))
scenario(F("f.where", [1, 0], 1, 2), F("f.where", 1, 1, 2), F("f.where", True, MASKED, MASKED), F("f.where", [1, 0], [1, 2, 3], 0), F("f.where", [1, 0], MASKED, [1, 2]))
v1 = new(np.array([10, 20, 30]), to="v", mask=[0, 1, 0])
w1 = new(np.array([1.5, 2.5, 3.5]), to="w")
x = new(np.array([0, 1, 2]), mask=[0, 0, 1])
for numbers in (R("x"), [0, 1, 0], [[1], [0]], 1, MASKED, [0, 5, 1]):
    for choices in (L(R("v"), R("w"), 5), [[1, 2, 3], [4, 5, 6], [7, 8, 9]], L(MASKED, R("v"), 1), np.arange(9).reshape(3, 3), T(R("v"), R("v"), R("v")), L(1, 2, 3), 5, []):
        scenario(x, v1, w1, F("f.choose", numbers, choices, to="y"))
        scenario(x, v1, w1, F("f.choose", numbers, choices, mode="wrap"), F("f.choose", numbers, choices, mode="clip"))
with_outs(x, "f.choose", R("x"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]], shape=(3,), dtypes=["i8", "f8"])
scenario(new(np.arange(6.0).reshape(2, 3), mask=GRID_MASK), F("f.choose", [0, 1, 1], R("x"), to="y"))
with_outs(x, "f.choose", 1, [1, 2], shape=(), dtypes=["i8"])

for data, kwargs in ARRAYS + [TEXT, RECORDS]:
    x = new(data, **kwargs)
    y = new(data.copy(), to="y")
    for axis in (0, None, 1, -1, 5):
        scenario(x, y, F("f.concatenate", L(R("x"), R("y")), axis, to="z"), F("f.append", R("x"), R("x"), axis, to="z"))
    scenario(x, y, F("f.append", R("x"), [1, 2], None), F("f.append", DATA("x"), DATA("x"), None), F("f.append", R("y"), MASKED, None))
    for shape in ((4,), (2, 4), 3, (), (0,), (0, 2), (1, 1), -1, (-1, 2)):
        scenario(x, F("f.resize", R("x"), shape, to="z"), F("f.resize", DATA("x"), shape))
    for k in (0, 1, -1, 3):
        scenario(x, F("f.diag", R("x"), k, to="z"), F("f.diag", DATA("x"), k))
    n = data.size
    scenario(x, F("f.reshape", R("x"), (n, 1), to="z"), F("f.reshape", DATA("x"), -1, order="F"), F("f.reshape", R("x"), -1, order="F"), F("f.reshape", R("x"), (2, 5)))
    scenario(x, F("f.transpose", R("x"), to="z"), F("f.transpose", DATA("x")), F("f.transpose", R("x"), (1, 0)), F("f.swapaxes", R("x"), 0, 1), F("f.swapaxes", DATA("x"), 0, -1))
    scenario(x, F("f.expand_dims", R("x"), 0, to="z"), F("f.squeeze", R("z"), to="w"), F("f.squeeze", R("z"), 0, fill_value=2 if data.dtype.kind != "V" else (1, 2), hardmask=True))
    scenario(x, F("f.expand_dims", R("x"), (0, -1), to="z"), F("f.squeeze", R("z"), axis=0), F("f.expand_dims", R("x"), 7), F("f.squeeze", R("x"), 0), F("f.expand_dims", DATA("x"), 0))
    scenario(x, F("f.ravel", R("x"), to="z"), F("f.ravel", R("x"), "F"), F("f.ravel", DATA("x")), F("f.repeat", R("x"), 2), F("f.repeat", R("x"), 2, 0), F("f.repeat", DATA("x"), [1, 2], 0))
    scenario(x, F("f.diagonal", R("x"), to="z"), F("f.diagonal", R("x"), 1), F("f.diagonal", DATA("x"), 0, 1, 0))
    scenario(x, F("f.ndim", R("x")), F("f.shape", R("x")), F("f.size", R("x")), F("f.size", R("x"), 0), F("f.size", R("x"), 1), F("f.size", R("x"), (0, 1)))
    if data.dtype.kind not in "UV":
        for n in (0, 1, 2, 4, -1):
            for axis in (-1, 0, 1):
                scenario(x, F("f.diff", R("x"), n, axis, to="z"), F("f.diff", DATA("x"), n, axis))
        scenario(x, F("f.diff", R("x"), prepend=0), F("f.diff", R("x"), append=R("x")), F("f.diff", R("x"), prepend=MASKED, append=5, axis=0), F("f.diff", R("x"), axis=7, prepend=1), F("f.diff", R("x"), prepend=[1, 2]))
    for name in ("zeros_like", "ones_like", "empty_like"):
        f = "f." + name
        if data.dtype.kind == "U" and name == "ones_like":
            continue
        scenario(x, F(f, R("x"), to="y"), S("set_mask", True, on="y"), F(f, DATA("x")), F(f, R("x"), subok=False), F(f, R("x"), shape=(2,)))
        scenario(x, F(f, R("x"), dtype=np.dtype("i2")), F(f, R("x"), order="F"), F(f, R("x"), np.dtype("f4"), "C", shape=(3, 2)))
scenario(F("f.concatenate", L([1, 2], L(3, MASKED))), F("f.concatenate", L(MASKED, [1])), F("f.concatenate", []), F("f.concatenate", [[1], [2.5]]), F("f.concatenate", [[1], ["a"]]))
for name, args in [("reshape", ((2, 1),)), ("transpose", ()), ("expand_dims", (0,)), ("squeeze", ()), ("ravel", ()), ("ndim", ()), ("shape", ()), ("size", ()), ("swapaxes", (0, 0)), ("zeros_like", ()), ("ones_like", ()), ("diff", ()), ("resize", (3,)), ("diag", ()), ("repeat", (2,))]:
    for v in ([1, 2], MASKED, 5, L(1, MASKED), np.float32(2), [[1.5, 2]]):
        if name == "squeeze" and isinstance(v, np.float32):
            continue  # stays a scalar
        scenario(F("f." + name, v, *args, to="y"))

MATRICES = [
    (GRID, X),
    (GRID, {}),
    (GRID, dict(mask=COLUMN_MASK, hard_mask=True)),
    (GRID.astype("i4"), dict(mask=True)),
    (np.array([1.0, 2, 3]), dict(mask=[0, 1, 0])),
    (np.array([1, 2, 3]), {}),
    (np.array(2.0), dict(mask=True)),
    (np.array(2), {}),
    (COMPLEX[:3], dict(mask=COMPLEX_MASK[:3])),
    (np.array([True, False, True]), dict(mask=[1, 0, 0])),
]
for data, kwargs in MATRICES:
    x = new(data, **kwargs)
    for data2, kwargs2 in MATRICES:
        y = new(data2.T.copy(), to="y", **{k: v.T if isinstance(v, np.ndarray) else v for k, v in kwargs2.items()})
        for strict in (False, True):
            scenario(x, y, F("f.dot", R("x"), R("y"), strict=strict, to="z"), S("m.dot", R("y"), strict=strict))
            scenario(x, y, F("f.dot", R("x"), DATA("y"), strict=strict, to="z"), F("f.dot", DATA("x"), R("y"), strict=strict, to="z"))
        scenario(x, y, F("f.inner", R("x"), R("y")), F("f.outer", R("x"), R("y")), F("f.innerproduct", R("x"), R("x")), F("f.outerproduct", R("x"), DATA("x")))
        scenario(x, y, S("b.matmul", R("y"), to="z"))
        for mode in ("valid", "same", "full"):
            if data.ndim <= 1 or data2.ndim <= 1:
                scenario(x, y, F("f.correlate", R("x"), R("y"), mode), F("f.convolve", R("x"), R("y"), mode))
                scenario(x, y, F("f.correlate", R("x"), R("y"), mode, propagate_mask=False), F("f.convolve", R("x"), R("y"), mode, propagate_mask=False))
    for v in ([1, 2, 3], 2, MASKED, L(1, MASKED, 2), [1, 2]):
        for strict in (False, True):
            scenario(x, F("f.dot", R("x"), v, strict=strict), F("f.dot", v, R("x"), strict=strict))
        scenario(x, F("f.inner", R("x"), v), F("f.outer", v, R("x")))
        if data.ndim == 1 and not isinstance(v, dict):
            scenario(x, F("f.correlate", R("x"), v), F("f.convolve", v, R("x")), F("f.convolve", v, R("x"), propagate_mask=False))
x = new(GRID, **X)
for strict in (False, True):
    with_outs(x, "f.dot", R("x"), GRID.T, strict=strict, shape=(2, 2), dtypes=["f8", "i8"])
    with_outs(x, "f.dot", R("x"), [1.0, 2, 3], shape=(2,), dtypes=["f8"])
    with_outs(x, "f.dot", [1.0, 2], [1.0, 2], shape=(), dtypes=["f8"])
    with_outs(x, "m.dot", GRID.T, strict=strict, shape=(3, 2), dtypes=["f8"])
scenario(F("f.correlate", [1, 2, 3], []), F("f.convolve", [], [1.0]), F("f.convolve", [1, 2, 3], [0, 1, 0.5]), F("f.dot", [[1, 2]], [[3], [4]]))

for data in (INTS, INTS.astype("u1"), INTS > 2, INTS + 0.5):
    for kwargs in ({}, dict(mask=INTS_MASK, fill_value=2)):
        x = new(data, **kwargs)
        for name in ("left_shift", "right_shift"):
            for n in (1, [1, 2, 3, 0, 1], R("x"), R("n"), MASKED, np.uint8(2), 70):
                scenario(x, new(np.array([1, 0, 2, 3, 1]), to="n", mask=[1, 0, 0, 0, 1]), F("f." + name, R("x"), n, to="y"), F("f." + name, DATA("x"), n))
scenario(F("f.left_shift", 1, 2), F("f.left_shift", MASKED, 2), F("f.right_shift", [5, 9], 1), F("f.left_shift", 1, MASKED))

CLOSE = [
    (np.array([1.0, 2.0, 3.0]), {}),
    (np.array([1.0, 2.0, 3.0]), dict(mask=[0, 1, 0])),
    (np.array([1.0, 2.0 + 1e-6, 3.0]), dict(mask=[0, 0, 1])),
    (np.array([1.0, np.inf, 3.0]), {}),
    (np.array([1.0, np.inf, 3.0]), dict(mask=[0, 1, 0])),
    (np.array([1.0, -np.inf, 3.0]), {}),
    (np.array([np.nan, 2.0, 3.0]), {}),
    (np.array([1, 2, 3]), {}),
    (np.array([1, 2, 4]), dict(mask=[0, 0, 1])),
    (np.array([1, 2, 3], "f4"), {}),
    (np.array([1, 2, 3], "c8"), {}),
    (np.array([True, False, True]), {}),
    (np.array(1.0), {}),
    (np.array(1.0), dict(mask=True)),
    (np.array([1.0, 2.0]), {}),
    (np.zeros((0,)), {}),
]
for data, kwargs in CLOSE:
    for data2, kwargs2 in CLOSE:
        x, y = new(data, **kwargs), new(data2, to="y", **kwargs2)
        scenario(x, y, F("f.allclose", R("x"), R("y")), F("f.allclose", R("x"), R("y"), masked_equal=False), F("f.allclose", R("x"), R("y"), rtol=0.5, atol=0))
        scenario(x, y, F("f.allequal", R("x"), R("y")), F("f.allequal", R("x"), R("y"), False), F("f.allequal", R("x"), DATA("y")))
    for v in (1, 1.0, MASKED, [1, 2, 3], np.inf, 1.4):
        scenario(new(data, **kwargs), F("f.allclose", R("x"), v), F("f.allequal", v, R("x")), F("f.allclose", v, R("x"), atol=2.0))
scenario(F("f.allequal", MASKED, 1), F("f.allclose", MASKED, 1), F("f.allclose", 1, 1.0000001), F("f.allclose", 1, 2), F("f.allequal", [1, 2], [1, 2]), F("f.allequal", "a", "a"))
scenario(new(TEXT[0], **TEXT[1]), F("f.allequal", R("x"), R("x")), F("f.allequal", R("x"), "a"), F("f.allclose", R("x"), R("x")))

lower, upper = new(np.array([2.0, 3, 0]), to="l", mask=[0, 0, 1]), new(np.array([3, 4, 5]), to="u")
for data, kwargs in ARRAYS:
    x = new(data, **kwargs)
    for low, high in [(1, 3), (None, 2), (2, None), (None, None), (1.5, 2.5), (-1000, 1000), (MASKED, 3), (1, MASKED), (-(2**70), 2**70), (np.array(1), 3)]:
        scenario(x, S("m.clip", low, high, to="y"), F("f.clip", R("x"), low, high, to="z"), F("f.clip", DATA("x"), low, high))
    if data.ndim == 2:
        scenario(x, lower, upper, F("f.clip", R("x"), R("l"), R("u"), to="z"), F("f.clip", DATA("x"), R("l"), R("u")), S("m.clip", R("l")), F("f.clip", R("x"), [1, 2, 3], None))
        for op in ("m.clip", "f.clip"):
            args = () if op == "m.clip" else (R("x"),)
            with_outs(x, op, *args, 2, 4, shape=data.shape, dtypes=["f8", "c16"])
            with_outs(x, op, *args, None, None, shape=data.shape, dtypes=["f8"])
x = new(GRID, **X)
scenario(x, S("m.clip"), S("m.clip", 2), S("m.clip", max=2), S("m.clip", min=2, max=3), S("m.clip", 2, 3, dtype=np.dtype("f4")), S("m.clip", 2, 3, where=np.array([True, False, True]), out=np.zeros((2, 3))))
scenario(x, F("f.clip", R("x")), F("f.clip", R("x"), 2), F("f.clip", R("x"), a_max=2), F("f.clip", R("x"), min=2), F("f.clip", R("x"), 2, 3, min=2), F("f.clip", R("x"), max=2, fill_value=1, hardmask=True))
scenario(F("f.clip", 5, 1, 3), F("f.clip", MASKED, 1, 2), F("f.clip", [1, 5], 2, 3, fill_value=4), F("f.clip", 5, 1, 3, fill_value=4), F("f.clip", 5, 1, 3, hardmask=True), F("f.clip", 5, MASKED, 3), F("f.clip", np.float32(5), 1, 3))

for options in ({}, dict(fill_value=3), dict(hardmask=True), dict(fill_value=2, hardmask=False)):
    for name in ("zeros", "ones", "empty"):
        scenario(F("f." + name, (2,), **options), F("f." + name, (2, 2), np.dtype("i4"), "F", **options), F("f." + name, (), **options))
    scenario(F("f.arange", 3, **options), F("f.arange", 1, 7, 2, **options), F("f.arange", 1.5, 3, **options), F("f.arange", 0, 3, 1, np.dtype("f4"), **options))
    scenario(F("f.identity", 2, **options), F("f.identity", 2, np.dtype("i4"), **options), F("f.indices", (2, 3), **options), F("f.indices", (2,), np.dtype("f4"), **options))
scenario(F("f.zeros", (2,), np.dtype("i4,f8")), F("f.ones", (2,), np.dtype("i4,f8")), F("f.zeros", (2,), np.dtype("i4,f8"), fill_value=(1, 2)), F("f.zeros", 2, fill_value="a"))
scenario(F("f.frombuffer", b"\x01\x02\x03\x04", np.dtype("u1")), F("f.frombuffer", b"\x01\x02\x03\x04", np.dtype(">i2"), 1, 2), F("f.frombuffer", b"abc", np.dtype("i4")), F("f.frombuffer", bytes(16)))
scenario(F("f.fromfunction", (2, 2)), F("f.fromfunction", (2, 3), dtype=np.dtype("i4")), F("f.fromfile", "nothing"))
scenario(F("f.power", 2, 3, 4), F("f.power", [2.0, -2.0], 0.5), F("f.power", 2, -1), F("f.power", -2.0, 0.5))

TOPIC.save()
TEXT_TOPIC.save()
