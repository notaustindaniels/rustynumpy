"""Golden cases for elementwise calls: dtypes, layouts, out=, where=, casting=, order=, errors."""

import itertools

from golden import *  # must come before numpy
import numpy as np

from legacy_resolver import forget

g = Golden("core", "ufunc_calls", duplicates="skip")
rng = g.rng
UFUNCS = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}
NUMBERS = "bBhHiIlLqQefdgFDG"
BIG_ENDIAN = ">i2 >u4 >i8 >f2 >f4 >f8 >c8 >c16".split()
WEAK = [0, 3, -7, 255, 40000, 2**31, 2**40, 2**63, -(2**70), 0.5, -2.0, 1e10, 1e39, 1e300,
        float("inf"), float("nan"), 1.5 - 2j, 1e60j, True]


def call(ufunc, args, name="", **kwargs):
    chars = [getattr(a, "dtype", np.dtype(type(a))).char for a in args]
    if "g" in chars and ("F" in chars or "D" in chars):
        return  # `complex128` in the port, where long doubles are doubles
    mutates = ("out",) if kwargs.get("out") is not None else ()
    try:
        g.case(ufunc, UFUNCS[ufunc], *args, mutates=mutates, **kwargs)
    except Unencodable as e:
        if "longdouble" not in str(e):
            raise


def values(dtype, shape):
    """Small numbers, so that the products of complex numbers are exact."""
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return rng.integers(0, 2, shape).astype(dt)
    low = 0 if dt.kind == "u" else -9
    a = np.asarray(rng.integers(low, 10, shape)).astype(dt)
    if dt.kind == "c":
        a = a + 1j * np.asarray(rng.integers(-9, 10, shape)) / 4
    elif dt.kind == "f":
        a = a / dt.type(4)
    return np.asarray(a).astype(dt)


def small_buffer(ufunc, *args, **kwargs):
    old = np.setbufsize(16)
    try:
        return ufunc(*args, **kwargs)
    finally:
        np.setbufsize(old)


# --- signature= ------------------------------------------------------------------------
#
# This comes first, and wrong signatures before others: NumPy finds the loop of an earlier
# call with the same dtypes in its cache and then raises another error.

D = np.dtype
SIGNATURES = [
    (D("i"), None, D("d")), (D("f"), D("d"), None), (D("d"), D("d"), D("f")),
    (D("d"), None, None), (None, D("d"), None), (D("i"), D("i"), D("i")), (None, None, D("F")),
    (None, None, None),
    (D("?"), D("?"), D("?")), (D("O"), None, None), (D("d"),), (None,), (D("d"), D("d")),
    (D("d"), D("d"), D("d"), D("d")), (D(">f8"), None, None),
    "dd->d", "ii->i", "ff->f", "di->d", "d", "dd", "dd->dd", "zz->z", "??->?", "ll->l", "dd-<d",
]
for signature in SIGNATURES:
    for a, b in ["ii", "dd", "fd"]:
        call("add", (values(a, 3), values(b, 3)), signature=signature)
        call("multiply", (values(a, 3), 2), signature=signature, casting="unsafe")
    call("add", (1, 2.5), signature=signature)

# --- dtypes ---------------------------------------------------------------------

DTYPES = list("?" + NUMBERS) + BIG_ENDIAN
for a, b in itertools.product(DTYPES, repeat=2):
    ops = ["add"] if ">" in a + b or "q" in (a + b).lower() else UFUNCS
    for op in ops:
        call(op, (values(a, 5), values(b, 5)))
    call("add", (values(a, (2, 3)), values(b, ())))

for dtype in list("?" + NUMBERS) + [">i4", ">f4"]:
    for weak in WEAK:
        call("add", (values(dtype, 3), weak))
        call("multiply", (weak, values(dtype, ())))
        if dtype in "bBiLefdD":
            call("subtract", (values(dtype, (2, 1)), weak))
for a, b in itertools.product(WEAK, repeat=2):
    call("add", (a, b))

# Special values; the errors that additions and products raise.
for dtype in "bBhHiIlLqQefdg":
    v = special(dtype)
    for op in UFUNCS:
        call(op, (v[:, None], v[None, :])) if len(v) < 12 else call(op, (v, v[::-1]))

# --- casting=, dtype=, signature= -------------------------------------------------

CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]
for casting in CASTINGS + ["same_value"]:
    for a, b in ["ii", "id", "di", "ff", "fd", "Dd", "lq", "?i", "BI", "Ll"]:
        call("add", (values(a, 4), values(b, 4)), casting=casting)
        call("add", (values(a, 4), values(b, 4)), casting=casting, dtype=np.dtype("f"))
    for a in [">i4", ">f8"]:
        call("add", (values(a, 4), values(a, 4)), casting=casting)
        call("multiply", (values(a, 4), 3), casting=casting)
    for dtype, weak in [("f", 1.5), ("f", 2), ("i", 3), ("i", 2.5), ("d", 1j), ("l", 4), ("d", 5)]:
        call("add", (values(dtype, 3), weak), casting=casting)
    call("add", (1, 1.5), casting=casting)

for dtype in ["b", "e", "d", "q", "D", ">f8", ">i4", "U3", "M8[s]"]:
    for a, b in ["ii", "fd", "dD", "??"]:
        for casting in ["same_kind", "unsafe"]:
            call("add", (values(a, 3), values(b, 3)), dtype=np.dtype(dtype), casting=casting)
    call("multiply", (3, 2.5), dtype=np.dtype(dtype))
    call("multiply", (3, 200), dtype=np.dtype(dtype))

# --- shapes and layouts -------------------------------------------------------------

SHAPES = [
    ((), ()), ((0,), (0,)), ((1,), (0,)), ((0,), ()), ((3, 0), (3, 1)), ((4,), (1,)), ((1,), (4,)),
    ((3, 1), (1, 4)), ((2, 3, 4), (4,)), ((2, 3, 4), (3, 1)), ((2, 1, 4), (3, 1)), ((1, 1), (1,)),
    ((5, 1), (5, 1)), ((1, 5), (1, 5)), ((3,), (4,)), ((2, 3), (3, 2)), ((2, 3), (2,)),
    ((2, 1, 3, 1), (4, 1, 5)), ((0, 2), (3,)), ((2, 0), (0,)),
]
for s, t in SHAPES:
    for op, a, b in [("add", "d", "d"), ("multiply", "i", "f"), ("subtract", ">f4", "h")]:
        call(op, (values(a, s), values(b, t)))
for shape in [(4,), (3, 4), (2, 3, 4)]:
    for a, b in ["dd", "if", "hh"]:
        left = list(layouts(values(a, shape)))
        right = list(layouts(values(b, shape)))
        for x, y in itertools.product(left, right):
            if len(shape) < 3 or rng.random() < 0.3:
                call("add", (x, y))

# Every order for operands of all kinds.
base = values("d", (3, 4, 2))
views = [base, base.T.copy().T, base.transpose(1, 0, 2).copy().transpose(1, 0, 2), base[::-1],
         base[:, ::-1, ::-1], np.broadcast_to(base[:1], (3, 4, 2))]
for order in "CFAK":
    for x, y in itertools.product(views, repeat=2):
        call("add", (x, y), order=order)
    for x in views:
        call("add", (x, values("i", (4, 1))), order=order)
        call("multiply", (x.astype("f4"), 2), order=order)
    call("add", (values("d", 3), 1), order=order)
    call("add", (values("d", (1, 3)), 1), order=order)
    call("add", (values("d", (0, 3)), 1), order=order)

# --- out= ---------------------------------------------------------------------------


def output(dtype, shape, order="C"):
    a = np.empty(shape, dtype, order=order)
    a[...] = 77 if np.dtype(dtype).kind != "b" else True
    return a


for a, b, o in ["ddd", "iid", "ddf", "ddi", "fff", "iib", "iiB", "ii?", "DDd", "ddD", "ee>", "ddg",
                "llq"]:
    o = ">f8" if o == ">" else o
    for casting in ["same_kind", "unsafe"]:
        for shape in [(), (3,), (2, 3)]:
            call("add", (values(a, shape), values(b, shape)), out=output(o, shape), casting=casting)
    call("add", (values(a, 3), 1), out=output(o, 3))
for shape in [(3,), (4,), (1, 4), (3, 4), (2, 3, 4), (3, 1), (1,), (), (4, 3)]:
    call("add", (values("d", (3, 4)), values("d", 4)), out=output("d", shape))
    call("add", (values("d", (3, 1)), values("i", 4)), out=output("d", shape))
    call("add", (values("d", ()), 2), out=output("d", shape))
    call("add", (values("d", ()), 2), out=output("f", shape))
for dtype in "dfi":
    for out in layouts(output(dtype, (3, 4))):
        for x in [values("d", (3, 4)), values("i", (3, 4)), values("d", (3, 4), ).T.copy().T]:
            call("multiply", (x, values("d", 4)), out=out, casting="unsafe")
read_only = output("d", 3)
read_only.flags.writeable = False
call("add", (1, 2), out=read_only)
for out in [(None,), (output("d", 3),), (output("d", 3), None)]:
    mutates = ("out",) if out[0] is not None else ()
    g.case("add", np.add, values("d", 3), 1, out=out, mutates=mutates)

# --- where= ---------------------------------------------------------------------------

MASKS = [np.array(True), np.array(False), np.array([True, False, True, True]),
         np.array([[True], [False], [True]]), rng.integers(0, 2, (3, 4)).astype(bool),
         rng.integers(0, 2, (4, 3)).astype(bool).T, np.zeros((3, 4), bool), np.ones((3, 4), bool)]
for mask in MASKS:
    for a, b in ["dd", "if", "hh"]:
        x, y = values(a, (3, 4)), values(b, 4)
        for o in "dfb":
            call("add", (x, y), where=mask, out=output(o, (3, 4)), casting="unsafe")
            call("add", (x, y), where=mask, out=output(o, (3, 4), "F"), casting="unsafe")
        call("add", (x, y), where=mask, out=output("d", (2, 3, 4)))
        call("add", (x.T, y[:3]), where=mask, out=output("d", (4, 3)))
        call("add", (x[0], 1), where=mask, out=output("d", 4))
        call("add", (x, 1), where=mask, out=output("d", 4))
    call("multiply", (values("d", ()), 3), where=mask, out=output("d", (3, 4)))
    call("multiply", (values(">f8", ()), 3), where=mask, out=output("d", (3, 4)))
for mask in [np.array([1, 0, 1]), np.array([1.0, 0, 1]), np.array([True, False])]:
    call("add", (values("d", 3), 1), where=mask, out=output("d", 3))

# --- chunks ------------------------------------------------------------------------------

for n in [15, 16, 17, 40]:
    for x in [values("i", n), values(">f4", n), values("h", (n, 3)), values("f", (3, n)).T]:
        with np.errstate():
            g.case("add small buffer", lambda *a, **k: small_buffer(np.add, *a, **k),
                   x, values("d", x.shape))
            g.case("add small buffer", lambda *a, **k: small_buffer(np.add, *a, **k),
                   x, values("d", x.shape[-1]), out=output("f", x.shape), mutates=("out",),
                   where=rng.integers(0, 3, x.shape) > 0)

# --- numbers out of range, and errors of the casts before a loop -------------------------

for dtype in NUMBERS:
    for weak in [2**64, 2**127, 2**128 - 1, 2**200, 2**1024, -(10**400)]:
        call("add", (values(dtype, 2), weak))
        if dtype != "G":  # named in the error
            call("add", (values(dtype, 2), weak), dtype=np.dtype("f"))
for dtype in "efFdD":
    for weak in [65519.0, 65520.0, 3.4028235e38, 3.4028236e38, -1e300, 1e300 + 1e300j, 1e-50]:
        call("add", (values(dtype, 2), weak))
TEXT = ["U3", "S2"]
OTHER = TEXT + ["V4", "M8[s]", "i,f"]
for a, b in itertools.product(OTHER + ["d"], repeat=2):
    if a != b or a not in TEXT + ["d"]:
        call("add", (np.zeros(2, a), np.zeros(2, b)))
        if not ({a, b} & set(TEXT) and "M8[s]" in (a, b)):
            call("multiply", (np.zeros(2, a), np.zeros(2, b)))
for a in OTHER:
    if a not in TEXT:
        call("multiply", (np.zeros(2, a), 3))
    call("multiply", (2.5, np.zeros(2, a)))
    # The error would name another casting rule if a call with other fields had succeeded.
    forget(np.multiply)
    call("multiply", (np.zeros(2, a), values("d", 3)), dtype=np.dtype("d"))
for n, bad in [(3, 0), (3, 2), (40, 5), (40, 20), (40, 39)]:
    for text in ["U2", "S2"]:
        v = np.array(["1"] * n, text)
        v[bad] = "x"
        for op in ["add", "multiply"]:
            g.case(op + " small buffer", lambda *a, op=op, **k: small_buffer(UFUNCS[op], *a, **k),
                   v, 2.0, dtype=np.dtype("d"), casting="unsafe", out=output("d", n),
                   mutates=("out",))
    v = np.ones(n)
    v[bad] = 1e300
    call("add", (v, v), dtype=np.dtype("f"))
    v[bad] = np.nan
    call("add", (v, v), dtype=np.dtype("l"), casting="unsafe")
    call("add", (v, 1), out=output("i", n), casting="unsafe")
# --- many axes -----------------------------------------------------------------------------

call("add", (np.zeros((1,) * 64), np.zeros(2)))
call("add", (np.zeros((1,) * 64), 1), dtype=np.dtype("i"), casting="unsafe")

g.save()
