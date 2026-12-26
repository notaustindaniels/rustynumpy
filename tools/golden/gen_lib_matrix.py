"""Golden cases for np.matrix, asmatrix, bmat and numpy.matlib."""

import itertools
import operator

from golden import *  # must come before numpy
import numpy as np
import numpy.matlib as matlib
from legacy_cases import NUMBERS, OTHERS, SWAPPED, Cases, values

nan, inf = np.nan, np.inf
g = Cases("lib", "matrix", duplicates="skip")
rng = g.rng
ALL = NUMBERS + SWAPPED + OTHERS


def parts(r):
    """Matrices as arrays, with the name of the class."""
    if isinstance(r, np.matrix):
        return "matrix", np.asarray(r)
    if isinstance(r, np.ndarray):
        return "ndarray", r
    if isinstance(r, tuple):
        return tuple(map(parts, r))
    return "scalar", r


def view(a):
    return a.view(np.matrix)


def wrapped(kind, a):
    """An argument that is a matrix if `kind` says so."""
    return view(a) if kind == "m" else a


# --- making matrices ----------------------------------------------------------------------


def make(data, *args, **kwargs):
    m = np.matrix(data, *args, **kwargs)
    return np.asarray(m), str(m), repr(m)


def from_matrix(data, **kwargs):
    return np.asarray(np.matrix(view(data), **kwargs))


def viewed(data):
    return np.asarray(view(data))


g_make = lambda data, *args, **kw: g.call("matrix", make, data, *args, **kw)

for dtype in ALL:
    for shape in ((2, 3), (4,), (), (1, 3), (0,), (2, 0), (2, 1, 3), (1, 1, 1), (2, 2, 2), (0, 2, 2), (1, 0, 3), (1, 4, 1, 1)):
        a = values(dtype, shape)
        g_make(a)
        g.call("asmatrix", lambda a: np.asarray(np.asmatrix(a)), a)
        g.call("view", viewed, a)
    for x in layouts(values(dtype, (2, 3))):
        g_make(x)
        g_make(x, copy=False)
        g.call("asmatrix", lambda a: np.asarray(np.asmatrix(a)), x)
        g.call("asmatrix", lambda a, d: np.asarray(np.asmatrix(a, d)), x, np.dtype("f8"))
        for dt in (None, dtype, np.dtype("f4"), np.dtype("S")):
            for copy in (True, False):
                g.call("matrix.matrix", from_matrix, x, dtype=dt, copy=copy)
                g_make(x, dtype=dt, copy=copy)

DATA = [
    [], [[]], [[], []], 5, 2.5, 1j, True, [1, 2], (1, 2, 3), [[1, 2], [3, 4]], [[1.5, 2], [3, 1j]], ((1, 2), (3, 4)), [[1, 2], [3]],
    [[[1, 2]]], [np.array([1, 2]), np.array([3, 4.5])], np.float32(3), [np.int8(3), 2], None, [None, 1], ["a", "bcd"], [["a", "b"]],
    b"1 2", [b"ab"], [2**70], [[1, 2], [3, "a"]], np.datetime64(5, "s"), [[]] * 3, [[[]]], np.str_("1 2; 3 4"),
]
for data in DATA:
    for dtype in (None, np.dtype("f4"), np.dtype("i8"), np.dtype("O"), np.dtype("U3"), np.dtype("S")):
        for copy in (True, False):
            g_make(data, dtype, copy)
    g.call("asmatrix", lambda a: np.asarray(np.asmatrix(a)), data)

TEXTS = [
    "", " ", ";", "1", "1 2", "1,2", "1, 2", "1 , 2 ;3 , 4", "1 2; 3 4", "1 2;", "; 1 2", "1 2; 3", "[1 2; 3 4]", "[[1 2]]", "1[2]3", "][",
    "1.5 2", "1 2j", "1+2j 3", "True False", "1 None", "'a' 'bc'", "'a'", "b'ab' b'c'", "1 'a'", "-1 +2", "- 1", "1e400 -1e400", "1e5 .5 5.",
    "invalid", "1,,2", ",,", "1\t2\n3", "1\u20032", "1\xa02", "0x1F 0b11 0o17", "1_000", "1__0", "0123", "00", "1x", "1..2", "(1)", "(1,)",
    "()", "() ()", "1 () 2", "(1,2)", "'a", "\"x\"", "1+2", "1j+1", "--1", "not", "(1", "1)", "*", "'\\n'", "r'\\n'",
    "'a''b'", "99999999999999999999", "9223372036854775808", "18446744073709551616", "-9223372036854775808", "1 2; 3 a", "nan", "é", "'é'",
    "1;2;3", "1 2 3;4 5 6;7 8 9", "1.0e-3,2.5E2", "1-2j", "-1-2j", "1 -2j", "$", "1=2", "#", "1#2", "'#'", "1;#", "0x", "1e", "'a;b'", "'a b'", "'a,b'",
]
for text in TEXTS:
    g_make(text)
    g_make(text, np.dtype("f4"))
    g.call("asmatrix", lambda a: np.asarray(np.asmatrix(a)), text)

# --- text ---------------------------------------------------------------------------------

for a in (values("f8", (30, 40)), values("f8", (12, 3)) / 7, np.zeros((0, 0), "f4"), values("c8", (3, 9)), values("U3", (2, 30))):
    g_make(a)


def with_options(a, **options):
    with np.printoptions(**options):
        return str(view(a)), repr(view(a))


for options in ({"precision": 3}, {"threshold": 5, "edgeitems": 1}, {"linewidth": 30}, {"legacy": "1.13"}):
    g.call("options", with_options, values("f8", (3, 7)) / 7, **options)

# --- operators ----------------------------------------------------------------------------

BINARY = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "truediv": operator.truediv, "mod": operator.mod,
    "floordiv": operator.floordiv, "and": operator.and_, "or": operator.or_, "xor": operator.xor, "lshift": operator.lshift,
    "rshift": operator.rshift, "matmul": operator.matmul, "divmod": divmod, "eq": operator.eq, "ne": operator.ne,
    "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge,
}
REFLECTED = ("add", "sub", "mul", "truediv", "mod", "floordiv", "and", "or", "xor", "lshift", "rshift", "matmul", "divmod")
IN_PLACE = {
    "add": operator.iadd, "sub": operator.isub, "mul": operator.imul, "truediv": operator.itruediv, "mod": operator.imod,
    "and": operator.iand, "or": operator.ior, "xor": operator.ixor, "lshift": operator.ilshift, "rshift": operator.irshift,
}


def binary(name, a, kind, b):
    if type(b) is not np.ndarray or b.ndim:  # these stand for scalars in the port
        op = BINARY[name]
        g.call(f"op.{name}", lambda a, k, b: parts(op(view(a), wrapped(k, b))), a, kind, b)


def reflected(name, a, b):
    if type(b) is not np.ndarray or b.ndim:
        op = BINARY[name]
        g.call(f"rop.{name}", lambda a, b: parts(op(b, view(a))), a, b)


def in_place(name, a, kind, b):
    if type(b) is not np.ndarray or b.ndim:

        def run(a, k, b):
            m = view(a)
            r = IN_PLACE[name](m, wrapped(k, b))
            assert r is m

        g.call(f"iop.{name}", run, a, kind, b, mutates=0)


FAST = [np.dtype(c) for c in ("i8", "f4", "c16", "?", "u1", ">i2")]
for dtype in ALL:
    a, b = values(dtype, (2, 2)), values(dtype, (2, 2), 4)
    others = [("m", b), ("a", b), ("a", values(dtype, 2)), ("a", 2), ("a", 2.5), ("a", 1j), ("a", values("i2", (2, 1), 3))]
    if dtype in FAST:
        others += [("a", [1, 2]), ("a", [[1], [2]]), ("a", np.float32(3)), ("a", True), ("a", values(dtype, (1, 2, 2))), ("a", values(dtype, (2, 2, 2)))]
        others += [("a", values(dtype, (2, 1, 2))), ("m", values(dtype, (1, 3))), ("m", values(dtype, (2, 3))), ("a", a[0, 0]), ("a", 300), ("a", (1, 2))]
    names = list(BINARY) if dtype in FAST else ["add", "mul", "truediv", "eq", "lt", "floordiv"]
    for name, (kind, other) in itertools.product(names, others):
        binary(name, a, kind, other)
        if kind == "a" and name in REFLECTED:
            reflected(name, a, other)
        if name in IN_PLACE:
            in_place(name, a.copy(), kind, other)
    for x in layouts(values(dtype, (3, 2))):
        binary("add", x, "a", x)
        binary("mul", x, "a", 2)
        binary("mul", x, "m", values(dtype, (2, 3)))
    for name, fn in (("neg", operator.neg), ("invert", operator.invert), ("abs", abs)):
        for x in layouts(values(dtype, (2, 3))):
            g.call(f"un.{name}", lambda a, fn=fn: parts(fn(view(a))), x)
for other in (None, "a", [None], b"a", np.str_("a"), [[1, 2], [3]], []):
    for name in ("mul", "add", "matmul", "eq"):
        binary(name, values("i8", (2, 2)), "a", other)
        if name != "eq" and not isinstance(other, (str, bytes)):
            reflected(name, values("i8", (2, 2)), other)

SQUARE = [np.array([[1, 2], [3, 4]]), np.array([[1.5, 0], [2, 3]]), np.array([[1j, 2], [0, 1]]), np.array([[2]]), np.zeros((0, 0)),
          np.array([[1, 2], [2, 4]]), np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], "i4"), values("f4", (3, 3)), np.eye(2, dtype=bool)]
for a in SQUARE + [values("f8", (2, 3)), values("i8", (1, 3)), values("i8", (3, 1))]:
    for n in (0, 1, 2, 3, 4, 5, 7, 10, 64, -1, -2, -3, np.int8(3), True):
        if type(n) is int and n == 64 and a.dtype.kind != "i":
            continue  # the warnings of BLAS depend on the CPU
        g.call("pow", lambda a, n: parts(view(a) ** n), a, n)
    for n in (0, 1, 2, 3, -1) if a.dtype.kind in "fc" else (0, 1, 2, 3):

        def ipow(a, n):
            m = view(a)
            m **= n

        g.call("ipow", ipow, a.copy(), n, mutates=0)
    g.call("I", lambda a: parts(view(a).I), a)
for dtype in ALL:
    g.call("I", lambda a: parts(view(a).I), values(dtype, (2, 2)))
    g.call("I", lambda a: parts(view(a).I), values(dtype, (2, 3)))
for _ in range(20):
    m, n = rng.integers(1, 6, 2)
    a = np.round(rng.standard_normal((m, n)), 2)
    g.call("I", lambda a: parts(view(a).I), a if _ % 2 else a + 1j * np.round(rng.standard_normal((m, n)), 2))

# --- reductions ---------------------------------------------------------------------------

AXES = (None, 0, 1, -1, -2, 2, (0, 1), ())
METHODS = ("sum", "prod", "mean", "std", "var", "any", "all", "max", "min", "argmax", "argmin", "ptp")


def reduce(name, a, *args, **kwargs):
    return g.call(f"red.{name}", lambda a, *args, **kw: parts(getattr(view(a), name)(*args, **kw)), a, *args, **kwargs)


for dtype in ALL:
    for name in METHODS:
        for x in layouts(values(dtype, (3, 2))) if dtype in FAST else [values(dtype, (3, 2))]:
            for axis in AXES if dtype in FAST else AXES[:3]:
                reduce(name, x, axis)
for name in METHODS:
    for shape in ((0, 0), (0, 3), (3, 0), (1, 1)):
        for axis in (None, 0, 1):
            reduce(name, values("f8", shape), axis)
    reduce(name, values("f8", (2, 2)))
    if name in ("sum", "prod", "mean", "std", "var"):
        for dt in ("f4", "c8", "i2", "S1"):
            for axis in (None, 0, 1):
                reduce(name, values("f8", (2, 3)), axis, np.dtype(dt))
    if name in ("std", "var"):
        for ddof in (0, 1, 2, 3, 1.5):
            for axis in (None, 0, 1):
                reduce(name, values("f8", (2, 3)), axis, ddof=ddof)

OUTS = {"argmax": "i8", "argmin": "i8", "any": "?", "all": "?"}


def with_out(name):
    def run(a, axis, out):
        r = getattr(view(a), name)(axis=axis, out=view(out))
        return parts(r)

    return run


for name in METHODS:
    for axis, shape in itertools.product((None, 0, 1, (0, 1)), ((1, 1), (1, 3), (2, 1), (2, 3))):
        for dt in (OUTS.get(name, "f8"), "c16", "i1"):
            g.call(f"out.{name}", with_out(name), values("f8", (2, 3)), axis, np.zeros(shape, dt), mutates=2)

# --- indexing -----------------------------------------------------------------------------

M = np.arange(12).reshape(3, 4)
B2 = M % 3 == 0
E = Ellipsis
INDICES = [
    0, -1, 5, (0, 0), (0, -1), (3, 0), (0, 5), (0, 0, 0), slice(None), slice(1), slice(1, 1), (slice(None), 0), (slice(None), slice(None)),
    (0, slice(None)), (slice(None), -1), (slice(None, None, 2), 1), (slice(None), slice(1, 3)), (1, slice(1, 3)), (slice(1, 1), 0), (0, slice(1, 1)),
    E, (E,), (), (E, 0), (0, E), (E, 0, 0), (0, E, 0), (0, 0, E), (E, E), None, (None, 0), (0, None), (0, None, 1), (0, 1, None), (None, 0, 1),
    (slice(None), None), (slice(None), None, 0), (slice(None), 0, None), (None, E), (E, None), (None, None), (0, slice(None), None),
    [0], [0, 1], [1, 0, 2], ([0, 1], [1, 0]), ([0, 1], 1), (1, [0, 1]), ([0], 0), (slice(None), [0]), (slice(None), [0, 2]), ([0, 2], slice(None)),
    ([[0, 1]], 0), ([[0, 1], [1, 0]], 1), [[0, 1], [1, 0]], (0, [[0, 1]]), ([0], slice(None)), ([0], [1]), ([], 0), (0, []), [], (slice(None), []),
    B2, B2[:, 0].copy(), (B2[:, 0].copy(), 0), (slice(None), B2[0].copy()), (0, B2[0].copy()), (B2[:, 0].copy(), slice(1, 3)), (B2[:, 0].copy(), slice(None)),
    True, False, (0, True), (True, 0), (0, False, 1), (0, True, 1), (True, 0, 1), (slice(None), True), (slice(None), False), (0, 1, True), (E, True),
    (0, 1, False), ([0, 1], True), (np.array([0, 1]), 1, None), (np.array([0, 1]), None, 1), (None, [0, 1], 1), "a",
    (slice(None), 0, [0, 1]), (0, E, [0, 1]), ([0, 1], E, 0), ([0, 5], 0), (slice(None, None, 0), 0), (slice(None, None, -1), 2),
]


def getitem(a, index):
    return parts(view(a)[index])


for a in (M, M[::-1, ::2].astype("f4"), M.T, M[:1], M[:, :1], M[:, 1:1]):
    for index in INDICES:
        g.call("getitem", getitem, a, index)
rec = values("i4,f8", (2, 2))
for index in ("f0", ["f0", "f1"], 0, (0, 0), (slice(None), 1), "nope"):
    g.call("getitem", getitem, rec, index)
for a in (M, values("f8", (1, 3)), values("f8", (0, 3))):
    g.call("rows", lambda a: [np.asarray(row) for row in view(a)], a)


def setitem(a, index, kind, value):
    view(a)[index] = wrapped(kind, value)


SETS = [("a", 7), ("a", [1, 2, 3]), ("a", [[1], [2], [3]]), ("a", np.array([1, 2, 3, 4])), ("m", np.array([[1, 2, 3, 4]])), ("a", 2.5), ("a", [[5]]), ("m", np.array([[9], [8], [7]])), ("a", [[1, 2, 3, 4]] * 3),
        ("a", [[1, 2, 3, 4], np.arange(4)] * 2), ("a", [np.arange(4)] * 3), ("a", ([5, 6],))]
for index in INDICES:
    for kind, value in SETS:
        g.call("setitem", setitem, M.copy(), index, kind, value, mutates=0)
locked = M.copy()
locked.setflags(write=False)
for index in (0, (0, 0), (slice(None), 0), E, [0], B2):
    g.call("setitem", setitem, locked, index, "a", 1)
base = np.arange(12)
g.call("setitem", setitem, base[:9].reshape(3, 3), (slice(None), 0), "m", base[3:6].reshape(3, 1), mutates=(0, 3))
g.call("setitem", setitem, rec.copy(), "f0", "a", [[1, 2], [3, 4]], mutates=0)

# --- methods ------------------------------------------------------------------------------


def method(name, a, *args, **kwargs):
    fn = lambda a, *args, **kw: parts(getattr(view(a), name)(*args, **kw))
    return g.call(f"m.{name}", fn, a, *args, **kwargs)


for dtype in ALL:
    few = dtype not in FAST
    for x in [values(dtype, (2, 3))] if few else layouts(values(dtype, (2, 3))):
        for name in ("T", "H", "real", "imag", "A", "A1", "mT"):
            g.call(f"attr.{name}", lambda a, name=name: parts(getattr(view(a), name)), x)
        for name in ("copy", "conj", "conjugate", "ravel", "flatten", "squeeze", "transpose", "diagonal", "trace", "cumsum", "cumprod", "byteswap", "argsort", "nonzero"):
            method(name, x)
        for name, args in (
            ("copy", ("F",)), ("ravel", ("F",)), ("ravel", ("K",)), ("ravel", ("A",)), ("flatten", ("F",)), ("flatten", ("K",)), ("swapaxes", (0, 1)), ("transpose", ((1, 0),)),
            ("reshape", ((3, 2),)), ("reshape", ((-1,),)), ("reshape", ((1, 2, 3),)), ("reshape", ((2, 1, 3, 1),)), ("reshape", ((3, 2), "F")), ("cumsum", (0,)), ("cumsum", (1,)),
            ("cumprod", (1,)), ("astype", (np.dtype("f4"),)), ("astype", (np.dtype("c16"),)), ("repeat", (2,)), ("repeat", (2, 0)), ("repeat", ([1, 0, 2], 1)),
            ("take", ([0, 1],)), ("take", ([[0, 1], [1, 0]],)), ("take", ([0], 1)), ("take", (3,)), ("take", (0, 0)), ("compress", ([True, False], 0)), ("compress", ([0, 1, 1],)),
            ("clip", (1, 9)), ("argsort", (0,)), ("argsort", (None,)), ("argpartition", (1,)), ("argpartition", (1, None)), ("dot", (values(dtype, (3, 2)),)), ("dot", (values(dtype, 3),)), ("dot", (2,)),
        ):
            order = {"order": args[1]} if name == "reshape" and len(args) > 1 else {}
            method(name, x, *(args[:1] if order else args), **order)
for a in (values("f8", (1, 3)), values("f8", (3, 1)), values("f8", (1, 1)), values("f8", (0, 3)), values("f8", (1, 0))):
    for name in ("squeeze", "ravel", "flatten", "diagonal", "trace", "tolist"):
        if name == "tolist":
            g.call("tolist", lambda a: view(a).tolist(), a)
        else:
            method(name, a)
    for axis in (0, 1, -1, (0, 1), 2):
        method("squeeze", a, axis)
method("choose", np.array([[0, 1], [1, 0]]), (values("i8", (2, 2)), values("i8", (2, 2), 7)))
method("choose", np.array([[0, 1], [1, 0]]), ([10, 20], [30, 40]))
method("reshape", values("f8", (2, 4)), (2, 2, 2))
method("reshape", values("f8", (2, 4)), (3, 2))
method("getfield", values("c8", (2, 2)), np.dtype("f4"), 4)
g.call("view_dtype", lambda a, d: parts(view(a).view(d)), values("c8", (2, 2)), np.dtype("f4"))
method("diagonal", values("f8", (3, 4)), offset=1)
method("trace", values("f8", (3, 4)), offset=1)
method("trace", values("i4", (3, 4)), dtype=np.dtype("f4"))

# NumPy's own tests.
g_make("True; True; False")
g.call("I", lambda a: parts(view(a).I), np.arange(6).reshape(2, 3))
a = np.array([[1.0, 2], [3, 4]])
for n in range(6):
    g.call("pow", lambda a, n: parts(view(a) ** n), a, n)
    g.call("pow", lambda a, n: parts(view(a) ** n), a, -n)
for n in (np.int8(2), np.uint8(2)):
    g.call("pow", lambda a, n: parts(view(a) ** n), np.array([[1, 2], [3, 4]]), n)
y = np.array([[0.8], [0.2], [0.3]])
g.call("setitem", setitem, np.zeros((3, 2)), (slice(None), 1), "a", y > 0.5, mutates=0)

# --- bmat ---------------------------------------------------------------------------------

A, B, C, D = (values("i8", s, i) for i, s in enumerate(((2, 2), (2, 3), (1, 2), (1, 3))))
F = np.asfortranarray(values("f4", (2, 2)))
BLOCKS = [
    [[A, B], [C, D]], [A, B], [[A], [C]], [[A, A], [A, A]], [F, F], [[F, F]], [[F], [F]], [[F.T.copy(), F]], A, F, values("f8", 3), values("f8", ()), values("f8", (1, 2, 2)),
    values("f8", (2, 2, 2)), [[A, B], [A, B, A]], [[A, C]], [A, [A, A]], [[A, A], A], [], [[]], [[], []], [[1, 2], [3, 4]], [[[1, 2]], [[3, 4]]], [[[[1, 2]], [[3, 4]]]],
    [values("f8", 2), values("f8", 3)], [[values("f8", 2)], [values("f8", 2)]], [5], [values("f8", (2, 2, 2)), values("f8", (2, 2, 1))], [[A, [[1], [2]]]], [A, 5], [A, [[7], [8]]],
    [values("f8", (1, 2, 2)), values("f8", (1, 2, 1))],
]


def as_matrices(obj):
    if isinstance(obj, list):
        return [as_matrices(x) for x in obj]
    return view(obj) if isinstance(obj, np.ndarray) else obj


for obj in BLOCKS:
    g.call("bmat", lambda obj: parts(np.bmat(obj)), obj)
    if "2, 2, 2" not in repr(np.shape(obj) if isinstance(obj, np.ndarray) else ""):
        g.call("bmat.m", lambda obj: parts(np.bmat(as_matrices(obj))), obj)
NAMES = {"A": A, "B": B, "C": C, "D": D, "F": F, "one": np.ones((2, 1)), "é": A}
for text in ("A", "A,B", "A B", "A, B; C, D", "A B; C D", "A;C", "A; B", "F F", "F;F", "", ";", "A;", "A,", ",A", "  A  \t B ", "Q", "A Q", "A Q;", "'", "é", "é ñ", "A one", "A,C", "A\nB", "A\u2003B",
             "A one; one A", "a'b", "[A]"):
    g.call("bmat_str", lambda text, names: parts(np.bmat(text, names, {})), text, NAMES)
    g.call("bmat_str.m", lambda text, names: parts(np.bmat(text, {k: view(v) for k, v in names.items()}, {})), text, NAMES)

# --- matlib -------------------------------------------------------------------------------

for dtype in ALL + [np.dtype("S"), np.dtype("U")]:
    for name in ("ones", "zeros"):
        for shape in (2, (2, 3)):
            g.call(name, lambda *a, name=name: parts(getattr(matlib, name)(*a)), shape, dtype)
    for n in (0, 1, 3):
        g.call("identity", lambda *a: parts(matlib.identity(*a)), n, dtype)
    g.call("eye", lambda *a, **kw: parts(matlib.eye(*a, **kw)), 2, 3, 1, dtype)
    a = values(dtype, (2, 3))
    for x in layouts(a):
        g.call("repmat", matlib.repmat, x, 2, 3)
for name in ("ones", "zeros"):
    for shape in ((), 0, (0, 3), (2, 0), (1, 2, 3), (2, 1, 3), (2, 2, 2), (0, 2, 2), (1, 1, 1, 1), 5):
        for order in ("C", "F"):
            g.call(name, lambda *a, name=name: parts(getattr(matlib, name)(*a)), shape, np.dtype("f8"), order)
for shape in (3, (2, 3), (1, 3, 1), (2, 2, 2)):
    for order in ("C", "F"):
        g.call("empty", lambda s, d, o: matlib.empty(s, d, o).shape, shape, np.dtype("i4"), order)
for n in (-1, -5):
    g.call("identity", lambda *a: parts(matlib.identity(*a)), n, np.dtype("f8"))
for n, m, k, order in ((3, None, 0, "C"), (3, 2, -1, "F"), (2, 5, 3, "C"), (0, None, 0, "C"), (3, None, 7, "C"), (3, None, -7, "C"), (-1, None, 0, "C")):
    g.call("eye", lambda *a, **kw: parts(matlib.eye(*a, **kw)), n, m, k, np.dtype("f8"), order)
for a in (5, [1, 2], [[1, 2], [3, 4]], np.ones((2, 1, 2)), [], np.zeros((2, 0)), np.zeros((0, 2)), np.arange(4), np.array(3.5), "ab", [None]):
    for m, n in ((2, 2), (1, 1), (0, 2), (2, 0), (-1, 2), (2, -1), (3, 1), (1, 3)):
        g.call("repmat", matlib.repmat, a, m, n)

g.save()
