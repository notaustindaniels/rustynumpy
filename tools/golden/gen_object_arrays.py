"""Object arrays as wholes: made of nested sequences and arrays, filled, assigned, resized,
compared, printed and converted, as elements of structures too. Much of it are calls of NumPy's
own tests (`test_regression.py`, `test_array_coercion.py`, `test_multiarray.py`).

An array with one element stands for any single object, so that lists and arrays stay objects."""

import itertools

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "object_arrays", duplicates="skip")
O = np.dtype("O")


def objects(values, shape=None):
    a = np.empty(len(values), object)
    for i, v in enumerate(values):
        a[i] = v
    return a if shape is None else a.reshape(shape)


def zero_d(v):
    return objects([v], ())


def get(v):
    return v[0]


def case(name, f, *args, **kwargs):
    # Arrays that NumPy looks at and then stores have to be new for every call.
    try:
        g.case(name, f, *args, **kwargs)
    except Unencodable as e:
        if "cannot record" not in str(e):
            raise


def deep(v, n):
    for _ in range(n):
        v = [v]
    return v


# --- np.array -----------------------------------------------------------------------------------

arange = np.arange
VALUES = [
    [[1, 2], 3, 4], [[1, 2], [3, 4]], [(1, 2), (3, 4)], [], [[], [], []], [[3, 4], [5, 6], None],
    [[1], [2, 3]], [None], [(1,), 2], ((1, 2), (3, 4, 5)), [[], [1], [[1]]], [[[1, 2]], [[3]]],
    [[1, [2, 3]], [4, [5, 6]]], [[1, "a"], [None, 2.5]], ["a", "bc", 3], "abc", b"ab", None, 5, 2.5,
    True, 2**70, [2**70, 1], [2**63, -1], [2**64], [1, None, 2**64], (), [()], [((),)],
    [np.float32(1.5), 2], [np.int8(3), None], np.str_("xy"), [np.bool(True), 5],
    arange(3), np.array(5), [np.array(5)], [np.array(5), 6], [arange(2), arange(2)],
    [arange(2), arange(3)], [arange(2), None], [arange(4).reshape(2, 2), [arange(4).reshape(2, 2)]],
    [arange(4).reshape(2, 2), [arange(4).reshape(2, 2)] * 2], [np.zeros((3, 2)), np.zeros((1, 2))],
    [np.zeros((3, 2)), np.zeros((3, 3))], [[], np.empty((0, 1))], (np.ones(2), np.array(2)),
    ((1,), np.array(1)), [np.array([]), zero_d(0)], [np.array("ab"), 1], zero_d([1, 2]),
    [zero_d([1, 2])], [zero_d(None), 3], objects([1, "a"]), [objects([1, None]), objects(["a", 2])],
    [objects([[1, 2], 3]), [4, 5]], deep(1, 63), deep(1, 64), deep(1, 65), deep([1, 2], 63),
    deep(np.ones((1, 1)), 62), deep(np.ones((1, 1)), 63), deep(np.ones((1, 1)), 64),
    [{"a"}, {1: 2}][0:0], [np.zeros((0, 3)), np.zeros((0, 3))], [np.zeros((0, 3)), 1], [[1, 2], (3, 4)],
    [np.array((1, 2.5), "i4,f8"), 3], [(1, 2.5), np.array((1, 2.5), "i4,f8")], [np.void(b"ab"), 1],
]
for v in VALUES:
    box = objects([v])
    for dtype in [None, O, np.dtype("f8"), np.dtype("U"), np.dtype("S3"), np.dtype("i2")]:
        kwargs = {} if dtype is None else {"dtype": dtype}
        case("array", lambda v, **k: np.array(get(v), **k), box, **kwargs)
    for ndmax in [0, 1, 2]:
        case("array", lambda v, **k: np.array(get(v), **k), box, dtype=O, ndmax=ndmax)
        case("array", lambda v, **k: np.array(get(v), **k), box, ndmax=ndmax)
    case("array", lambda v, **k: np.array(get(v), **k), box, dtype=O, ndmin=3)
    for dtype in ["i4,O", [("a", O, 2)], [("a", "f8"), ("b", O)]]:
        case("array", lambda v, **k: np.array(get(v), **k), box, dtype=np.dtype(dtype))
for v in [(1, "a"), [(1, "a")], [(1, "a"), (2, None)], [1, "a"], [(1, [2, 3])], [(1,)], [(1, 2, 3)],
          [((1, 2), 3)], [(1, (4, 5))], [(1, arange(3))], ("1", None), [("x", None)], [(None, 1)]]:
    for dtype in ["i4,O", "O,O", [("a", O, 2), ("b", O)], [("a", "f8"), ("b", O, (2, 2))],
                  [("a", "i4,O"), ("b", O)]]:
        case("array", lambda v, **k: np.array(get(v), **k), objects([v]), dtype=np.dtype(dtype))

# --- fill, assignment, one element ----------------------------------------------------------------

RECORDS = np.dtype("i1,O,(2,)O")
SOME = [0, None, "abc", 2.5, 2**70, [], [1], [1, 2], [1, 2, 3], [[1, 2], [3, 4]], (1, 2), (), [[1], [2, 3]],
        [None], [[1, 2], None], arange(1), arange(2), arange(3), np.array(7), np.array([[1], [2]]),
        zero_d(None), zero_d([8]), objects([3, [4, 5]]), [arange(2), 4], [arange(2)], [np.array(1)], [np.array(1), 2],
        np.int8(3), np.str_("s"), b"xy", np.array("ab"), (1, "x", (2, 3)), (1, "x", 4), (1, 2)]


def fill(a, v):
    return a.fill(get(v))


def assign(a, v):
    a[...] = get(v)


def set_item(a, v):
    a[0] = get(v)


def full(shape, v, **kwargs):
    return np.full(shape, get(v), **kwargs)


def copyto(a, v, **kwargs):
    return np.copyto(a, get(v), **kwargs)


def targets():
    yield objects([1, "old", None])
    yield objects([1, "old"])
    yield objects([1, 2, 3, 4], (2, 2))
    yield objects(["old"])
    yield objects(["old"], ())
    yield objects([])
    yield np.zeros(2, RECORDS)
    yield np.zeros(3)
    yield np.zeros(2, "U3")
    yield np.zeros(2, "i4,O")["f1"]


for v in SOME:
    for a in targets():
        for f in [fill, assign] + [set_item] * (a.ndim > 0 and a.size > 0):
            case(f.__name__.replace("_", " "), f, a.copy() if a.dtype != O or a.flags.aligned else a, objects([v]),
                 mutates=0)
    for a in itertools.islice(targets(), 4):
        case("copyto", copyto, a, objects([v]), mutates=0)
        case("copyto", copyto, a.copy(), objects([v]), mutates=0, casting="unsafe",
             where=np.arange(a.size).reshape(a.shape) % 2 == 0)
    for shape in [2, (2, 3), ()]:
        case("full", full, shape, objects([v]), dtype=O)
        case("full", full, shape, objects([v]))

# Overlapping memory and broadcasting between object arrays
for n in [2, 5, 20]:
    a = objects([[i, "x"] for i in range(n)])
    for dst, src in [(slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None)),
                     (slice(None, None, -1), slice(None)), (slice(None), slice(None)), (slice(None), slice(0, 1))]:
        def move(d, s):
            d[...] = s
        b = a.copy()
        case("move", move, b[dst], b[src], mutates=0)

# --- resize, zeros and conversions -----------------------------------------------------------------

for a, shape in itertools.product([objects([1, "a", None]), objects([[1], 2, 3, 4], (2, 2)), objects([])],
                                  [0, 1, 2, 3, 5, (2, 3), (3, 1), ()]):
    def resize(a, shape):
        a = a.copy()
        a.resize(shape, refcheck=False)
        return a
    case("resize", resize, a, shape)
for shape in [(), 0, 3, (2, 2)]:
    for dtype in [O, RECORDS, np.dtype([("k", O, 2)]), np.dtype((O, 2))]:
        case("zeros", np.zeros, shape, dtype)
        case("ones", np.ones, shape, dtype)

for v in [np.float32(1.5), np.str_("c"), np.bytes_(b"c"), np.void(b"ab"), np.array(1.5, "f4"), np.bool(True),
          [np.str_("c"), np.int8(2)], np.void((1, "a"), "i4,O"), np.array((1, "a"), "i4,O"), np.array(b"ab", "V2")]:
    for dtype in ["(2,)O", "O,(2,)O", "(2,)S2"]:
        case("astype", lambda a, dtype: a.astype(dtype), objects([v]), np.dtype(dtype))

misaligned = np.array([(1, "a"), (2, None), (3, 2.5)], "i1,O")
packed = np.array([(2, "a"), (0, "b"), (1, "c"), (10, "abcdefgh")], "O,S1")
ARRAYS = [
    objects([1, "a", None]), objects([[1, 2], arange(3), (4,)]), objects([1.5, 2, True], (3, 1)), objects([]),
    zero_d(None), zero_d([1, 2]), zero_d(arange(4).reshape(2, 2)), zero_d(np.array(3)), objects(["abcdefgh", "ijklmnop"]),
    objects(["AAAAA", 18465886.0, 18465886.0]), objects([1, 2.5, "3"]), misaligned["f1"], packed["f0"],
    misaligned, packed, np.zeros(2, RECORDS), np.array([(1, "a"), (2, "bc")], "i4,O"), np.array([(1, 2), (3, 4)], "i4,i4"),
    objects([(1, 2), (3, 4)]), objects([np.float32(1.5), np.int8(3)]), objects([np.array("ab"), np.str_("c")]),
    objects([arange(2), arange(2), arange(2), arange(2)], (2, 2)), objects([2**70, -2**70, 0]),
    objects([objects([1, None]), objects(["a"])]), objects([np.void(b"ab"), np.array((1, 2.5), "i4,f8")]),
    objects([i for i in range(1200)]), objects([10**40, 1, -5], (1, 3)), objects([0.1 + 0.2, 1e300, -0.0, float("nan")]),
    objects([3 + 1j, 2]), objects([[[]], ((),), "a'b", b"\x00", "\n"]),
]
for a in ARRAYS:
    for f in [np.array_repr, np.array_str]:
        case(f.__name__, f, a)
    case("copy", np.copy, a)
    case("tolist", lambda a: objects([a.tolist()]), a)
    for dtype in ["O", "S", "U", "S5", "U2", "f8", "c8", "i8", "?", "i4,i4", "i4,O", "V", "(2,)O", "(2,)f8"]:
        case("astype", lambda a, dtype: a.astype(dtype), a, np.dtype(dtype))
    if a.ndim:
        case("astype", lambda a, dtype, **k: a.astype(dtype, **k), a, np.dtype("(2,)f8"), casting="same_value")
    case("bool", bool, a[:1] if a.ndim else a)

# --- comparisons, clip and copies of dtypes --------------------------------------------------------

PAIRS = [
    (objects(["a", "b"]), "a"), (objects([1, "a", None]), None), (objects([1, "a", None]), objects([1, "b", None])),
    (objects([arange(2), 1]), 1), (objects([arange(2), 1]), objects([arange(2), 1])), (objects([[1, 2], 3]), objects([[1, 2], 4])),
    (objects([1, 2]), arange(2)), (objects([1, 2]), arange(3)), (objects([float("nan")]), float("nan")),
    (objects([1, "a"]), np.array(["1", "a"])), (misaligned, misaligned), (packed, packed[::-1]),
    (objects([1, 2]), 2**70), (arange(2), 2**70), (objects([]), objects([1])), (zero_d("a"), "a"),
    (np.array(["a", "b"]), objects(["a", 1])), (objects([None, 1]), None), (np.zeros(2, RECORDS), np.zeros(2, RECORDS)),
]
OPS = {"==": "__eq__", "!=": "__ne__", "<": "__lt__", "<=": "__le__", ">": "__gt__", ">=": "__ge__"}
for (a, b), (op, name) in itertools.product(PAIRS, OPS.items()):
    case(op, getattr(np.ndarray, name), a, b if isinstance(b, np.ndarray) else objects([b], ()))
for lo, hi in [(1, 5), (5, 1), (2.5, None), (None, 3), (2**65, None), (None, None)]:
    a = objects([3, 1.5, 7, True, 2**66])
    case("clip", lambda a, lo, hi: a.clip(lo, hi), a, lo, hi)
    case("clip", lambda a, lo, hi: a.clip(lo, hi), arange(8), lo, hi)
for lo, hi in [(objects([1, 2, 3]), 5), (0, objects([1, "a", 3]))]:
    case("clip", lambda a, lo, hi: a.clip(lo, hi), arange(3), lo, hi)

g.save()
