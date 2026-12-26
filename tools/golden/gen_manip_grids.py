"""Golden cases for eye, tri and their relatives, meshgrid, indices, fromfunction, mgrid, ogrid,
r_, c_, ix_ and fill_diagonal."""

import warnings

import golden
from golden import *  # must come before numpy
import numpy as np
from random_index import TYPES, VALUES, pick, relayout, values
from random_views import random_view

S = np.s_


class Cases(Golden):
    def call(self, name, *args, **kwargs):
        try:
            return self.case(name, getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


# --- matrices with a diagonal ---------------------------------------------------------------

g = Cases("core", "manip_twodim", duplicates="skip")
rng = g.rng
for n in (0, 1, 3, 4, -1):
    g.call("eye", n)
    g.call("tri", n)
    g.call("identity", n)
    for m in (None, 0, 1, 2, 3, 5, -1, -2):
        for k in (0, 1, 2, -1, -2, 3, 5, -5, 2**62, -(2**62), -(2**63), 2**63 - 1):
            g.call("eye", n, m, k=k)
            g.call("tri", n, m, k=k)
            g.call("tril_indices", n, k=k, m=m)
            g.call("triu_indices", n, k=k, m=m)
    g.call("tril_indices", n)
    g.call("triu_indices", n, 1)
    for ndim in (0, 1, 2, 3):
        g.call("diag_indices", n, ndim)
    for k in (0, 1, -1):
        for name in ("tril", "triu"):
            g.case(f"mask_indices {name}", lambda n, k: np.mask_indices(n, getattr(np, name), k), n, k)
        g.case("mask_indices half", lambda n, k: np.mask_indices(n, lambda m, k: m[: n // 2] * (k + 0.5), k), n, k)
g.call("diag_indices", 3)
for dtype in TYPES + [np.dtype(c) for c in ("S", "U", "V0", "(2,)i4", "(2,3)f8")]:
    for order in "CF":
        g.call("eye", 3, 4, k=1, dtype=dtype, order=order)
        g.call("eye", 4, 2, k=-1, dtype=dtype, order=order)
    g.call("tri", 3, dtype=dtype)
    g.call("identity", 2, dtype=dtype)
g.call("eye", 3, order="A")
g.call("eye", 3, order="K")
for n in (127, 128, 129, 300):
    g.call("tri", 2, n, k=n - 3, dtype=np.dtype("?"))
    g.call("tri", n, 2, k=-n + 3, dtype=np.dtype("?"))
g.call("tri", 2, 3, k=32767, dtype=np.dtype("?"))
g.call("tri", 2, 3, k=-(2**31), dtype=np.dtype("?"))
g.call("eye", 2**40, 2**40)
for shape in ((), (3,), (3, 3), (2, 4), (4, 2), (2, 3, 3), (2, 1, 2, 4), (0,), (0, 3), (3, 0), (1, 1)):
    x = values("i2", shape)
    for k in (0, 1, -1, 2, -2, 7, -7, 2**63 - 1, -(2**63)):
        for a in layouts(x):
            g.call("tril", a, k=k)
            g.call("triu", a, k=k)
            if abs(k) < 9:
                g.call("diag", a, k)
                g.call("diagflat", a, k)
        g.call("tril_indices_from", x, k)
        g.call("triu_indices_from", x, k)
    g.call("diag_indices_from", x)
    for k in (2**62, -(2**62), 2**63 - 1, -(2**63)):
        g.call("diag", x, k)
        g.call("diagflat", x, k)
g.call("diag_indices_from", np.zeros((2, 2, 2)))
g.call("diag_indices_from", np.zeros((2, 2, 3)))
for dtype in TYPES:
    x = values(dtype, (3, 3))
    for name in ("tril", "triu", "diag", "diagflat"):
        for k in (0, 1, -1):
            g.call(name, x, k)
    g.call("diag", values(dtype, 2))
    g.call("diag", values(dtype, 3)[::2], -1)
for dtype in VALUES + [np.dtype(c) for c in (">i2", ">f8", "O", "m8[s]", "S2")]:
    x = values(dtype, 3, 2)
    g.call("vander", x)
    for n in (0, 1, 2, 5, -1):
        for increasing in (False, True):
            g.call("vander", x, n, increasing=increasing)
for x in (np.zeros((2, 2)), np.array(1), np.zeros(0), np.arange(5)[::-1], np.array([100, 3], "i1"), np.array([2**40, 3]), np.array([1.5, -2, 0, np.inf, np.nan]), np.array([1 + 1j, -2])):
    g.call("vander", x)
    g.call("vander", x, 4)
    g.call("vander", x, increasing=True)
for _ in range(200):
    a = random_view(rng, pick(rng, VALUES), 4, 300)
    k = int(rng.integers(-4, 5))
    for name in ("tril", "triu", "diagflat", "diag"):
        if name == "diagflat" and a.size > 12:
            continue
        g.call(name, a, k)


def fill(a, val, wrap=False):
    g.call("fill_diagonal", a, val, mutates=0, **({"wrap": wrap} if wrap else {}))


for shape in ((3, 3), (4, 2), (7, 3), (9, 2), (5, 1), (2, 5), (3, 3, 3), (2, 2, 2, 2), (3, 4, 4), (3,), (), (0, 3), (3, 0), (0, 0, 0), (1, 1, 1), (6, 3), (10, 3)):
    for val in (7, 2.5, [1, 2], [[1, 2], [3, 4]], np.arange(50, 90), [], np.array([1.5, 2.5, 3.5]), "3", 1j, 300, True):
        for wrap in (False, True):
            fill(np.zeros(shape, "i2"), val, wrap)
            fill(np.zeros(shape, "f4", order="F"), val, wrap)
for dtype in TYPES:
    x = values(dtype, (4, 3))
    for a in layouts(x, skip=("broadcast",)):
        a = a.copy("K") if a.flags.writeable else a
        fill(a, values(dtype, 2, 50))
        fill(a, values(dtype, (), 50), True)
    for v in (1, 2.5, "7", 300, 1j, None, [1, 2], 2**64):
        fill(values(dtype, (2, 2)), v)
    for source in ("i8", "f8", "c16", "S2", "?", "M8[D]"):
        if source == "M8[D]" and dtype in ("m8", "M8"):
            continue  # NumPy crashes when it writes times with a unit to `flat` of such arrays
        fill(values(dtype, (2, 2)), values(source, 2))
x = np.arange(16).reshape(4, 4)
for v in (x[0], x[:, 1], x[1:3], x.diagonal(), x.T[::-1], x.ravel()[3:6], x[::-1, ::-1].diagonal(), x[1, 1:2]):
    fill(x, v)
x = np.arange(21).reshape(7, 3)
fill(x, x[2], True)
fill(x, x[:, 0], True)
g.save()

# --- grids ----------------------------------------------------------------------------------

g = Cases("core", "manip_grids", duplicates="skip")
rng = g.rng
AXES = [
    [], [np.arange(3)], [np.arange(3), np.arange(4, 6)], [np.arange(3), np.arange(4, 6), np.arange(2.0)], [np.arange(4).reshape(2, 2), np.arange(3)], [np.array(1), np.arange(2)], [np.zeros(0), np.arange(2)],
    [np.array([1, 2], "i1"), np.array([1.5], "f4"), np.array([True, False]), np.array(["a", "bc"])], [np.arange(8)[::2], np.arange(6)[::-1]], [np.arange(1)] * 3, [np.arange(2)] * 5, [np.arange(6).reshape(2, 3).T, np.arange(2)],
]
for xi in AXES:
    for indexing in ("xy", "ij", "notvalid", "XY"):
        for sparse in (False, True):
            for copy in (True, False):
                g.call("meshgrid", *xi, indexing=indexing, sparse=sparse, copy=copy)
g.call("meshgrid", *[np.arange(1)] * 65)
for dtype in TYPES:
    for copy in (True, False):
        g.call("meshgrid", values(dtype, 2), values(dtype, 3), copy=copy)
for shape in ((), (3,), (2, 3), (4, 2, 3), (0,), (2, 0), (1, 1), (0, 3, 2)):
    g.call("indices", shape)
    g.call("indices", shape, sparse=True)
    for dtype in VALUES + [np.dtype(c) for c in (">i2", "O", "S2", "m8[s]", "M8[s]", "i4,i4")]:
        g.call("indices", shape, dtype=dtype)
        g.call("indices", shape, dtype=dtype, sparse=True)
        g.case("fromfunction", lambda shape, dtype: np.fromfunction(lambda *a: tuple(a), shape, dtype=dtype), shape, dtype)
    g.case("fromfunction", lambda shape: np.fromfunction(lambda *a: tuple(a), shape), shape)
g.case("fromfunction sum", lambda shape: np.fromfunction(lambda i, j: i + 2 * j, shape), (3, 4))


def grid(name):
    return lambda *key: getattr(np, name)[key]


def single(key):
    return np.mgrid[key]


def slices(rng):
    kinds = [int, int, float, np.float32, np.int8, np.int64]
    kind = kinds[int(rng.integers(0, len(kinds)))]
    start, stop = (kind(i) for i in rng.integers(-6, 9, 2))
    step = [None, 1, 2, -1, 0.5, 3j, 1j, 0j, 5j, np.float32(0.25), np.complex64(4j), 2.5j][int(rng.integers(0, 12))]
    return slice(None if rng.integers(0, 4) == 0 else start, stop, step)


KEYS = [
    S[-1:1:10j], S[-2:2:10j], S[0:5], S[0:5:2], S[5:0:-1], S[0:5:0.5], S[:3], S[1:1], S[5:1], S[0:1:3j], S[0:1:1j], S[0:1:0j], S[0:1:-3j], S[0:1:3 + 4j], S[:5:2j], S[0.5:3], S[1:2:0.25], S[0:1j:3j], S[0:2:1j], S[1j:2:3j],
    S[5:], S[:], S[::1j], S[::2], S[::3j], S[1:5:0], S[1:5.0:0.0], S[0:np.float32(5)], S[0 : np.float32(5) : np.float32(0.5)], S[np.int8(0) : np.int8(5)], S[0 : np.float32(1) : 4j], S[0 : 1 : np.complex64(4j)], S[0:10 : np.float16(3)],
    S[1:2:1e-1], S[0:1:2.9j], S[2**70 : 2**70 + 3], S[0 : np.uint64(3)], S[-(2**63) : -(2**63) + 2], S[0 : np.array(3)], S[0 : np.array(1.0) : 3j], S[0:True], S[float("nan") : 1], S[0 : float("inf")], S[0:5:1j], S[0:1:1e300j * 1e10], S[0:3:2 + 0j], S[0:3:1], S[1:2**40:2**39], S[0 : np.float32(1) : np.complex128(3j)],
]
for key in KEYS:
    g.case("grid_slice", single, key)
    g.case("ogrid slice", lambda key: np.ogrid[key], key)
    for name in ("mgrid", "ogrid"):
        g.case(name, grid(name), key)
        g.case(name, grid(name), key, S[0:2])
        g.case(name, grid(name), S[0:3:2j], key)
for name in ("mgrid", "ogrid"):
    g.case(name, grid(name))
    g.case(name, grid(name), S[0:2], S[0:3], S[1:2:4j], S[0:1])
    g.case(name, grid(name), S[0:2], S[0:0])
    g.case(name, grid(name), S[0:2], S[5:0])
for _ in range(500):
    key = tuple(slices(rng) for _ in range(rng.integers(1, 4)))
    g.case("mgrid", grid("mgrid"), *key)
    g.case("ogrid", grid("ogrid"), *key)
    g.case("grid_slice", single, key[0])


def concatenator(name):
    def get(*key):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            return np.asarray(getattr(np, name)[key])

    return get


line, matrix, cube = np.array([1, 2, 3]), np.array([[1, 2], [3, 4]]), values("i2", (2, 1, 2))
ITEMS = [
    (line, 0, 0, line), (line, 1.5), (np.array([1, 2], "f4"), 1.5), (np.array([1, 2], "f4"), np.float64(1.5)), (np.array([1], "u1"), 300), (np.array([1], "u1"), 200, -1), (True, 2), (1.5, np.float32(2)), (1, 2j),
    (S[0:3], line), (S[-1:1:6j], line), (S[0:3:0.5],), (S[0:3], S[5:3:-1], 7), (matrix, matrix), (matrix, line), (matrix, [[5, 6]]), (matrix, [5, 6]), (np.array(1), np.array(2)), (cube, cube), (cube, matrix), ([], [1.5]), ([1, 2], [3]),
    (S[1:3], S[4:6]), (np.ones((2, 1)), np.ones((2, 2))), (line, line), (1, 2, 3), (np.array(["a"]), np.array(["bcd"])), (line, np.array(["bcd"])), (S[0:1:np.complex64(3j)],), (S[5:],), (S[:3], S[::3j]), (matrix[:, None], cube), (line[None], matrix), (np.zeros((1,) * 64),), (S[0:2], np.int8(3), 2.5),
    (np.array([1, 2], ">i2"),), (np.array([1, 2], ">i2"), S[0:1]), (np.ones((1, 2, 3)),), (np.ones((2, 2, 3)),), (np.ones((1, 1, 3)), np.ones((1, 1, 3))), (np.zeros((0, 2)), matrix), (5,), (), (np.float32(1), 2**40), (np.array([1], "M8[s]"), np.array([1], "M8[ms]")), (np.bool_(True), np.int8(1)),
]
DIRECTIVES = [
    None, "r", "c", "0", "1", "-1", "2", "0,2", "1,2", "0,2,0", "1,2,0", "0,3", "0,3,0", "0,3,1", "0,3,2", "0,3,-1", "0,3,-2", "0,3,-3", "0,3,-9", "0,3,9", "2,3,0", "-1,2,0", "0,0", "0,-1", "0,2,0,7", " 1 , 2 ", "0,1_0", "+0",
    "0,65", "a", "0,a", "0,2,x", ",", "", "1.5", "0,2,", "rc", "R", "it's, x", "-2,2", "0,1,0", "0,2,1", "0,2,5", "0,4,2", "٣", "0,٢",
]
for name in ("r_", "c_"):
    for items in ITEMS:
        for directive in DIRECTIVES:
            if directive is not None and rng.integers(0, 2) and directive not in ("r", "c", "0,2"):
                continue
            key = items if directive is None else (directive, *items)
            if len(key) == 1 and isinstance(key[0], str) and key[0] in ("r", "c", "rc", "R", "a", ""):
                continue
            g.case(name, concatenator(name), *key)
    g.case(name, concatenator(name), line, "0", line)
    g.case(name, concatenator(name), "0", "r", line)
    for dtype in TYPES:
        g.case(name, concatenator(name), values(dtype, 2), values(dtype, 2, 9))
        if dtype in VALUES:
            g.case(name, concatenator(name), values(dtype, 2), 3)
            g.case(name, concatenator(name), values(dtype, 2), 3.5, S[0:2])
            g.case(name, concatenator(name), values(dtype, 1)[0], 1)

for args in (
    [], [np.arange(3)], [np.arange(2), np.arange(3)], [np.array([True, False, True]), np.arange(2)], [np.array([0, 1], "u1"), np.array([False, False]), np.array([1])], [np.array([[1]])], [np.array(1)], [np.arange(2), np.array([[1]])],
    [np.zeros(0)], [np.zeros(0, int), np.arange(2)], [np.arange(6)[::2]], [np.arange(6)[::-2], np.array([1.5, 2.5])], [np.zeros(0, bool)], [np.array(["a", "b"])], [np.arange(1)] * 65,
):
    g.call("ix_", *args)
for dtype in TYPES:
    g.call("ix_", values(dtype, 3), np.arange(2))
g.save()
