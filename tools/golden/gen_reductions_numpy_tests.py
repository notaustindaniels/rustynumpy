"""Golden file for the calls of reductions in NumPy's own tests (crates/core/tests/reductions):
test_numeric.py (TestNonarrayArgs, TestBoolArray, TestStdVar, TestIsclose, TestAllclose,
TestArrayComparisons), test_multiarray.py (TestArgmaxArgminCommon, TestArgmax, TestArgmin,
TestStats, TestMethods), test_regression.py, test_ufunc.py, lib/tests/test_function_base.py."""

import itertools

from golden import Golden

import numpy as np
from reductions import recorder

g = Golden("core", "reductions_numpy_tests", duplicates="skip")
call = recorder(g)
rng = g.rng
nan, inf = np.nan, np.inf


def normal(shape):
    return np.round(rng.normal(size=shape), 3)


# --- test_numeric.py: TestNonarrayArgs -----------------------------------------------------

A = [[1, 2, 3], [4, 5, 6]]
for name in ["mean", "std", "var"]:
    call(name, A)
    call(name, A, axis=0)
    call(name, A, axis=1)
    call(name, np.array([]))
call("ptp", [3.0, 4.0, 5.0, 10.0, -3.0, -5.0, 6.0], axis=0)
call("prod", [[1, 2, 3, 4], [5, 6, 7, 9], [10, 3, 4, 5]], axis=-1)
call("around", [1.56, 72.54, 6.35, 3.25], decimals=1)
call("round", np.float64(1.0))
call("round", np.float64(5.1 * 10**73), decimals=-73)
call("round", np.int64(501), decimals=-2)
for decimals in [-1, -9, -10]:
    call("round", np.int32(2**31 - 1), decimals=decimals)
call("sum", [[1, 2, 3], [4, 5, 6], [7, 8, 9]], axis=1, keepdims=True)
call("trace", [[1, 2], [3, 4], [5, 6]])
A = normal((5, 6, 3)) + 0.5
for name in ["std", "var"]:
    mean = np.mean(A, axis=1, keepdims=True)
    call("mean", A, axis=1, keepdims=True, out=np.zeros((5, 1, 3)))
    call(name, A, axis=1, keepdims=True, out=np.zeros((5, 1, 3)), mean=mean)
    call(name, A, axis=1, mean=mean)
    call(name, A, axis=1, where=A > 0.5, mean=np.mean(A, axis=1, keepdims=True, where=A > 0.5))
    call(name, A, axis=1, where=A > 0.5)
    call(name, A, axis=(0, 2), mean=np.mean(A, axis=(0, 2), keepdims=True))
    call(name, A, mean=np.mean(A, keepdims=True))

# --- TestBoolArray -------------------------------------------------------------------------

t = np.array([True] * 41)[1:]
f = np.array([False] * 41)[1:]
o = np.array([False] * 42)[2:]
for a in [t, f, o]:
    call("all", a.copy())
    call("any", a.copy())
for i in list(range(9, 7000, 507)) + [7, 13]:
    for value, name in [(False, "any"), (True, "all")]:
        d = np.array([value] * 100)
        d[i % 100] = not value
        call(name, d)
        call(name, np.packbits(d))

# --- TestStdVar ----------------------------------------------------------------------------

A = np.array([1, -1, 1, -1])
for name in ["var", "std"]:
    call(name, A)
    call(name, A, ddof=1)
    call(name, A, ddof=2)
    call(name, A, correction=1)
    call(name, A, ddof=1, correction=0)
    call(name, A, ddof=1, correction=1)
    call(name, 1)
    call(name, 1j)
    call(name, np.array([1, 1j, -1, -1j]))
for name in ["std", "var", "mean"]:
    call(name, np.arange(10), out=np.array(0.0))

# --- TestIsclose, TestAllclose -------------------------------------------------------------

atol, rtol = 1e-8, 1e-5
arr = np.array([100, 1000])
aran = np.arange(125).reshape((5, 5, 5))
all_close = [
    ([1, 0], [1, 0]),
    ([atol], [0]),
    ([1], [1 + rtol + atol]),
    (arr, arr + arr * rtol),
    (arr, arr + arr * rtol + atol),
    (arr, arr + arr * rtol + atol * 2),
    (aran, aran + aran * rtol),
    (inf, inf),
    (inf, [inf]),
    ([inf, -inf], [inf, -inf]),
]
none_close = [
    ([inf, 0.0], [1.0, inf]),
    ([inf, -inf], [1.0, 0.0]),
    ([inf, inf], [1.0, -inf]),
    ([inf, inf], [1.0, 0.0]),
    ([nan, 0.0], [nan, -inf]),
    ([-inf, 0.0], [inf, 0.0]),
    ([nan, 0.0], [nan, 0.0]),
    ([atol * 2], [0]),
    ([1], [1 + rtol + atol * 2]),
    (aran, aran + rtol * 1.1 * aran + atol * 1.1),
    (aran, aran + aran * atol + atol * 2),
    (np.array([inf, 1]), np.array([0, inf])),
]
some_close = [
    ([inf, 0.0], [inf, atol * 2]),
    ([atol, 1.0, 1e6 * (1 + 2 * rtol) + atol], [0.0, nan, 1e6]),
    (np.arange(3), [0.0, 1.0, 2.1]),
    (nan, [nan, nan, nan]),
    ([0], [atol, inf, -inf, nan]),
    (0, [atol, inf, -inf, nan]),
]
for x, y in all_close + none_close + some_close:
    call("isclose", x, y)
    call("allclose", x, y)
    call("isclose", x, y, equal_nan=True)
x = np.array([2.1, 2.1, 2.1, 2.1, 5, nan])
y = np.array([2, 2, 2, 2, nan, 5])
call("isclose", x, y, rtol=[1e-8, 1e-8, 0.06, 0.04, 1.0, 1.0], atol=[0.11, 0.09, 1e-8, 1e-8, 1.0, 1.0])
call("isclose", x, y, atol=np.array([1e-8, 1e-8]))
call("isclose", x, y, rtol=np.array([1e-5, 1e-5]))
below_one = float(1.0 - np.finfo("f8").eps)
f32 = np.array(below_one, "f4")
call("isclose", f32, below_one, atol=0, rtol=0)
call("isclose", f32, np.float32(0), atol=below_one)
call("isclose", f32, 2, atol=0, rtol=below_one / 2)
call("isclose", f32, np.float64(below_one), atol=0, rtol=0)
call("isclose", f32, np.float32(0), atol=np.float64(below_one))
call("isclose", f32, 2, atol=0, rtol=np.float64(below_one / 2))
x = np.array([2.3, 3.6, 4.4, nan])
y = np.array([2, 3, 4, nan])
call("allclose", x, y, atol=[0.31, 0.0, 0.0, 1.0], rtol=[0.0, 0.21, 0.11, 1.0], equal_nan=True)
call("allclose", x, y, atol=0.1, rtol=0.1, equal_nan=True)
call("allclose", [1.0, 2.0, nan], [1.0, 2.0, nan], atol=[1, 1, 1], equal_nan=True)
call("isclose", nan, nan, equal_nan=True)
call("isclose", np.array([1.0, nan]), np.array([1.0, nan]), equal_nan=True)
for x, y in [(1, 1), (inf, -inf), (0, inf)]:
    call("isclose", x, y)
min_int = np.array([np.iinfo(np.int_).min])
call("allclose", min_int, min_int)
a = np.array([1, 2, 3])
for i, j in itertools.product(np.array([inf, nan, 1]), repeat=2):
    call("isclose", a, a, atol=i, rtol=j)

# --- TestArrayComparisons --------------------------------------------------------------------

b1 = np.array([1, 2, nan])
pairs = [(b1, b1), (b1, b1.copy()), (b1, np.array([nan, 2, 1])), (b1, np.array([1, 2, inf]))]
b4 = np.array(nan)
pairs += [(b4, b4), (b4, b4.copy())]
md1 = np.array([[0, 1], [nan, 1]])
pairs += [(md1, md1), (md1, md1.copy())]
cplx = np.array([nan + nan * 1j])
pairs += [(cplx, cplx), (np.complex64(1, nan), np.complex64(nan, 1))]
for x, y in pairs:
    call("array_equal", x, y)
    call("array_equal", x, y, equal_nan=False)
    call("array_equal", x, y, equal_nan=True)
for x, y in [
    ([1, 2], [1, 2]), ([1, 2], [1, 2, 3]), ([1, 2], [3, 4]), ([1, 2], [1, 3]), ([1, 1], [1]), ([1, 1], [[1], [1]]),
    ([1, 2], [2]), ([1, 2], [[1], [2]]), ([1, 2], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
]:  # fmt: skip
    call("array_equiv", np.array(x), np.array(y))

# --- test_multiarray.py: TestArgmaxArgminCommon ------------------------------------------------

sizes = [(), (3,), (3, 2), (2, 3), (3, 3), (2, 3, 4), (4, 3, 2), (1, 2, 3, 4), (2, 3, 4, 1), (3, 4, 1, 2), (4, 1, 2, 3), (64,), (128,)]  # fmt: skip
for size in sizes:
    for axis in [*range(-len(size), len(size)), None]:
        for name in ["argmax", "argmin"]:
            arr = normal(size)
            for a in [arr, arr.T]:
                call(name, a, axis=axis, keepdims=True)
                shape = np.argmax(a, axis=axis, keepdims=True).shape
                call(name, a, axis=axis, keepdims=True, out=np.empty(shape, "l"))
                call(name, a, axis=axis, keepdims=True, out=np.empty(shape[::-1], "l").T)
                if size:
                    wrong = list(shape)
                    wrong[axis or 0] = 2
                    call(name, a, axis=axis, keepdims=True, out=np.empty(wrong, "l"))
a = normal((2, 3, 2, 3, 2))
for axis in range(5):
    for name in ["argmax", "argmin", "max", "min"]:
        call(name, a, axis=axis)
for name in ["argmax", "argmin"]:
    for shape in [11, (2, 5), (1, 10), 10]:
        call(name, np.ones((10, 5)), axis=-1, out=np.ones(shape, np.int_))
    call(name, np.ones((4, 256)), axis=0, out=np.zeros(256, np.intp))
    d = np.full(603, "0" if name == "argmin" else "", "<U9")
    d[594 if name == "argmax" else 600] = "as" if name == "argmax" else "!"
    call(name, d)
    call(name, np.eye(5) if name == "argmax" else -np.eye(5), axis=0, out=np.empty(5, "i2"))

# --- TestArgmax, TestArgmin ----------------------------------------------------------------------

unsigned = [
    [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    [3, 3, 3, 3, 2, 2, 2, 2],
    [0, 1, 2, 3, 4, 5, 6, 7],
    [7, 6, 5, 4, 3, 2, 1, 0],
]
signed = unsigned + [[1, 2, 3, 4, -4, -3, -2, -1], [1, 2, 3, 4, -1, -2, -3, -4]]
with_nan = [[0, 1, 2, 3, nan], [0, 1, 2, nan, 3], [nan, 0, 1, 2, 3], [nan, 0, nan, 2, 3]]
with_nan += [[1] * (n * 5 - 1) + [nan] for n in [2, 4, 8, 16, 32]]
arrays = [np.array(d, t) for d in unsigned for t in "BHIL"]
arrays += [np.array(d, t) for d in signed for t in "bhilfd"]
arrays += [np.array(d, t) for d in with_nan for t in "fd"]
C = complex
arrays += [
    np.array(d)
    for d in [
        [0, 1, 2, 3, C(0, nan)], [0, 1, 2, 3, C(nan, 0)], [0, 1, 2, C(nan, 0), 3], [0, 1, 2, C(0, nan), 3],
        [C(0, nan), 0, 1, 2, 3], [C(nan, nan), 0, 1, 2, 3], [C(nan, 0), C(nan, 2), C(nan, 1)],
        [C(nan, nan), C(nan, 2), C(nan, 1)], [C(nan, 0), C(nan, 2), C(nan, nan)], [C(0, 0), C(0, 2), C(0, 1)],
        [C(1, 0), C(0, 2), C(0, 1)], [C(1, 0), C(0, 2), C(1, 1)],
        [False, False, False, False, True], [False, False, False, True, False], [True, False, False, False, False],
        [True, False, True, False, False], [True, True, True, True, False], [True, True, True, False, True],
        [False, True, True, True, True], [False, True, False, True, True],
    ]
]  # fmt: skip
arrays += [np.array([1, 2**n - 1, -(2**n)], t) for n, t in [(7, "b"), (15, "h"), (31, "i"), (63, "l")]]
arrays += [np.array([1, -(2**n), 1 - 2**n, 2**n - 1], t) for n, t in [(7, "b"), (15, "h"), (31, "i"), (63, "l")]]
for a in arrays:
    for name in ["argmax", "argmin", "max", "min"]:
        call(name, a)
        if name.startswith("arg"):
            call(name, np.repeat(a, 129))
            padding = np.repeat(np.min(a) if name == "argmax" else np.max(a), 513)
            call(name, np.concatenate([a, padding]))

# --- TestStats -------------------------------------------------------------------------------------

rmat = normal((4, 5))
cmat = rmat + 1j * rmat
for name in ["mean", "var", "std"]:
    for x in [np.float16(1.0), 1, 1.0, 1 + 0j]:
        call(name, np.array([x]))
    for axis in [0, 1, None]:
        call(name, np.eye(3), axis=axis, keepdims=True)
        for a in [rmat, cmat, cmat.astype("F"), np.stack([cmat] * 3)]:
            call(name, a, axis=axis)
        for ddof in [1, 2, 5, 6] if name != "mean" else []:
            call(name, rmat, axis=axis, ddof=ddof)
        call(name, np.zeros((0, 3)), axis=axis)
    call(name, np.stack([cmat] * 3), axis=-1)
    call(name, cmat.astype(">c16"))
    for shape in [3, 2, (2, 2)]:
        call(name, np.eye(3), axis=1, out=np.empty(shape))
    for c in "bBhHiIlLqQefdgFDG":
        call(name, np.eye(3, dtype=c), axis=1)
        call(name, np.eye(3, dtype=c))
    for c in "efdg":
        call(name, np.eye(3), axis=1, dtype=np.dtype(c))
        call(name, np.eye(3), dtype=np.dtype(c))
    call(name, np.arange(10), axis=2)
call("mean", np.ones(3000, "e") * 1000)
a = np.arange(16).reshape((4, 4))
full = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]], bool)
partial = np.array([[False], [True], [True], [False]])
b = np.arange(25).reshape((5, 5))
full_b = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 1, 0], [1, 1, 0, 0, 1], [0, 1, 1, 0, 1], [1, 0, 1, 1, 0]], bool)
partial_b = np.array([[False], [True], [True], [False], [True]])
for name in ["mean", "var", "std"]:
    for x, f, p in [(a, full, partial), (b, full_b, partial_b)]:
        for axis in [0, 1]:
            for where in [np.array(True), f, p]:
                call(name, x, axis=axis, where=where)
        call(name, x, where=np.array(False))
    call(name, np.arange(16).reshape((2, 2, 4)), axis=2, where=np.array([False, True, True, False]))

# --- TestMethods -------------------------------------------------------------------------------------

a = np.array([[True, False, True], [False, False, False], [True, True, True]])
for name in ["all", "any"]:
    for where in [
        np.array([[True, False, True], [False, False, False], [True, False, True]]),
        np.array([[False, True, False], [True, True, True], [False, False, False]]),
        np.array([[False], [False], [True]]), np.array([[False], [True], [False]]), np.array(False),
    ]:  # fmt: skip
        for axis in [0, None]:
            call(name, a, axis=axis, where=where)
    call(name, np.ones(3, "i8"))
for c in "hHiIfdFD":
    call("prod", np.array([1, 2, 10, 11, 6, 5, 4], c), axis=0)
    for axis in [0, -1]:
        call("prod", np.array([[1, 2, 3, 4], [5, 6, 7, 9], [10, 3, 4, 5]], c), axis=axis)
for a, decimals in [
    (np.array([1, 2, 3]), 0), (np.array([1.2, 1.5]), 0), (np.array(1.5), 0), (np.array([12.2, 15.5]), -1),
    (np.array([12.15, 15.51]), 1), (np.array([4.5 + 1.5j]), 0), (np.array([12.5 + 15.5j]), -1),
]:  # fmt: skip
    call("round", a, decimals=decimals)
    call("round", a, decimals=decimals, out=np.zeros_like(a))
for c in "BldD":
    call("round", np.arange(3, dtype=c), decimals=2)
    call("round", np.arange(12).astype(c).reshape(3, 4).T)
a = np.arange(12).reshape((3, 4))
b = np.arange(8).reshape((2, 2, 2))
for x in [a, b]:
    for offset in [0, 1, -1]:
        call("trace", x, offset=offset)
call("trace", b, axis1=0, axis2=2)
call("trace", b, axis1=1, axis2=2)
call("trace", b, offset=1, axis1=0, axis2=2)
call("trace", a, out=np.array(1))

# --- test_regression.py, test_ufunc.py, lib/tests/test_function_base.py ----------------------------------

call("argmax", np.arange(3, dtype=">f"))
call("max", np.arange(3, dtype=">f"))
call("cumsum", np.arange(10))
ba = [1, 2, 10, 11, 6, 5, 4]
ba2 = [[1, 2, 3, 4], [5, 6, 7, 9], [10, 3, 4, 5]]
for c in "bBhHiIfdFD":
    for name in ["cumsum", "cumprod"]:
        cumulative = {"cumsum": "cumulative_sum", "cumprod": "cumulative_prod"}[name]
        call(name, np.array(ba, c), axis=0)
        call(cumulative, np.array(ba, c), axis=0)
        for axis in [0, 1, -1]:
            call(name, np.array(ba2, c), axis=axis)
            call(cumulative, np.array(ba2, c), axis=axis)
arr = np.arange(8).reshape((2, 2, 2))
call("cumulative_sum", arr, axis=1, include_initial=True)
call("cumulative_prod", arr, axis=2, include_initial=True)
call("cumulative_sum", arr, axis=0, out=np.zeros((3, 2, 2), dtype=np.float64), include_initial=True)
call("cumulative_prod", np.array([2, 2]), include_initial=True)
call("cumulative_sum", arr)

g.save()
