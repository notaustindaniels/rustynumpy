"""Golden cases for the first half of `numpy.linalg`: equations, determinants and factorisations.

* `linalg_factor`: `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`: all types, memory layouts,
  shapes of stacks, special values, errors, and the matrices of `linalg/tests/test_linalg.py`.
* `linalg_random`: the same functions with random matrices of many sizes and condition numbers.
* `linalg_products`: `matrix_power`, `multi_dot`, `tensorsolve`, `tensorinv` and the array API's
  versions of functions of the main namespace.
* `linalg_object`: the products of arrays of Python objects, and the errors of the other functions.
* `linalg_datetime`: `qr`, the only function that takes dates and time spans.
* `linalg_gufuncs`: calls of `numpy.linalg._umath_linalg` with everything that ufuncs take.
* `linalg_mixed`: random combinations of shapes, types and memory layouts, and gufuncs whose operands
  share memory.

Results that LAPACK computes depend on the kernels of its BLAS in the last digits. Such cases have
an argument `tol`: the difference allowed relative to the largest element of the result. It is
`C * n * eps * cond`, the bound of the usual error analysis, where `cond` is the condition number of
the matrix (the largest one of a stack) and `n` its larger dimension. Cases without `tol` are exact.
"""

import itertools
import warnings

from golden import *  # must come before numpy
import numpy as np
from numpy import linalg
from numpy.lib.stride_tricks import as_strided
from numpy.linalg import _linalg, _umath_linalg

EPS = 2.0**-52
TYPES = "fdFD"
#: Constants `C` of the error bounds.
FACTORS = {"solve": 4, "inv": 4, "det": 4, "slogdet": 4, "cholesky": 4, "qr": 16, "lu": 4}


# --- matrices -----------------------------------------------------------------------------


def wide(a):
    a = np.asarray(a)
    return a.astype("D" if a.dtype.kind == "c" else "d")


def condition(a):
    """Largest condition number of the matrices in `a`; None if there is no finite one."""
    a = wide(a)
    if a.size == 0:
        return 1.0
    if not np.isfinite(a).all():
        return None
    with np.errstate(all="ignore"):
        s = linalg.svd(a, compute_uv=False)
        c = (s[..., 0] / s[..., -1]).max()
    return float(c) if c < 1e15 else None


def bound(name, a, result_type=None, cond=None):
    """The keyword argument `tol` of a case, if there is a bound."""
    a = np.asarray(a)
    n = max(a.shape[-2:])
    if cond is None:
        cond = condition(a[..., : a.shape[-2]] if name == "qr" else a)
    if cond is None:
        return {}
    tol = FACTORS[name] * max(n, 1) * EPS * cond
    if np.dtype(result_type or a.dtype).char in "fF":
        # The numbers are rounded to single precision at the end.
        tol += 2.0**-23
    return {"tol": tol}


def direct_bound(name, a):
    """The same for a call of a gufunc, which calculates in the precision of its loop. `a` is what the
    matrices are at the time of the call."""
    if name.startswith("cholesky"):
        # Only one triangle counts.
        half = np.tril(a) if name == "cholesky_lo" else np.triu(a)
        a = half + np.triu(half.conj().swapaxes(-1, -2), 1) + np.tril(half.conj().swapaxes(-1, -2), -1)
    cond = condition(a)
    if cond is None:
        return {}
    eps = 2.0**-23 if a.dtype.char in "fF" else EPS
    factor = FACTORS["qr" if name.startswith("qr") else "inv"]
    return {"tol": factor * max(a.shape[-2:]) * eps * cond}


def random(rng, dtype, shape):
    """Normally distributed numbers."""
    dtype = np.dtype(dtype)
    x = rng.standard_normal(shape)
    if dtype.kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return np.asarray(x).astype(dtype)


def unitary(rng, dtype, n):
    return linalg.qr(random(rng, "D" if np.dtype(dtype).kind == "c" else "d", (n, n)))[0]


def with_condition(rng, dtype, n, cond):
    """A square matrix whose singular values lie between 1 and `1 / cond`."""
    s = np.geomspace(1, 1 / cond, n)
    return ((unitary(rng, dtype, n) * s) @ unitary(rng, dtype, n)).astype(dtype)


def positive(rng, dtype, shape, shift=0.5):
    """Hermitian positive definite matrices."""
    x = random(rng, "D" if np.dtype(dtype).kind == "c" else "d", shape)
    a = x @ x.conj().swapaxes(-1, -2) / shape[-1] + shift * np.eye(shape[-1])
    return a.astype(dtype)


# --- calls --------------------------------------------------------------------------------


def without_tol(f):
    return lambda *args, tol=None, **kwargs: f(*args, **kwargs)


FUNCTIONS = {
    name: without_tol(getattr(linalg, name))
    for name in [
        "solve", "inv", "det", "slogdet", "cholesky", "qr", "matrix_power", "tensorsolve",
        "tensorinv", "outer", "cross", "matmul", "vecdot", "tensordot", "matrix_transpose",
        "diagonal", "trace",
    ]
}
FUNCTIONS["multi_dot"] = without_tol(linalg.multi_dot)
MODES = ["reduced", "complete", "r", "raw"]


def call(g, name, *args, **kwargs):
    return g.case(name, FUNCTIONS[name], *args, **kwargs)


def factor_all(g, a, only=None):
    """All functions of one square matrix or stack."""
    for name in only or ["inv", "det", "slogdet"]:
        call(g, name, a, **bound(name, a))


def factor():
    g = Golden("linalg", "linalg_factor", duplicates="skip")
    rng = g.rng

    # Types: the calculation is double, the result has the type of the operand.
    for dtype in ALL_NUMERIC + LONGLONGS:
        a = np.array([[2, 1], [1, 3]]).astype(dtype)
        if dtype.kind == "b":
            a = np.array([[True, True], [False, True]])
        factor_all(g, a)
        call(g, "cholesky", a, **bound("cholesky", a))
        call(g, "cholesky", a, upper=True, **bound("cholesky", a))
        for mode in MODES:
            call(g, "qr", a, mode=mode, **bound("qr", a))
        for other in "?ilefdFD":
            b = np.array([1, 0]).astype(other)
            call(g, "solve", a, b, **bound("solve", a, "d"))
    for dtype in ["O", "S2", "U2", "M8[s]", "m8[s]", "V8", "e"]:
        a = np.zeros((2, 2), dtype)
        for name in ["inv", "det", "slogdet", "cholesky", "qr"]:
            if name != "qr" or dtype[0] not in "OMm":
                call(g, name, a)
        call(g, "solve", a, np.ones(2))
        call(g, "solve", np.eye(2), a)

    # Memory layouts, of single matrices and of stacks.
    for dtype in TYPES + "l":
        base = rng.integers(-9, 10, (3, 3)) + np.diag([10, -20, 30])
        if np.dtype(dtype).kind == "c":
            base = base + 1j * rng.integers(-9, 10, (3, 3))
        base = base.astype(dtype)
        stack = np.stack([base, 2 * base.T])
        spd = positive(rng, dtype, (2, 3, 3)) if dtype != "l" else np.stack([base @ base.T] * 2)
        b = random(rng, dtype, (3, 2)) if dtype != "l" else rng.integers(-9, 10, (3, 2))
        for skip, matrices in [(("broadcast",), base), ((), stack)]:
            for a in layouts(matrices, skip=skip):
                factor_all(g, a)
                call(g, "solve", a, b, **bound("solve", a))
                call(g, "solve", a, b[:, 0], **bound("solve", a))
                call(g, "qr", a, **bound("qr", a))
                call(g, "qr", a[..., :2], mode="complete", **bound("qr", a[..., :2]))
                call(g, "qr", a[..., :2, :], mode="raw", **bound("qr", a[..., :2, :]))
        for a in layouts(spd):
            call(g, "cholesky", a, **bound("cholesky", a))
            call(g, "cholesky", a, upper=True, **bound("cholesky", a))
        for right in [b, b[:, 0], np.stack([b, -b])]:
            for x in layouts(right):
                call(g, "solve", base, x, **bound("solve", base))
        call(g, "det", np.asfortranarray(base), **bound("det", base))

    # Shapes of stacks.
    for dtype in "dF":
        a = random(rng, dtype, (2, 1, 3, 3)) + 4 * np.eye(3, dtype=dtype)
        factor_all(g, a)
        call(g, "cholesky", positive(rng, dtype, (2, 1, 3, 3)), **bound("cholesky", np.eye(3), dtype, 10))
        for mode in MODES:
            call(g, "qr", a, mode=mode, **bound("qr", a))
        for shape in [(3,), (3, 1), (3, 2), (4, 3, 2), (1, 4, 3, 2), (2, 1, 3, 2), (2, 4, 3, 1)]:
            call(g, "solve", a, random(rng, dtype, shape), **bound("solve", a))
            call(g, "solve", a[0, 0], random(rng, dtype, shape), **bound("solve", a[0, 0]))

    # Errors of shapes.
    for shape in [(), (3,), (0,), (2, 3), (3, 2), (0, 2), (2, 0), (4, 2, 3), (0, 2, 3)]:
        a = np.ones(shape)
        for name in ["inv", "det", "slogdet", "cholesky"]:
            call(g, name, a)
        call(g, "solve", a, np.ones(3))
        for mode in MODES:
            if len(shape) < 2 or 0 in shape:
                call(g, "qr", a, mode=mode)
    a = np.arange(8.0).reshape(2, 2, 2) + 1
    for shape in [(), (3,), (1, 2), (3, 2), (1, 3, 2), (3, 2, 2), (2, 0, 3), (0,), (0, 2), (2, 1, 1)]:
        call(g, "solve", a, np.ones(shape))
    for mode in ["", "R", "Reduced", "it's", "economical", "full\n"]:
        call(g, "qr", a, mode=mode)
        call(g, "qr", np.ones(3), mode=mode)
    for mode in ["f", "full", "e", "economic"]:
        call(g, "qr", np.ones(3), mode=mode)
        for x in [random(rng, "d", (3, 2)), random(rng, "F", (2, 2, 3))]:
            call(g, "qr", x, mode=mode, **bound("qr", x))

    # Empty matrices and stacks.
    for dtype in TYPES + "l":
        for shape in [(0, 0), (1, 0, 0), (2, 3, 0, 0), (0, 1, 1), (0, 3, 3), (3, 0, 2, 2)]:
            a = np.zeros(shape, dtype)
            factor_all(g, a, ["inv", "det", "slogdet", "cholesky"])
            call(g, "cholesky", a, upper=True)
            n = shape[-1]
            for tail in [(n,), (n, 0), (n, 2), (1, n, 3), (1, n, 0)]:
                call(g, "solve", a, np.zeros(tail, dtype))
        for shape in [(3, 0), (0, 3), (0, 0), (2, 3, 0), (2, 0, 3), (0, 3, 2), (0, 0, 0)]:
            for mode in MODES:
                call(g, "qr", np.zeros(shape, dtype), mode=mode)
    a = np.arange(8).reshape(2, 2, 2)
    b = np.arange(6).reshape(1, 2, 3)
    for x, y in [
        (a[:, 0:0, 0:0], b[:, 0:0, :]), (a[:, 0:0, 0:1], b), (a, b[:, 0:0, :]), (a[0:0], b[0:0]),
        (a[:, 0:0, 0:0], np.arange(2)[0:0]), (a[:, 0:0, 0:0], np.arange(3).reshape(1, 3)),
        (a, np.arange(6).reshape(1, 3, 2)), (a[0:0], np.arange(3).reshape(1, 3)[0:0]),
    ]:
        call(g, "solve", x.copy(), y.copy())

    # Exactly singular matrices, matrices that are not positive definite, signs of permutations.
    nan, inf = np.nan, np.inf
    for m in [
        [[0.0]], [[-0.0]], [[0, 0], [0, 0]], [[1, 2], [2, 4]], [[1, 1], [1, 1]], [[0, 1], [0, 1]],
        [[1, 0], [0, 0]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2], [2, 1]], [[-1, 0], [0, 1]],
        [[-4.0]], [[4.0]], [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
    ]:
        for dtype in TYPES + "l":
            a = np.array(m, float).astype(dtype)
            factor_all(g, a, ["inv", "det", "slogdet", "cholesky"])
            call(g, "cholesky", a, upper=True)
            call(g, "solve", a, np.ones(len(a), dtype), **bound("solve", a))
            stack = np.stack([np.eye(len(a), dtype=dtype), a, 2 * np.eye(len(a), dtype=dtype)])
            factor_all(g, stack, ["inv", "det", "cholesky"])
    for p in itertools.permutations(range(4)):
        a = np.eye(4)[list(p)]
        factor_all(g, a)
        call(g, "slogdet", (1j * a).astype("F"))
        call(g, "det", (1j * a).astype("D"))
    x = np.zeros([4, 4, 2, 2])
    x[1::2] = [[1, 2], [3, 4]]
    x[1, 0] = 1
    call(g, "inv", x[1::2])
    call(g, "solve", x[1::2], np.ones(2))
    x[1, 0] = [[1, 2], [3, 4]]
    call(g, "inv", x[1::2], **bound("inv", x[1::2]))

    # Numbers that are not finite, and overflow. BLAS decides where NaN and inf spread to in larger
    # results, so these are the small cases in which there is no choice. Left out are two results
    # of complex matrices with an infinite element: the quotient by a negative infinity, whose zeros
    # have other signs, and a logarithm that is inf in the port and NaN in OpenBLAS, which multiplies
    # by the complex number -1 where the port subtracts.
    for m in [
        [[nan]], [[inf]], [[-inf]], [[nan, 1], [1, 1]], [[1, nan], [1, 1]], [[1, 1], [1, nan]],
        [[inf, 1], [1, 1]], [[1, inf], [1, 1]], [[1, 1], [1, inf]],
    ]:
        for dtype in TYPES:
            a = np.array(m, dtype)
            left_out = dtype in "FD" and m in ([[-inf]], [[1, inf], [1, 1]])
            factor_all(g, a, ["det"] if left_out else ["det", "slogdet"])
            if dtype in "fd" or len(a) == 1 and not left_out:
                call(g, "cholesky", a)
                factor_all(g, a, ["inv"])
                call(g, "solve", a, np.ones(len(a), dtype))
    for scale in [1e200, 1e-200, 1e160, 1e-160, 1e30, 1e-30, 1e-320]:
        for dtype in TYPES:
            with np.errstate(all="ignore"):
                a = (scale * np.eye(2)).astype(dtype)
            if not np.isfinite(a).all():
                continue
            t = {"tol": 1e-12} if dtype in "dD" else {"tol": 2.0**-22}
            call(g, "det", a, **t)
            call(g, "slogdet", a, **t)
            if scale not in (1e-320, 1e-200):
                call(g, "inv", a, **t)
                call(g, "cholesky", a, **t)
            call(g, "qr", a, **t)

    # The matrices of test_linalg.py that are not covered above.
    square = [
        ([[1.0, 2.0], [3.0, 4.0]], [2.0, 1.0]),
        ([[1.0, 2.0], [3.0, 4.0]], [[2.0, 1.0, 4.0], [3.0, 4.0, 6.0]]),
        ([[1.0 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]], [2.0 + 1j, 1.0 + 2j]),
        ([[1.0 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]], [[2 + 1j, 1 + 2j, 1 + 3j], [1 - 2j, 1 - 3j, 1 - 6j]]),
    ]
    for m, v in square:
        m, v = np.array(m), np.array(v)
        for dtype in "fd" if m.dtype.kind == "f" else "FD":
            a, b = m.astype(dtype), v.astype(dtype)
            for x in [a, np.array([a, 2 * a, 3 * a]), np.array([a] * 6).reshape((3, 2) + a.shape)]:
                factor_all(g, x)
                call(g, "solve", x, b, **bound("solve", x))
                for step in [3, -4]:
                    big = np.full(x.shape[:-1] + (x.shape[-1] * abs(step),), 7, dtype)
                    big[..., ::step] = x
                    call(g, "inv", big[..., ::step], **bound("inv", x))
                    call(g, "solve", big[..., ::step], b, **bound("solve", x))
    one = np.array([[5.0]])
    for strides in [(0, 8), (8, 0), (0, 0)]:
        a = as_strided(one, strides=strides)
        factor_all(g, a, ["inv", "det", "slogdet", "cholesky"])
        call(g, "solve", a, as_strided(np.array([2.0]), strides=(0,)))
        call(g, "qr", a, **bound("qr", a))
    a = np.array([[1, 2], [3, 4], [5, 6]])
    for x in [a, a.T, a[:2], 1 + 1j * a]:
        for dtype in "fd" if x.dtype.kind == "i" else "FD":
            for mode in MODES:
                call(g, "qr", x.astype(dtype), mode=mode, **bound("qr", x, dtype))
    call(g, "cholesky", np.array([[1 + 0j, 0 - 2j], [0 + 2j, 5 + 0j]]), **bound("cholesky", np.eye(2), "D", 40))
    # Only one triangle is used, and only the real part of the diagonal.
    a = np.array([[4 + 9j, 50 + 1j, 60], [2 + 2j, 9 - 7j, 70j], [1 - 2j, 3j, 25]])
    for dtype in "FD":
        call(g, "cholesky", a.astype(dtype), tol=1e-6 if dtype == "F" else 1e-14)
        call(g, "cholesky", a.conj().T.astype(dtype), upper=True, tol=1e-6 if dtype == "F" else 1e-14)
    a = np.array([[5.7998084, -2.1825367], [-2.1825367, 9.85910595]], ">f8")
    call(g, "cholesky", a, **bound("cholesky", a))
    g.save()


# --- random matrices ----------------------------------------------------------------------


def random_matrices():
    g = Golden("linalg", "linalg_random", duplicates="skip")
    rng = g.rng
    for dtype in TYPES:
        # Sizes around those at which the factorisations change their method: 4, 8, 16, 32.
        for n in [1, 2, 3, 4, 5, 8, 9, 17, 33]:
            if dtype in "fF" and n > 9:
                continue
            a = random(rng, dtype, (n, n))
            factor_all(g, a)
            call(g, "solve", a, random(rng, dtype, n), **bound("solve", a))
            call(g, "solve", a, random(rng, dtype, (n, 3)), **bound("solve", a))
            spd = positive(rng, dtype, (n, n))
            call(g, "cholesky", spd, upper=n % 2 == 0, **bound("cholesky", spd))
            for shape in [(n, n), (n, n // 2 + 1), (n // 2 + 1, n)]:
                x = random(rng, dtype, shape)
                for mode in rng.choice(MODES, 2 if n < 16 else 1, replace=False):
                    call(g, "qr", x, mode=str(mode), **bound("qr", x))
        for cond in [1e3, 1e6, 1e9, 1e12]:
            for n in [2, 5, 11]:
                if dtype in "fF" and cond > 1e6:
                    # Rounding to single precision makes another matrix.
                    cond = 1e6
                a = with_condition(rng, dtype, n, cond) * 10.0 ** int(rng.integers(-5, 6))
                a = a.astype(dtype)
                factor_all(g, a)
                call(g, "solve", a, random(rng, dtype, n), **bound("solve", a))
                call(g, "qr", a, **bound("qr", a))
                u = unitary(rng, dtype, n)
                spd = ((u * np.geomspace(1, 1 / min(cond, 1e10), n)) @ u.conj().T).astype(dtype)
                if dtype in "dD":
                    call(g, "cholesky", spd, **bound("cholesky", spd))
        for n in [2, 3, 6]:
            shape = tuple(int(k) for k in rng.integers(1, 4, 2))
            a = random(rng, dtype, (*shape, n, n)) + 2 * np.eye(n, dtype=dtype)
            for x in layouts(a, only=["F", "reversed", "strided"]):
                factor_all(g, x)
                call(g, "solve", x, random(rng, dtype, (shape[1], n, 2)), **bound("solve", x))
                call(g, "qr", x[..., 1:, :], **bound("qr", x[..., 1:, :]))
    g.save()


# --- products and tensors -----------------------------------------------------------------


def chain_order(arrays):
    s, m = _linalg._multi_dot_matrix_chain_order(arrays, return_costs=True)
    return np.triu(s, 1), np.triu(m)


def products():
    g = Golden("linalg", "linalg_products", duplicates="skip")
    rng = g.rng

    # matrix_power
    shift = np.eye(4)[[3, 0, 1, 2]]
    for dtype in ALL_NUMERIC:
        a = shift.astype(dtype)
        for n in range(4):
            call(g, "matrix_power", a, 2**100 + 2**10 + 2**5 + n)
            call(g, "matrix_power", a, n)
            call(g, "matrix_power", np.stack([a, a @ a]), n)
        for n in [-1, -2, -3, -7]:
            call(g, "matrix_power", a, n)
        call(g, "matrix_power", np.array([[1, 0], [0, 0]]).astype(dtype), -1)
        for bad in [np.ones(1, dtype), np.ones((2, 1), dtype), np.ones((4, 3, 2), dtype)]:
            call(g, "matrix_power", bad, 1)
        m = rng.integers(0, 3, (3, 3)).astype(dtype)
        for x in layouts(m, skip=["unaligned"]):
            for n in [0, 1, 2, 3, 5]:
                call(g, "matrix_power", x, n)
    call(g, "matrix_power", rng.integers(-9, 9, (3, 3)), 50)
    call(g, "matrix_power", np.zeros((0, 0)), 0)
    call(g, "matrix_power", np.zeros((0, 0)), 3)
    call(g, "matrix_power", np.zeros((2, 0, 0)), -2)
    call(g, "matrix_power", np.zeros((0, 2, 2), "F"), 5)
    for dtype in "dD":
        a = random(rng, dtype, (4, 4)) / 2 + np.eye(4)
        c = condition(a)
        for n in [2, 3, 5, 8, -1, -2, -3, -6]:
            # Every product may amplify the errors by the condition number.
            tol = 40 * EPS * c ** min(abs(n), 3) * abs(n)
            call(g, "matrix_power", a, n, tol=tol)

    # multi_dot: small integers, so that the results are exact in any order.
    def matrix(*shape, dtype="d"):
        return rng.integers(-4, 5, shape).astype(dtype)

    chains = [
        [(6, 2), (2, 6)], [(6, 2), (2, 6), (6, 2)], [(6, 2), (2, 6), (6, 2), (2, 1)],
        [(2,), (2, 6), (6, 2), (2, 2)], [(6, 2), (2, 6), (6, 2), (2,)], [(2,), (2, 6), (6, 2), (2,)],
        [(2,), (2, 6), (6,)], [(2,), (2, 3), (3, 4)], [(4, 2), (2, 3), (3,)], [(3,), (3,)],
        [(3,), (3, 2)], [(), (3, 2)], [(2, 2, 3), (3,)], [(3, 5), (5, 2), (2, 4), (4, 1), (1, 3), (3, 2)],
        [(2, 0), (0, 3), (3, 2)], [(0, 2), (2, 3), (3, 0), (0, 4)],
        # Errors
        [], [(3, 3)], [(2, 3), (2, 3)], [(2, 3), (2, 3), (3, 2)], [(2, 2), (2,), (2, 2)],
        [(2, 2, 2), (2, 2), (2, 2)], [(2, 2), (2, 2), (2, 2, 2)], [(), (2, 2), (2, 2)],
        [(2, 2), (2, 2), ()], [(2, 3), (3, 4), (5, 2), (2, 2)], [(0,), (0, 2), (2, 2)],
    ]
    for shapes in chains:
        arrays = [matrix(*s) for s in shapes]
        result = call(g, "multi_dot", arrays)
        if len(arrays) > 3 and all(a.ndim == 2 for a in arrays):
            g.case("chain_order", chain_order, arrays)
        if result is None:
            continue
        for shape in {
            np.shape(result), tuple(np.atleast_2d(result).shape), tuple(np.atleast_2d(result).T.shape),
        }:
            call(g, "multi_dot", arrays, out=np.zeros(shape), mutates="out")
        call(g, "multi_dot", arrays, out=np.zeros(np.shape(result), "f"), mutates="out")
    sizes = [30, 35, 15, 5, 10, 20, 25]
    g.case("chain_order", chain_order, [np.zeros(s, "?") for s in itertools.pairwise(sizes)])
    for _ in range(40):
        k = int(rng.integers(4, 8))
        sizes = [int(n) for n in rng.integers(1, 7, k + 1)]
        g.case("chain_order", chain_order, [np.zeros(s, "?") for s in itertools.pairwise(sizes)])
    for types in ["bhd", "ffd", "fFf", "iil", "???", "eee", "dldl", "FfFf"]:
        shapes = [(2, 3), (3, 4), (4, 2), (2, 3)][: len(types)]
        call(g, "multi_dot", [abs(matrix(*s)).astype(t) for s, t in zip(shapes, types)])
    for layout in ["F", "reversed", "strided", "transposed", "byteswapped"]:
        arrays = [matrix(3, 3) for _ in range(4)]
        arrays = [next(iter(layouts(a, only=[layout])), a) for a in arrays]
        call(g, "multi_dot", arrays)
        call(g, "multi_dot", arrays[:3])

    # tensorsolve and tensorinv
    def tensor(shape, size, dtype="d"):
        return (random(rng, dtype, (size, size)) + 3 * np.eye(size, dtype=dtype)).reshape(shape)

    def flat(a, size):
        return np.reshape(a, (size, size))

    for dtype in TYPES:
        for shape, size, b in [
            ((2, 3, 6), 6, (2, 3)), ((3, 4, 4, 3), 12, (3, 4)), ((6, 3, 2), 6, (6,)), ((6, 6), 6, (6,)),
            ((2, 3, 3, 2), 6, (2, 3)), ((1, 1), 1, (1, 1)), ((1, 1), 1, (1, 1, 1)), ((1, 1), 1, ()),
        ]:
            a = tensor(shape, size, dtype)
            x = random(rng, dtype, b)
            call(g, "tensorsolve", a, x, **bound("solve", flat(a, size)))
    a = tensor((2, 3, 6), 6).transpose(0, 2, 1).copy()
    call(g, "tensorsolve", a, np.ones((2, 3)), axes=(1,), **bound("solve", flat(a.transpose(0, 2, 1), 6)))
    a = tensor((6, 2, 3), 6).transpose(1, 0, 2).copy()
    call(g, "tensorsolve", a, np.ones(6), axes=(0, 2), **bound("solve", flat(a.transpose(1, 0, 2), 6)))
    call(g, "tensorsolve", np.eye(2 * 3 * 4).reshape(2 * 3, 4, 2, 3, 4), matrix(6, 4))
    ones = np.ones
    for a, b, kw in [
        (ones((4, 6, 8, 2)), ones((4, 6)), {}), (ones((3, 3, 2)), ones((3, 3)), {"axes": (0, 2)}),
        (ones((2, 2)), ones(2), {"axes": (5,)}), (ones((2, 2)), ones(2), {"axes": (-1,)}),
        (ones((2, 2)), ones(2), {}), (ones((2, 2)), ones((2, 2)), {}), (ones((2, 2)), ones((2, 2, 2)), {}),
        (np.zeros((0, 3, 3, 0)), ones((0, 3)), {}), (np.eye(2), ones(2), {"axes": ()}),
        (np.eye(2), ones(3), {}), (np.eye(2, dtype="e"), ones(2), {}), (np.eye(2, dtype="l"), ones(2, "l"), {}),
        (ones(()), ones(()), {}), (ones(1), ones(()), {}), (np.eye(4).reshape(2, 2, 2, 2), ones((2, 2)), {"axes": (1, 1)}),
    ]:
        call(g, "tensorsolve", a, b, **kw)
    for shape, ind in [
        ((4, 6, 8, 3), 2), ((24, 8, 3), 1), ((24, 24), 1), ((2, 2, 2, 3, 24), 4), ((4, 6, 8, 3), 0),
        ((4, 6, 8, 3), -2), ((4, 6, 8, 3), 1), ((4, 6, 8, 3), 3), ((4, 6, 8, 3), 4), ((4, 6, 8, 3), 9),
        ((4, 6, 8, 3), None),
    ]:
        kw = {} if ind is None else {"ind": ind}
        call(g, "tensorinv", np.eye(24).reshape(shape), **kw)
    for shape, ind in [((4, 6, 8, 2), 2), ((3, 3, 2), 1), ((1, 1), 5), ((1, 0), 1), ((0, 2), 1), ((0, 0), 1), ((), 1), ((1,), 1)]:
        call(g, "tensorinv", np.ones(shape), ind=ind)
    for dtype in TYPES:
        a = tensor((2, 3, 3, 2), 6, dtype)
        call(g, "tensorinv", a, **bound("inv", flat(a, 6)))
        call(g, "tensorinv", a.reshape(6, 2, 3), ind=1, **bound("inv", flat(a, 6)))

    # The array API's versions of functions of the main namespace. The functions themselves are
    # tested where they are defined.
    x = np.arange(60).reshape(3, 4, 5)
    for a in [x, x[0], x[0, 0], x[0, 0, 0], x.astype("f"), x[:0]]:
        a = np.array(a)
        call(g, "matrix_transpose", a)
        for offset in [0, 1, -2, 7]:
            call(g, "diagonal", a, offset=offset)
            call(g, "trace", a, offset=offset)
        call(g, "trace", a, dtype=np.dtype("e"))
    u, v = np.arange(9).reshape(3, 3), np.arange(9).reshape(3, 3) + 1
    for a, b in [(u, v), (u[0], v[1]), (u[:, 1:].copy(), v[:, 1:].copy()), (u[0], v), (u.astype("F"), v)]:
        a, b = a.copy(), b.copy()
        call(g, "cross", a, b)
        for axis in [0, 1, -2, 2]:
            call(g, "cross", a, b, axis=axis)
            call(g, "vecdot", a, b, axis=axis)
        call(g, "vecdot", a, b)
        call(g, "matmul", a, b)
        call(g, "outer", a, b)
        call(g, "outer", a[..., 0].copy(), b[..., 0].copy())
        call(g, "tensordot", a, b)
        for axes in [0, 1, (0, 0), ([0, 1], [1, 0]), (0, 1), 3]:
            call(g, "tensordot", a, b, axes=axes)
    g.save()


def objects():
    g = Golden("linalg", "linalg_object", duplicates="skip")
    a = np.array([[1, 2], [3, 10**20]], object)
    b = np.array([[0.5, 1], [2, True]], object)
    for n in range(6):
        call(g, "matrix_power", a, n)
        call(g, "matrix_power", b, n)
    call(g, "matrix_power", a, -1)
    call(g, "matrix_power", np.stack([a, b]), 2)
    call(g, "matrix_power", np.stack([a, b]), 0)
    for arrays in [[a, b], [a, b, a], [a, b, a, b], [a[0], b, a, b[:, 0]], [a, np.eye(2), b]]:
        call(g, "multi_dot", arrays)
    call(g, "outer", a[0], b[0])
    call(g, "matmul", a, b)
    call(g, "vecdot", a, b)
    call(g, "tensordot", a, b)
    call(g, "matrix_transpose", a)
    call(g, "diagonal", a)
    call(g, "trace", a)
    call(g, "cross", np.array([1, 2, 10**20], object), np.array([4, 5, 6], object))
    call(g, "tensorsolve", a, b[0])
    call(g, "tensorinv", a, ind=1)
    # Only `qr` converts without a rule for casts.
    call(g, "qr", b, **bound("qr", b.astype("d")))
    g.save()

    g = Golden("linalg", "linalg_datetime", duplicates="skip")
    for dtype in ["M8[s]", "m8[s]"]:
        a = np.array([[3, 0], [0, 4]], dtype)
        for mode in MODES:
            call(g, "qr", a, mode=mode)
    g.save()


# --- gufuncs ------------------------------------------------------------------------------


def ufunc(name, *args, **kwargs):
    return getattr(_umath_linalg, name)(*args, **kwargs)


def raising(name, *args):
    """A call that raises a FloatingPointError for every floating point error."""
    with np.errstate(all="raise"):
        return getattr(_umath_linalg, name)(*args)


def describe(name):
    f = getattr(_umath_linalg, name)
    return f.__name__, f.nin, f.nout, f.signature, f.types, repr(f), f.identity


def gufuncs():
    g = Golden("linalg", "linalg_gufuncs", duplicates="skip")
    rng = g.rng
    names = [
        "slogdet", "det", "solve", "solve1", "inv", "cholesky_lo", "cholesky_up", "qr_r_raw",
        "qr_reduced", "qr_complete",
    ]

    def run(name, *args, mutates=(), **kwargs):
        if name == "qr_r_raw":
            mutates = (0, *mutates)
        g.case("gufunc", ufunc, name, *args, mutates=[m + 1 if m == 0 else m for m in mutates], **kwargs)

    for name in names:
        g.case("describe", describe, name)
    base = np.array([[4.0, 1], [1, 3]])
    square = ["slogdet", "det", "inv", "cholesky_lo", "cholesky_up"]
    tol = {"tol": 2e-15}
    call_ = without_tol(ufunc)

    def close(name, *args, **kwargs):
        mutates = kwargs.pop("mutates", ())
        single = any(np.asarray(a).dtype.char in "fFebBhH?" for a in args)
        t = {"tol": 1e-6} if single else tol
        g.case("gufunc", call_, name, *args, mutates=mutates, **kwargs, **t)

    # Types: the single precision loops really compute in single precision.
    for dtype in ALL_NUMERIC:
        a = base.astype(dtype) if dtype.kind != "b" else np.array([[True, False], [True, True]])
        for name in square:
            close(name, a)
        close("solve", a, np.eye(2))
        close("solve", a, np.eye(2, dtype="f"))
        close("solve1", a, np.ones(2, dtype))
        x = np.array([[3, 1], [4, 1]]).astype(dtype)
        close("qr_r_raw", x, mutates=1)
    for dtype in ["O", "U1", "M8[s]", "V4"]:
        g.case("gufunc", ufunc, "inv", np.zeros((2, 2), dtype))
        g.case("gufunc", ufunc, "solve", np.zeros((2, 2), dtype), np.eye(2))

    # Core dimensions
    for shape in [(), (3,), (2, 3), (4, 3, 2)]:
        for name in square:
            g.case("gufunc", ufunc, name, np.ones(shape))
    for a, b in [((2, 2), (3, 2)), ((2, 3), (2, 2)), ((2, 2), (2,)), ((2, 2), ()), ((3, 2, 2), (2, 2, 2))]:
        g.case("gufunc", ufunc, "solve", np.ones(a), np.ones(b))
        g.case("gufunc", ufunc, "solve1", np.ones(a), np.ones(b))
    for shape in [(2, 3), (3, 2), (2, 2), (4, 3, 2), (0, 3), (3, 0), (2, 0, 0)]:
        k = min(shape[-2:])
        a = np.zeros(shape)
        a[...] = np.arange(1, 1 + shape[-1]) * (np.arange(shape[-2]) == 0)[:, None]
        for p in {k, k + 1, max(k - 1, 0), shape[-1]}:
            out = np.zeros((*shape[:-2], p))
            g.case("gufunc", call_, "qr_r_raw", a.copy(), out=out, mutates=(1, "out"), **tol)
        # Reflectors that do nothing: Q is a part of the identity.
        g.case("gufunc", ufunc, "qr_reduced", a, np.zeros((*shape[:-2], k)))
        g.case("gufunc", ufunc, "qr_complete", a, np.zeros((*shape[:-2], shape[-1])))
        g.case("gufunc", ufunc, "qr_complete", a, np.zeros((*shape[:-2], shape[-1] + 1)))
    m = random(rng, "D", (3, 4, 2))
    tau = _umath_linalg.qr_r_raw(m)
    close("qr_reduced", m, tau)
    close("qr_complete", m, tau)
    close("qr_reduced", m, tau[0])
    close("qr_complete", m[1], tau)

    # out, casting, order, axes, signature
    a = np.stack([base, 2 * base, base.T + 1])
    for out in layouts(np.zeros((3, 2, 2)), skip=["broadcast", "readonly"]):
        close("inv", a, out=out, mutates="out")
        close("cholesky_up", a, out=out, mutates="out")
        close("solve", a, np.eye(2), out=out, mutates="out")
    for out in layouts(np.zeros((3, 2)), skip=["broadcast", "readonly"]):
        close("solve1", a, np.ones(2), out=out, mutates="out")
    for out in [np.zeros((3, 2, 2), "f"), np.zeros((3, 2, 2), "D"), np.zeros((3, 2, 2), "l"),
                np.zeros((2, 2)), np.zeros((3, 3, 2, 2)), np.zeros((3, 2, 3)), np.zeros((1, 2, 2))]:
        g.case("gufunc", call_, "inv", a, out=out, mutates="out", tol=1e-6)
    x = a.copy()
    g.case("gufunc", call_, "inv", x, out=x, mutates=(1, "out"), **tol)
    x = np.zeros((4, 2, 2))
    x[...] = base
    g.case("gufunc", call_, "inv", x[:-1], out=x[1:], mutates=(1, "out"), **tol)
    g.case("gufunc", call_, "inv", x[1:], out=x[:-1], mutates=(1, "out"), **tol)
    x = base.copy()
    g.case("gufunc", call_, "solve", a, x, out=np.zeros((3, 2, 2)), mutates="out", **tol)
    g.case("gufunc", call_, "solve", base, x, out=x, mutates=(2, "out"), **tol)
    x = base.copy()
    g.case("gufunc", call_, "cholesky_lo", x, out=x.T, mutates=(1, "out"), **tol)
    for name in square[1:]:
        for signature in ["D->D", "f->f", "d->d", "F->F", "g->g", "l->l", "d->D"]:
            g.case("gufunc", call_, name, a, signature=signature, tol=1e-6)
    for axes in [[(0, 1), (0, 1)], [(-1, -2), (-2, -1)], [(1, 2), (2, 0)], [(0, 1)], [(0, 0), (0, 1)], [0, 1]]:
        close("inv", np.moveaxis(a, 0, 2) if axes[0] == (0, 1) else a, axes=axes)
    close("det", np.moveaxis(a, 0, 1).copy(), axes=[(0, 2), ()])
    close("solve1", a, np.ones((3, 2)), axes=[(1, 2), 1, 0])
    for order in "CFAK":
        close("inv", np.asfortranarray(a), order=order)
        close("inv", a[::-1, ::-1], order=order)
    g.case("gufunc", ufunc, "inv", a, keepdims=True)
    g.case("gufunc", ufunc, "inv", a, casting="no")
    g.case("gufunc", ufunc, "inv", a.astype("l"), casting="no")
    g.case("gufunc", ufunc, "inv", a.astype("l"), casting="equiv", signature="d->d")

    # Failures: a warning, NaN for the matrix that failed, and the others are right.
    bad = np.stack([base, np.ones((2, 2)), 2 * base])
    for dtype in TYPES:
        b = bad.astype(dtype)
        t = {"tol": 1e-6 if dtype in "fF" else 2e-15}
        g.case("gufunc", call_, "inv", b, **t)
        g.case("gufunc", call_, "solve", b, np.eye(2, dtype=dtype), **t)
        g.case("gufunc", call_, "solve1", b, np.ones(2, dtype), **t)
        g.case("gufunc", call_, "cholesky_lo", -b + 5 * np.eye(2, dtype=dtype), **t)
        g.case("gufunc", call_, "cholesky_up", b * [1, -1], **t)
        g.case("gufunc", call_, "det", b, **t)
        g.case("gufunc", call_, "slogdet", b, **t)
    for name in square:
        for x in [bad, np.zeros((2, 2)), np.eye(2) * 1e200, np.array([[np.nan]]), np.eye(2)]:
            if name[:3] != "cho" or x.shape == (2, 2):
                g.case("raising", raising, name, x)
    # The error need not be in the last run of the inner loop.
    x = np.zeros([4, 4, 2, 2])
    x[1::2] = [[1, 2], [3, 4]]
    x[1, 0] = 1
    g.case("gufunc", call_, "inv", x[1::2], tol=1e-14)
    g.case("raising", raising, "inv", x[1::2])
    g.save()


# --- random combinations ------------------------------------------------------------------


def any_layout(rng, a):
    names = ["C", "F", "reversed", "strided", "transposed", "byteswapped", "unaligned"]
    return next(iter(layouts(a, only=[str(rng.choice(names))])), a)


def mixed():
    g = Golden("linalg", "linalg_mixed", duplicates="skip")
    rng = g.rng

    # Stacks that broadcast or do not fit, with operands of different types and layouts.
    for _ in range(120):
        n = int(rng.integers(0, 4))
        lead = tuple(int(k) for k in rng.choice([0, 1, 2, 3], rng.integers(0, 4), p=[0.05, 0.35, 0.35, 0.25]))
        other = tuple(k if rng.random() < 0.7 else 1 + int(rng.integers(2)) for k in lead[int(rng.integers(3)):])
        a = (3 * random(rng, "d", (*lead, n, n)) + 5 * np.eye(n)).astype(str(rng.choice(list("fdFDlb"))))
        if condition(a) is None:
            continue
        a = any_layout(rng, a)
        tail = [(n,), (n, 2), (n, 1), (n, 0), (n + 1,), (n + 1, 2)][int(rng.choice(6, p=[0.3, 0.3, 0.1, 0.1, 0.1, 0.1]))]
        b = any_layout(rng, random(rng, "d", other + tail).astype(str(rng.choice(list("fdFDl")))))
        single = a.dtype.char in "fF" and b.dtype.char in "fF"
        call(g, "solve", a, b, **bound("solve", a, "f" if single else "d"))
        name = str(rng.choice(["inv", "det", "slogdet"]))
        call(g, name, a, **bound(name, a))
        q = random(rng, "d", (*lead, *rng.integers(0, 4, 2))).astype(str(rng.choice(list(TYPES))))
        call(g, "qr", any_layout(rng, q), mode=str(rng.choice(MODES)), **bound("qr", q))

    for _ in range(120):
        ndim = int(rng.integers(1, 5))
        shape = tuple(int(k) for k in rng.choice([0, 1, 2, 4], ndim, p=[0.04, 0.26, 0.4, 0.3]))
        a = 4 * random(rng, str(rng.choice(list(TYPES))), shape)
        axes = [int(k) for k in rng.permutation(ndim)[: rng.integers(0, ndim + 1)]]
        moved = a.transpose([k for k in range(ndim) if k not in axes] + axes)
        b = random(rng, "d", moved.shape[: rng.integers(0, ndim + 1)])
        size = int(np.prod(moved.shape[b.ndim :]))
        if a.size != size**2:
            call(g, "tensorsolve", any_layout(rng, a), b, axes=axes)
        elif condition(moved.reshape(size, size)) is not None:
            t = bound("solve", moved.reshape(size, size), "d")
            call(g, "tensorsolve", any_layout(rng, a), b, axes=axes, **t)
        ind = int(rng.integers(1, ndim + 2))
        size = int(np.prod(shape[ind:]))
        if a.size != size**2 or size == 0:
            call(g, "tensorinv", a, ind=ind)
        elif condition(a.reshape(size, size)) is not None:
            call(g, "tensorinv", any_layout(rng, a), ind=ind, **bound("inv", a.reshape(size, size)))

    # The result does not depend on whether `out` lies in the memory of an operand.
    call_ = without_tol(ufunc)
    for dtype in TYPES:
        for name in ["inv", "cholesky_lo", "cholesky_up"]:
            big = np.zeros((2, 4, 4), dtype)
            big[:, :3, :3] = positive(rng, dtype, (2, 3, 3), 2)
            a = big[:, :3, :3].copy()
            g.case("gufunc", call_, name, a, out=a, mutates=(1, "out"), **direct_bound(name, a))
            t = direct_bound(name, big[:, :3, :3])
            g.case("gufunc", call_, name, big[:, :3, :3], out=big[:, 1:, 1:], mutates=(1, "out"), **t)
            big[1] = big[0]
            t = direct_bound(name, big[:1, :3, :3])
            g.case("gufunc", call_, name, big[:1, :3, :3], out=big[:, 1:, :3], mutates=(1, "out"), **t)
        a = positive(rng, dtype, (3, 3), 2)
        g.case("gufunc", call_, "solve", a, a, out=a, mutates=(1, 2, "out"), **direct_bound("solve", a))
        t = direct_bound("solve1", a)
        g.case("gufunc", call_, "solve1", a, a[1], out=a[:, 2], mutates=(1, 2, "out"), **t)
        t = direct_bound("det", a)
        g.case("gufunc", call_, "det", a, out=a[1, 1:2].reshape(()), mutates=(1, "out"), **t)
        if dtype in "dD":
            a = random(rng, dtype, (4, 3))
            g.case("gufunc", call_, "qr_r_raw", a, out=a[2], mutates=(1, "out"), **direct_bound("qr", a))
            a = random(rng, dtype, (4, 3))
            out = np.zeros((2, 3), "D")
            g.case("gufunc", call_, "qr_r_raw", a, out=out, mutates=(1, "out"), **direct_bound("qr", a))
            a = random(rng, dtype, (4, 3))
            t = direct_bound("qr", a)
            tau = _umath_linalg.qr_r_raw(a)
            g.case("gufunc", call_, "qr_reduced", a, tau, out=a, mutates=(1, "out"), **t)
    g.save()


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    factor()
    random_matrices()
    products()
    objects()
    gufuncs()
    mixed()
