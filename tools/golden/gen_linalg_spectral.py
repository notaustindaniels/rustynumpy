"""Golden cases for the second half of `numpy.linalg`: spectra, least squares and norms.

* `linalg_spectral`: `eig`, `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `lstsq`, `pinv`: all types,
  memory layouts, shapes of stacks, options, special values, errors, random matrices, and the
  matrices of `linalg/tests/test_linalg.py`.
* `linalg_norms`: `norm`, `matrix_norm`, `vector_norm`, `cond` and `matrix_rank`.
* `linalg_norms_object`, `linalg_norms_datetime`: norms of Python objects, dates and time spans.
* `linalg_spectral_gufuncs`: calls of `numpy.linalg._umath_linalg`.

The replaying test knows the error bounds of the symmetric eigenvalue problem and of the singular
value decomposition, which depend on nothing but the matrix. For the others a case has one of these
arguments, all from the usual error analysis:

* `cond`: condition number of the matrix of eigenvectors, for `eig` and `eigvals`;
* `spread`: allowed relative error of the eigenvalues instead, if that number is infinite or huge;
* `rtol`, `atol`: allowed difference relative to the element, and absolute. Without them a result is
  exact.
"""

import contextlib
import itertools
import warnings

from golden import *  # must come before numpy
import numpy as np
from gen_linalg_basic import EPS, TYPES, positive, random, unitary, wide, with_condition
from numpy import linalg
from numpy.lib.stride_tricks import as_strided
from numpy.linalg import _umath_linalg

nan, inf = np.nan, np.inf


def without_bounds(f):
    def call(*args, cond=None, spread=None, rtol_=None, atol_=None, **kwargs):
        try:
            return f(*args, **kwargs)
        except TypeError as e:
            # The port's longdouble has 64 bits, and the names that NumPy has for such platforms.
            text = str(e).replace("float128", "float64").replace("complex256", "complex128")
            if text == str(e):
                raise
            raise TypeError(text) from None

    return call


NAMES = [
    "eig", "eigvals", "eigh", "eigvalsh", "svd", "svdvals", "lstsq", "pinv", "norm", "matrix_norm",
    "vector_norm", "cond", "matrix_rank",
]
FUNCTIONS = {name: without_bounds(getattr(linalg, name)) for name in NAMES}


def call(g, name, *args, **kwargs):
    # A longdouble is a float64 in the port, which cannot have most of the results of `power`.
    with contextlib.suppress(Unencodable):
        g.case(name, FUNCTIONS[name], *args, **kwargs)


def is_single(a):
    return np.asarray(a).dtype.char in "fF"


def usable(a):
    a = np.asarray(a)
    return a.dtype.char not in "eOSUMmVT" and a.size and np.isfinite(wide(a)).all()


# --- error bounds -------------------------------------------------------------------------


def eig_bound(a):
    """How well the eigenvalues of all matrices in `a` are determined."""
    a = np.asarray(a)
    if a.ndim < 2 or a.shape[-1] != a.shape[-2] or not usable(a):
        return {}
    n = a.shape[-1]
    with np.errstate(all="ignore"):
        v = linalg.eig(wide(a))[1]
        s = linalg.svd(v, compute_uv=False)
        cond = float((s[..., 0] / s[..., -1]).max())
    if cond < 1e6:
        return {"cond": cond}
    # A Jordan block of order n takes the n-th root of the error of the matrix.
    return {"spread": min(1e-1, float(2 * (8 * n * EPS) ** (1 / n)))}


def ranks(a, rcond):
    s = linalg.svd(wide(a), compute_uv=False)
    kept = s > rcond * s[..., :1]
    with np.errstate(all="ignore"):
        smallest = np.where(kept, s, inf).min(-1)
        return s[..., 0], smallest


def pinv_bound(a, rcond=1e-15):
    a = np.asarray(a)
    if a.ndim < 2 or not usable(a):
        return {}
    with np.errstate(all="ignore"):
        largest, smallest = ranks(a, rcond)
        # The error relative to the largest element of the inverse, `1 / smallest`.
        atol = (16 * max(a.shape[-2:]) * EPS * largest / smallest**2).max()
    if not np.isfinite(atol):
        return {}
    if is_single(a):
        atol += 2.0**-22 / smallest.min()
    return {"atol_": float(atol)}


def lstsq_bound(a, b, rcond=None):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or not usable(a) or not usable(b) or b.ndim not in (1, 2) or len(a) != len(b):
        return {}
    m, n = a.shape
    if rcond is None:
        rcond = EPS * max(m, n)
    elif not 0 < rcond < 1:
        rcond = EPS
    a, b = wide(a), wide(b)
    largest, smallest = ranks(a, rcond)
    if largest == 0 or not np.isfinite(smallest):
        return {"atol_": 0.0}
    x = linalg.lstsq(a, b, rcond)[0]
    r = linalg.norm(b - a @ x)
    eps = 16 * max(m, n) * EPS
    atol = eps * (largest / smallest * linalg.norm(x) + largest / smallest**2 * r)
    if a.dtype.char in "fF" and b.dtype.char in "fF":
        atol += 2.0**-23 * abs(x).max()
    return {"atol_": float(atol)}


def norm_bound(x, ord=None, axis=None, **_):
    x = np.asarray(x)
    if x.dtype.char in "OSUMmV" or not x.size:
        return {}
    y = x if x.dtype.kind in "fc" else x.astype("d")
    eps = float(np.finfo(y.dtype).eps)
    count = 1 if axis is None else np.size(axis)
    if axis is None:
        count = x.ndim
        if ord is None or ord in ("f", "fro") and count == 2 or ord == 2 and count == 1:
            # The dot product adds up in an order that depends on the CPU.
            return {"rtol_": (4 + x.size / 32) * eps}
    if count == 1 and not (ord is None or isinstance(ord, str) or ord in (0, 1, 2, inf, -inf, -1)):
        # `power` may err by an ULP, in `abs(x) ** ord` and in the root.
        return {"rtol_": 4 * eps}
    if count == 1 and ord == -1:
        return {"rtol_": 2 * eps}
    if y.dtype.kind == "c" and ord != 0 and not (count == 2 and ord in (2, -2, "nuc")):
        # Products and absolute values of complex numbers have another rounding error in the last
        # digit if NumPy finds the instructions for its vectorised loops.
        return {"rtol_": 2 * eps}
    if count == 2 and ord in (2, -2, "nuc") and usable(x):
        size = float(abs(wide(x)).max()) * x.size
        return {"atol_": 8 * size * (EPS + (2.0**-23 if is_single(x) else 0))}
    return {}


def cond_bound(x, p=None):
    x = np.asarray(x)
    if x.ndim < 2 or not usable(x) or 0 in x.shape[-2:]:
        return {}
    n = max(x.shape[-2:])
    s = linalg.svd(wide(x), compute_uv=False)
    with np.errstate(all="ignore"):
        cond = s[..., 0] / s[..., -1]
    single = 2.0**-22 if is_single(x) else 0.0
    if p == -2:
        return {"atol_": 16 * n * EPS + single}
    finite = cond[cond < 1e12]
    # The test accepts any huge number for those above.
    return {"rtol_": 16 * n * EPS * float(finite.max() if finite.size else 1) + single}


# --- matrices -----------------------------------------------------------------------------


def hermitian(rng, dtype, shape):
    x = random(rng, "D" if np.dtype(dtype).kind == "c" else "d", shape)
    return (x + x.conj().swapaxes(-1, -2)).astype(dtype)


def with_spectrum(rng, dtype, w):
    """A Hermitian matrix with these eigenvalues."""
    u = unitary(rng, dtype, len(w))
    a = (u * np.asarray(w, float)) @ u.conj().T
    return ((a + a.conj().T) / 2).astype(dtype)


def with_values(rng, dtype, m, n, s):
    """A matrix with these singular values."""
    k = min(m, n)
    return ((unitary(rng, dtype, m)[:, :k] * np.asarray(s, float)) @ unitary(rng, dtype, n)[:k]).astype(dtype)


SQUARE = [
    ([[1.0, 2.0], [3.0, 4.0]], [2.0, 1.0]),
    ([[1.0, 2.0], [3.0, 4.0]], [[2.0, 1.0, 4.0], [3.0, 4.0, 6.0]]),
    ([[1.0 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]], [2.0 + 1j, 1.0 + 2j]),
    ([[1.0 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]], [[2 + 1j, 1 + 2j, 1 + 3j], [1 - 2j, 1 - 3j, 1 - 6j]]),
]
NOT_SQUARE = [
    ([[1.0, 2, 3], [3, 4, 6]], [2.0, 1.0]),
    ([[1.0, 2], [3, 4], [5, 6]], [2.0, 1.0, 3.0]),
    ([[1 + 1j, 2 + 2j, 3 - 3j], [3 - 5j, 4 + 9j, 6 + 2j]], [2 + 1j, 1 + 2j]),
    ([[1 + 1j, 2 + 2j], [3 - 3j, 4 - 9j], [5 - 4j, 6 + 8j]], [2 + 1j, 1 + 2j, 3 - 3j]),
    ([[1 + 1j, 2 + 2j, 3 - 3j], [3 - 5j, 4 + 9j, 6 + 2j]], [[2 + 1j, 1 + 2j], [1 - 1j, 2 - 2j]]),
    ([[1 + 1j, 2 + 2j], [3 - 3j, 4 - 9j], [5 - 4j, 6 + 8j]], [[2 + 1j, 1 + 2j], [1 - 1j, 2 - 2j], [1 - 1j, 2 - 2j]]),
]
HERMITIAN = [[[1.0, 2.0], [2.0, 1.0]], [[1.0, 2 + 3j], [2 - 3j, 1]]]


def types_of(a):
    return "fd" if np.asarray(a).dtype.kind in "fi" else "FD"


def variants(a):
    """The stacks and strides of test_linalg.py."""
    yield a
    for x in [np.array([a, 2 * a, 3 * a]), np.array([a] * 6).reshape((3, 2) + a.shape)]:
        yield x
    for steps in [(1, 3), (-4, 1), (3, -4)]:
        big = np.full([n * abs(k) for n, k in zip(a.shape, steps)], 7, a.dtype)
        view = big[:: steps[0], :: steps[1]]
        view[...] = a
        yield view


def eig_all(g, a, names=("eig", "eigvals")):
    bound = eig_bound(a)
    for name in names:
        call(g, name, a, **bound)


def eigh_all(g, a, options=({}, {"UPLO": "U"})):
    for name, kw in itertools.product(["eigh", "eigvalsh"], options):
        call(g, name, a, **kw)


def svd_all(g, a, hermitian=False):
    call(g, "svd", a)
    call(g, "svd", a, full_matrices=False)
    call(g, "svd", a, compute_uv=False)
    if hermitian:
        call(g, "svd", a, hermitian=True)
        call(g, "svd", a, hermitian=True, compute_uv=False)


def spectral():
    g = Golden("linalg", "linalg_spectral", duplicates="skip")
    rng = g.rng

    # Types: the calculation is double, the result has the precision of the operand.
    for dtype in ALL_NUMERIC + LONGLONGS + LONGDOUBLES:
        a = np.array([[2, 1], [1, 3]]).astype(dtype)
        if dtype.kind == "b":
            a = np.array([[True, True], [True, False]])
        eig_all(g, a)
        eigh_all(g, a)
        svd_all(g, a, True)
        call(g, "svdvals", a)
        call(g, "pinv", a, **pinv_bound(a))
        call(g, "pinv", a, hermitian=True, **pinv_bound(a))
        call(g, "pinv", a, rtol=None, **pinv_bound(a))
        for other in "?ilefdFDg":
            b = np.array([1, 0]).astype(other)
            call(g, "lstsq", a, b, **lstsq_bound(a, b))
    for dtype in ["O", "S2", "U2", "M8[s]", "m8[s]", "V8"]:
        a = np.zeros((2, 2), dtype)
        for name in ["eig", "eigvals", "eigh", "eigvalsh", "svd", "svdvals", "pinv"]:
            if dtype != "O" and dtype[1:] != "8[s]" or name not in ("eig", "eigvals", "pinv"):
                call(g, name, a)
        if dtype != "O":
            call(g, "pinv", a, rtol=None)
        call(g, "lstsq", a, np.ones(2))
        call(g, "lstsq", np.eye(2), a)

    # Memory layouts, of single matrices and of stacks.
    for dtype in TYPES + "l":
        base = rng.integers(-9, 10, (3, 3)) + np.diag([10, -20, 30])
        if np.dtype(dtype).kind == "c":
            base = base + 1j * rng.integers(-9, 10, (3, 3))
        base = base.astype(dtype)
        herm = (base + base.conj().T).astype(dtype)
        for skip, m, h in [(("broadcast",), base, herm), ((), np.stack([base, 2 * base.T]), np.stack([herm, -herm]))]:
            for a in layouts(m, skip=skip):
                eig_all(g, a)
                call(g, "svd", a[..., :2])
                call(g, "svd", a[..., :2, :], full_matrices=False)
                call(g, "pinv", a[..., :2, :], **pinv_bound(a[..., :2, :]))
            for a in layouts(h, skip=skip):
                eigh_all(g, a)
                call(g, "svd", a, hermitian=True)
                call(g, "pinv", a, hermitian=True, **pinv_bound(a))
        b = random(rng, dtype, (3, 2)) if dtype != "l" else rng.integers(-9, 10, (3, 2))
        for a in layouts(base[:, :2].copy(), skip=["broadcast"]):
            call(g, "lstsq", a, b, **lstsq_bound(a, b))
        for right in [b, b[:, 0].copy()]:
            for x in layouts(right):
                call(g, "lstsq", base[:, :2].copy(), x, **lstsq_bound(base[:, :2], x))

    # Shapes of stacks, and errors of shapes.
    for dtype in "dF":
        a = random(rng, dtype, (2, 1, 3, 3))
        eig_all(g, a)
        eigh_all(g, hermitian(rng, dtype, (2, 1, 3, 3)))
        svd_all(g, a[..., :2])
        svd_all(g, a[..., :2, :])
        call(g, "svdvals", a)
        call(g, "pinv", a[..., :2], **pinv_bound(a[..., :2]))
    for shape in [(), (3,), (0,), (2, 3), (3, 2), (0, 2), (2, 0), (4, 2, 3), (0, 2, 3)]:
        a = np.ones(shape)
        for name in ["eig", "eigvals", "eigh", "eigvalsh"]:
            call(g, name, a)
        if len(shape) < 2:
            for kw in [{}, {"compute_uv": False}, {"full_matrices": False}, {"hermitian": True}]:
                call(g, "svd", a, **kw)
            for kw in [{}, {"rtol": None}, {"rcond": 0.1}]:
                call(g, "pinv", a, **kw)
            call(g, "svdvals", a)
        else:
            call(g, "svd", a, hermitian=True)
            call(g, "svd", a, hermitian=True, compute_uv=False)
            if 0 not in shape:
                call(g, "pinv", a, hermitian=True)
        for right in [(), (2,), (3,), (2, 1), (3, 1), (2, 2, 2)]:
            b = np.ones(right)
            call(g, "lstsq", a, b, **lstsq_bound(a, b))
    a = np.array([[2.0, 1], [1, 0.5]], "f")
    for uplo in ["L", "l", "U", "u", "lrong", "lower", "upper", "", "R", "LU", "\u0131"]:
        for x in [a, np.ones(3)]:
            call(g, "eigh", x, UPLO=uplo)
            call(g, "eigvalsh", x, UPLO=uplo)
    call(g, "pinv", np.eye(2), rcond=0.1, rtol=0.1)
    call(g, "pinv", np.eye(2), rcond=0.1, rtol=None)
    call(g, "pinv", np.eye(2, dtype="l"), rtol=None)
    call(g, "pinv", np.zeros((0, 3), "l"), rtol=None)
    call(g, "pinv", np.zeros((0, 3)), rtol=None)

    # Empty matrices and stacks.
    for dtype in TYPES + "l":
        for shape in [(0, 0), (2, 3, 0, 0), (0, 1, 1), (0, 3, 3), (3, 0, 2, 2)]:
            a = np.zeros(shape, dtype)
            eig_all(g, a)
            eigh_all(g, a)
            svd_all(g, a, True)
            call(g, "pinv", a)
            call(g, "pinv", a, hermitian=True)
        for shape in [(4, 0), (0, 4), (2, 4, 0), (2, 0, 4), (0, 3, 2), (0, 0, 0)]:
            a = np.zeros(shape, dtype)
            svd_all(g, a)
            call(g, "pinv", a)
            call(g, "pinv", a, rcond=np.ones(shape[:-2]))
    for m, n, k in [(4, 2, 2), (0, 4, 1), (0, 4, 2), (4, 0, 1), (4, 0, 2), (4, 2, 0), (0, 0, 0), (0, 0, 2), (2, 4, 0), (3, 3, 0)]:
        for dtype in TYPES + "l":
            a = np.arange(m * n).reshape(m, n).astype(dtype)
            b = np.ones((m, k), dtype)
            call(g, "lstsq", a, b, **lstsq_bound(a, b))
            if k == 1:
                call(g, "lstsq", a, b[:, 0], **lstsq_bound(a, b[:, 0]))
    call(g, "lstsq", np.zeros((0, 2)), np.zeros(0))
    call(g, "lstsq", np.ones((4, 2)), np.ones(5))

    # Numbers that are not finite, and extreme ones.
    for m in [
        [[nan]], [[inf]], [[-inf]], [[nan, 1], [1, 1]], [[1, nan], [1, 1]], [[1, 1], [1, nan]],
        [[inf, 1], [1, 1]], [[1, inf], [inf, 1]], [[1, 1], [1, inf]],
    ]:
        for dtype in TYPES:
            a = np.array(m, dtype)
            eig_all(g, a)
            call(g, "lstsq", a, np.ones(len(a), dtype))
            call(g, "lstsq", np.eye(len(a), dtype=dtype), np.array(m[0], dtype))
            if np.isnan(a).any():
                svd_all(g, a)
                call(g, "pinv", a)
                stack = np.stack([np.eye(len(a), dtype=dtype), a])
                call(g, "svd", stack)
                call(g, "eig", stack)
            if len(a) == 1:
                eigh_all(g, a)
    if True:
        a = np.array([[1 + 5j, 2], [2, 3 - 1j]])
        for bad in [nan, inf]:
            # The imaginary parts of the diagonal are not used.
            b = a.copy()
            b.imag[0, 0] = bad
            eigh_all(g, b)
    for scale in [1e200, 1e-200, 1e160, 1e-160, 1e30, 1e-30, 1e-310]:
        for dtype in TYPES:
            for m in [[[1, 2], [3, 4]], [[1, 2, 3], [4, 5, 7]], [[2, 1, 0], [1, 2, 1], [0, 1, 3]]]:
                with np.errstate(all="ignore"):
                    a = (scale * np.array(m)).astype(dtype)
                if not np.isfinite(a).all() or not a.all() and scale < 1e-300 or abs(a).max() == 0:
                    continue
                if scale == 1e-310 or dtype in "fF" and scale < 1e-20:
                    if dtype not in "fF" and len(m) == len(m[0]):
                        eigh_all(g, a)
                    continue
                if len(m) == len(m[0]):
                    eig_all(g, a)
                    eigh_all(g, a)
                svd_all(g, a)
                if 1e-100 < scale < 1e100:
                    call(g, "pinv", a, **pinv_bound(a))
                    b = a[:, 0] + a[:, 1]
                    call(g, "lstsq", a, b, **lstsq_bound(a, b))

    # The matrices of test_linalg.py.
    for m, v in SQUARE:
        for dtype in types_of(m):
            a, b = np.array(m, dtype), np.array(v, dtype)
            for x in variants(a):
                eig_all(g, x)
                svd_all(g, x)
                call(g, "pinv", x, **pinv_bound(x))
                if x.ndim == 2:
                    call(g, "lstsq", x, b, **lstsq_bound(x, b))
                    call(g, "lstsq", x, b, rcond=-1, **lstsq_bound(x, b, -1))
    for m, v in NOT_SQUARE:
        for dtype in types_of(m):
            a, b = np.array(m, dtype), np.array(v, dtype)
            for x in variants(a):
                svd_all(g, x)
                call(g, "pinv", x, **pinv_bound(x))
                if x.ndim == 2:
                    call(g, "lstsq", x, b, **lstsq_bound(x, b))
                    call(g, "lstsq", x, b, rcond=-1, **lstsq_bound(x, b, -1))
    for m in HERMITIAN:
        for dtype in types_of(m):
            for x in variants(np.array(m, dtype)):
                eigh_all(g, x)
                svd_all(g, x, True)
                call(g, "pinv", x, hermitian=True, **pinv_bound(x))
                call(g, "pinv", x, hermitian=True, rcond=1e-15, **pinv_bound(x))
    one = np.array([[5.0]])
    for strides in [(0, 8), (8, 0), (0, 0)]:
        a = as_strided(one, strides=strides)
        eig_all(g, a)
        eigh_all(g, a)
        svd_all(g, a, True)
        call(g, "pinv", a, **pinv_bound(a))
    # Only one triangle is used, and only the real part of the diagonal.
    a = np.array([[4 + 9j, 50 + 1j, 60], [2 + 2j, 9 - 7j, 70j], [1 - 2j, 3j, 25]])
    for x in [a, a.real, a.astype("F")]:
        eigh_all(g, x)
        svd_all(g, x, True)
        call(g, "pinv", x, hermitian=True, **pinv_bound(np.tril(x, -1) + np.tril(x, -1).conj().T + np.diag(np.diag(x).real)))
    for x in [np.array([[0, 0], [1, 0]], "d"), np.array([[0, 1], [0, 0]], "d")]:
        eigh_all(g, x)
        eig_all(g, x)
    a = np.arange(13 * 13, dtype="d").reshape(13, 13) % 17
    eig_all(g, a)
    cov = np.array([[77.70273908, 3.51489954, 15.64602427], [3.51489954, 88.97013878, -1.07431931],
                    [15.64602427, -1.07431931, 98.18223512]])
    eigh_all(g, cov)
    svd_all(g, np.array([[0.0, 1], [1, 1], [2, 1], [3, 1]]))
    svd_all(g, np.arange(3 * 4).reshape(3, 4)[::-1].copy())
    for shape in [(3, 4), (4, 4), (4, 3)]:
        for dtype in "dD":
            svd_all(g, np.ones(shape, dtype))
            call(g, "pinv", np.ones(shape, dtype), **pinv_bound(np.ones(shape, dtype)))
    a = np.array([[0.0, 1, 0, 1, 2, 0], [0, 2, 0, 0, 1, 0], [1, 0, 1, 0, 0, 4], [0, 0, 0, 2, 3, 0]]).T
    b = np.array([1, 0, 0, 0, 0, 0])
    a[:, 3] = [1, 0, 0, 0, 0, 0]
    call(g, "lstsq", a.copy(), b, **lstsq_bound(a, b))

    # Orders of eigenvalues, exact results, multiple eigenvalues, defective matrices.
    for dtype in TYPES:
        for m in [
            np.zeros((3, 3)), np.eye(4), np.diag([3, 1, 2]), np.diag([-1, 1, -2, 2]), np.diag([0, 5, 0]),
            np.ones((3, 3)), [[0, 1], [-1, 0]], [[1, 1], [0, 1]], [[1, 1], [0, 2]], [[0, 0], [1, 0]],
            np.eye(4)[[1, 2, 3, 0]], np.eye(4)[[1, 0, 3, 2]], [[2, 0, 0], [0, 1, 1], [0, -1, 1]],
            [[1, 1e-9], [0, 1]], [[-4]], [[0]],
        ]:
            a = np.array(m, float).astype(dtype)
            eig_all(g, a)
            eigh_all(g, a, [{}])
            svd_all(g, a, True)
            call(g, "pinv", a, **pinv_bound(a))
            call(g, "pinv", a, hermitian=True, **pinv_bound(np.tril(a) + np.tril(a, -1).conj().T))
            b = np.arange(len(a), dtype=dtype)
            call(g, "lstsq", a, b, **lstsq_bound(a, b))

    # rcond and rtol
    for dtype in TYPES:
        a = with_values(rng, dtype, 5, 3, [1, 1e-2, 1e-5])
        s = np.stack([a, 7 * a])
        b = random(rng, dtype, (5, 2))
        for rcond in [0.1, 1e-3, 0.0, 1, 2, -1, np.float32(0.1), np.array(1e-3), np.array([1e-3])]:
            value = float(np.ravel(rcond)[0])
            call(g, "lstsq", a, b, rcond=rcond, **lstsq_bound(a, b, value))
            if dtype in "dD" or value > 1e-8:
                call(g, "pinv", a, rcond=rcond, **pinv_bound(a, value))
                call(g, "pinv", a, rtol=rcond, **pinv_bound(a, value))
        call(g, "pinv", s, rcond=np.array([0.1, 1e-3]), **pinv_bound(a, 1e-3))
        call(g, "pinv", s, rtol=np.array([[0.1], [1e-3]]), **pinv_bound(a, 1e-3))
        call(g, "pinv", s, rcond=np.ones(3))
        call(g, "pinv", a, rtol=None, **pinv_bound(a))
    call(g, "lstsq", np.eye(3, 2), np.ones(3), rcond=np.array([0.1, 1e-3]))
    call(g, "lstsq", np.eye(2, 3), np.ones((2, 2)), rcond=np.array([0.1, 1e-3]))
    call(g, "lstsq", np.eye(3, 2), np.ones(3), rcond=np.array([]))
    call(g, "lstsq", np.eye(3, 2), np.ones(3), rcond=1j)
    call(g, "lstsq", np.eye(3, 2), np.ones(3), rcond=nan)
    call(g, "pinv", np.eye(3, 2), rcond=nan)
    call(g, "pinv", np.eye(3, 2), rcond=1j)

    random_matrices(g, rng)
    g.save()


def random_matrices(g, rng):
    """Sizes around those at which LAPACK changes its method (11 and 25), and shapes on both sides of
    those at which it starts with a QR factorisation."""
    for dtype in TYPES:
        for n in [1, 2, 3, 4, 5, 8, 11, 12, 25, 26, 33]:
            if dtype != "d" and n > 12:
                continue
            a = random(rng, dtype, (n, n))
            eig_all(g, a, ["eig"] if n < 25 else ["eig", "eigvals"])
            eigh_all(g, a, [{"UPLO": "LU"[n % 2]}])
            call(g, "svd", a)
            call(g, "svdvals", a)
        for m, n in [(7, 3), (3, 7), (6, 5), (5, 6), (12, 5), (5, 12), (1, 6), (6, 1), (30, 12)]:
            if dtype != "d" and m > 12:
                continue
            a = random(rng, dtype, (m, n))
            svd_all(g, a)
            call(g, "pinv", a, **pinv_bound(a))
            for b in [random(rng, dtype, m), random(rng, dtype, (m, 3)), a @ random(rng, dtype, n)]:
                call(g, "lstsq", a, b, **lstsq_bound(a, b))
        # Clusters and wide ranges
        for w in [[1, 1, 2, 2, 2, 3], [-1, 1, -1, 1], [0, 0, 1e-8, 1], [1e-6, 1e-3, 1, 1e3], [5, 5, 5, -5]]:
            a = with_spectrum(rng, dtype, w)
            eigh_all(g, a, [{}])
            call(g, "svd", a, hermitian=True)
            call(g, "svd", a)
        for m, n, s in [(6, 4, [3, 3, 1, 1]), (4, 6, [1, 1e-4, 1e-8, 0]), (5, 5, [2, 1, 0, 0, 0])]:
            a = with_values(rng, dtype, m, n, s)
            svd_all(g, a)
            if dtype in "dD":
                call(g, "pinv", a, rcond=1e-9, **pinv_bound(a, 1e-9))
                b = random(rng, dtype, (m, 2))
                call(g, "lstsq", a, b, rcond=1e-9, **lstsq_bound(a, b, 1e-9))
        for cond in [1e3, 1e8]:
            a = with_condition(rng, dtype, 6, cond if dtype in "dD" else 1e3)
            eig_all(g, a, ["eig"])
            call(g, "pinv", a, **pinv_bound(a))
        a = positive(rng, dtype, (3, 4, 4))
        eigh_all(g, a)
        call(g, "svd", a, hermitian=True)


# --- norms --------------------------------------------------------------------------------

VECTOR_ORDERS = [None, 0, 1, 2, 3, 4, 0.5, -1, -2, inf, -inf]
MATRIX_ORDERS = [None, "fro", "f", "nuc", 1, -1, 2, -2, inf, -inf]


def norm_case(g, x, *args, **kwargs):
    ord = args[0] if args else kwargs.get("ord")
    axis = args[1] if len(args) > 1 else kwargs.get("axis")
    return call(g, "norm", x, *args, **kwargs, **norm_bound(x, ord, axis))


def norms():
    g = Golden("linalg", "linalg_norms", duplicates="skip")
    rng = g.rng

    # Types
    for dtype in ALL_NUMERIC + LONGLONGS + LONGDOUBLES:
        for v in [[1, 0, 1], [3, 5, 2, 7]]:
            v = np.array(v).astype(dtype)
            norm_case(g, v)
            for ord in VECTOR_ORDERS:
                norm_case(g, v, ord)
                call(g, "vector_norm", v, ord=ord, **norm_bound(v, 7 if ord in (3, 4, 0.5, -1, -2) else ord, 0))
        m = np.array([[1, 0, 1], [0, 1, 1]]).astype(dtype)
        for ord in MATRIX_ORDERS:
            norm_case(g, m, ord)
            call(g, "matrix_norm", m, ord=ord, **norm_bound(m, ord, (0, 1)))
        for x in [np.array([], dtype), np.zeros((1, 0), dtype), np.zeros((0, 3), dtype), np.zeros((2, 0, 0), dtype)]:
            norm_case(g, x)
            call(g, "vector_norm", x)
            for ord in VECTOR_ORDERS if dtype.char in "dF" else [1, inf, -inf]:
                norm_case(g, x, ord)
                call(g, "vector_norm", x, ord=ord)
            if x.ndim > 1:
                for ord in MATRIX_ORDERS:
                    call(g, "matrix_norm", x, ord=ord)
    for dtype in ["S3", "U3", "V8", "S1"]:
        for text in ["1.5", "x"]:
            x = np.array([text, "2"], dtype) if dtype != "V8" else np.zeros(2, dtype)
            norm_case(g, x)
            norm_case(g, x, 1)
    norm_case(g, np.zeros(2, [("a", "i4"), ("b", "f8")]))
    x = np.arange(10, dtype=np.longdouble)
    norm_case(g, x, 3)
    norm_case(g, np.array([-(2**31)], "i"), 3)
    norm_case(g, np.array([-128, 127], "b"), 1)
    norm_case(g, np.array([-(2**63), 2**63 - 1]), inf)
    norm_case(g, np.array([2**64 - 1], "Q"), 1)
    for dtype in "FDG":
        norm_case(g, np.array([6 + 7j, -6 + 7j], dtype), 3)

    # Memory layouts
    for dtype in "dFe":
        a = sample(dtype, (3, 4), rng)
        a = np.nan_to_num(a, posinf=2, neginf=-3).astype(dtype)
        a = np.where(abs(a) > 100, 1, a).astype(dtype)
        a = np.where(abs(a) < 1e-3, 1, a).astype(dtype)
        for x in layouts(a):
            norm_case(g, x)
            for ord in [1, 2, 3, 0, inf]:
                for axis in [0, 1, -1]:
                    norm_case(g, x, ord, axis)
                    norm_case(g, x, ord, axis, keepdims=True)
            for ord in MATRIX_ORDERS:
                norm_case(g, x, ord)
        b = np.stack([a, 2 * a[::-1]])
        for x in layouts(b):
            for kw in [{}, {"axis": (0, 2)}, {"axis": (2, 0), "keepdims": True}, {"axis": ()}]:
                call(g, "vector_norm", x, ord=1, **kw, **norm_bound(x, 1, 0))
                call(g, "vector_norm", x, **kw, **norm_bound(x, 2, 0))
            if dtype != "e":
                call(g, "matrix_norm", x)
                call(g, "matrix_norm", x, ord=2, keepdims=True, **norm_bound(x, 2, (0, 1)))

    # Axes and keepdims, as in test_linalg.py
    for dtype in "fdl":
        a = np.array([[1, 2, 3], [4, 5, 6]], dtype)
        for ord in VECTOR_ORDERS:
            for axis in [0, 1, -1, -2, 2, -3, (0,), (1,), (5,)]:
                norm_case(g, a, ord, axis)
        b = np.arange(1, 25, dtype=dtype).reshape(2, 3, 4)
        for ord in MATRIX_ORDERS:
            for axis in itertools.combinations(range(-3, 3), 2):
                norm_case(g, b, ord, axis)
            for axis in itertools.permutations(range(3), 2):
                norm_case(g, b, ord=ord, axis=axis, keepdims=True)
        for ord in VECTOR_ORDERS:
            for axis in range(3):
                norm_case(g, b, ord=ord, axis=axis, keepdims=True)
        norm_case(g, b, keepdims=True)
        norm_case(g, b, keepdims=True, axis=(0, 1, 2))
        for x in [a[0].copy(), a, b, a[0, 0]]:
            x = np.array(x)
            for ord in ["fro", "f", "nuc", "test", "", "it's", 0, 3, -3, 2.5, nan, 1j, 2 + 0j, None, 1, 2, inf, -inf]:
                norm_case(g, x, ord, None)
                norm_case(g, x, ord, 0)
                norm_case(g, x, ord, (0, 1))
        for axis in [3, -4, (2, 3), (3, 2), (0, 0), (0, -3), (0, 1, 2), ()]:
            for ord in [None, 1, "nuc"]:
                norm_case(g, b, ord, axis)
                call(g, "vector_norm", b, axis=axis, ord=ord)
                call(g, "vector_norm", b, axis=axis, ord=ord, keepdims=True)
        for axis in [None, 0, 1, -1, (0, 1), (1, 0), (2, 0), (0, 1, 2), (-1, 0), (1,)]:
            for keepdims in [False, True]:
                for ord in [1, 2, inf, 3, "fro", 0]:
                    count = 7 if ord == 3 else ord
                    call(g, "vector_norm", b, axis=axis, ord=ord, keepdims=keepdims, **norm_bound(b, count, 0))
        for x in [b, a, a[0].copy(), np.array(3, dtype)]:
            for ord in [*MATRIX_ORDERS, 3, "x"]:
                for keepdims in [False, True]:
                    call(g, "matrix_norm", x, ord=ord, keepdims=keepdims, **(norm_bound(x, ord, (0, 1)) if x.ndim > 1 else {}))
    m = 0.1 * np.array([[1, 2, 3], [6, 0, 5], [3, 2, 1]])
    for ord in MATRIX_ORDERS:
        norm_case(g, m, ord)
        norm_case(g, np.array([[1.0, 3], [5, 7]]), ord)

    # Orders of other types: NumPy scalars keep their dtype, 0-d arrays too.
    for x in [np.array([3.0, 4, 5]), np.array([3.0, 4, 5], "f"), np.array([3.0, 4, 5], "e"), np.array([[3, 4j], [5, 1]], "F")]:
        for ord in [np.float32(3), np.float64(3), np.int8(3), np.float64(2), np.int64(1), np.float64(inf), np.float32(-inf),
                    np.array(3), np.array([3.0]), np.array([2]), np.array([1, 2]), np.array([]), np.bool(True), np.float64(0.5),
                    np.complex128(2), np.complex64(3 + 1j), 1.0, 2.0, 0.0, -2.0]:
            for axis in [None, 0] if x.ndim == 1 else [0, (0, 1), None]:
                try:
                    norm_case(g, x, ord, axis)
                except ValueError as e:
                    if "ambiguous" not in str(e):
                        raise
                    call(g, "norm", x, ord, axis)

    # Rounding: long sums, and floating point errors with their names.
    for dtype in "efdFD":
        x = random(rng, dtype, 300)
        for ord in [None, 1, 0, inf, -inf, 3]:
            norm_case(g, x, ord)
        norm_case(g, x, None, 0)
        x = random(rng, dtype, (17, 23))
        for ord in [None, 1, 3]:
            norm_case(g, x, ord, 0)
            norm_case(g, x, ord, 1)
        for ord in [None, 1, inf, -1, -inf, "fro"]:
            norm_case(g, x, ord, (0, 1))
            norm_case(g, x, ord, (1, 0))
    a = np.arange(2000) / 5000
    b = a + 1j * np.roll(np.flip(a), 1234)
    norm_case(g, b)
    for dtype in "efdFD":
        big, tiny = np.finfo(dtype).max, np.finfo(dtype).tiny
        for v in [[big, big], [tiny, tiny], [0, 1], [0, 0], [1, inf], [1, nan], [-inf, 2], [-0.0], [big / 2, big / 2, big / 2]]:
            x = np.array(v, dtype)
            for ord in VECTOR_ORDERS:
                norm_case(g, x, ord)
                norm_case(g, x, ord, 0)
                norm_case(g, np.stack([x, x]), ord, 1)
            if np.isfinite(x).all():
                call(g, "norm", np.stack([x, x]), "fro", (0, 1))
                call(g, "norm", np.stack([x, x]), 1, (0, 1))

    conditions(g, rng)
    matrix_ranks(g, rng)
    g.save()


def conditions(g, rng):
    def cond(x, *p, **kw):
        call(g, "cond", x, *p, **kw, **cond_bound(x, *p))

    orders = [None, 2, -2, 1, -1, inf, -inf, "fro", "nuc"]
    for dtype in ALL_NUMERIC + LONGLONGS + LONGDOUBLES:
        a = np.array([[1.0, 0, 1], [0, -2, 0], [0, 0, 3]]).real.astype(dtype)
        for p in orders:
            cond(a, p)
    cond(np.eye(2))
    a = np.array([[1.0, 0, 1], [0, -2, 0], [0, 0, 3]]) * (1 + 1j)
    # (An array without dimensions is an error, but the port cannot tell it from a NumPy scalar.)
    for p in [*orders, 0, 3, "x", "", nan, 2.0, 2 + 0j, 1.0, np.float32(1), np.array([1]), "f"]:
        cond(a, p)
        cond(np.ones((2, 3)), p)
        cond(np.ones(3), p)
        cond(np.array(1.0), p)
        cond(np.zeros((0, 0)), p)
        cond(np.zeros((2, 0, 3)), p)
        cond(np.zeros((0, 3, 3)), p)
        cond(np.zeros(0), p)
    for dtype in TYPES:
        for p in orders:
            for x in [np.zeros((2, 2)), np.ones((2, 2)), np.eye(3)[[0, 1, 1]], [[0]], [[3]]]:
                cond(np.array(x, dtype), p)
        for shape in [(3, 3), (2, 3, 3), (5, 5)]:
            x = random(rng, dtype, shape)
            for p in orders:
                cond(x, p)
        for shape in [(3, 5), (5, 2), (2, 3, 2)]:
            for p in [None, 2, -2, 1]:
                cond(random(rng, dtype, shape), p)
        x = random(rng, dtype, (2, 2, 2, 2)) + 2 * np.eye(2, dtype=dtype)
        x[0, 0] = 0
        x[1, 1] = 0
        for p in orders:
            cond(x, p)
        for value in [1e3, 1e6]:
            x = with_condition(rng, dtype, 4, value)
            for p in orders:
                cond(x, p)
    for m, v in SQUARE:
        for x in variants(np.array(m)):
            for p in orders:
                cond(x, p)
    # NaN in one matrix of a stack; -inf and the order 2 depend on LAPACK's treatment of NaN.
    x = np.ones((3, 2, 2))
    x[1, 0, 1] = nan
    for p in [1, -1, "fro", inf, -inf]:
        call(g, "cond", x[1], p)
    call(g, "cond", x, None)
    call(g, "cond", x[1], 2)


def matrix_ranks(g, rng):
    for dtype in ALL_NUMERIC + LONGLONGS + LONGDOUBLES:
        i = np.eye(4).astype(dtype)
        i[-1, -1] = 0
        for x in [np.eye(4).astype(dtype), i, np.zeros((4, 4), dtype), np.ones((4, 4), dtype),
                  np.stack([i, np.eye(4).astype(dtype), 0 * i.astype(dtype)]).astype(dtype),
                  np.array([1, 0, 0, 0]).astype(dtype), np.zeros(4, dtype), np.array(1).astype(dtype), np.zeros((), dtype)]:
            call(g, "matrix_rank", x)
            call(g, "matrix_rank", x, hermitian=True)
    call(g, "matrix_rank", np.eye(4), tol=0.01, rtol=0.01)
    call(g, "matrix_rank", np.ones(3), tol=0.01, rtol=0.01)
    call(g, "matrix_rank", np.ones(3), tol=0.01)
    call(g, "matrix_rank", np.array([]))
    call(g, "matrix_rank", np.array([nan]))
    call(g, "matrix_rank", np.array(["a", ""]))
    call(g, "matrix_rank", np.ones((2, 3)), hermitian=True)
    for shape in [(0, 0), (0, 5), (5, 0), (0, 5, 5), (3, 0, 5), (2, 5, 0), (2, 3, 0, 4)]:
        call(g, "matrix_rank", np.zeros(shape))
        call(g, "matrix_rank", np.zeros(shape), tol=0.1)
        call(g, "matrix_rank", np.zeros(shape), rtol=0.1)
    x = np.zeros((4, 3, 2))
    for tol in [0.0, np.zeros(4), np.zeros((4, 1)), np.zeros(3), np.zeros((2, 4))]:
        call(g, "matrix_rank", x, rtol=tol)
        call(g, "matrix_rank", x, tol=tol)
    for dtype in TYPES:
        a = with_values(rng, dtype, 5, 4, [10, 1, 1e-3, 1e-5])
        h = with_spectrum(rng, dtype, [-10, 1, 1e-3, 0.1])
        # Not too close to a singular value or its ratio to the largest one.
        for tol in [0.5, 2, 3e-2, 3e-4, 1e-7 if dtype in "fF" else 1e-12, 20, np.float32(0.5), np.array([0.5, 3e-4]), -1, inf, nan]:
            call(g, "matrix_rank", a, tol=tol)
            call(g, "matrix_rank", a, rtol=tol)
            call(g, "matrix_rank", h, hermitian=True, tol=tol)
            call(g, "matrix_rank", h, hermitian=True, rtol=tol)
        call(g, "matrix_rank", a)
        call(g, "matrix_rank", h, hermitian=True)
    i = np.eye(4)
    i[-1, -1] = 1e-8
    call(g, "matrix_rank", i, hermitian=True, tol=0.99e-8)
    call(g, "matrix_rank", i, hermitian=True, tol=1.01e-8)
    for _ in range(10):
        x = rng.normal(size=(12, 6))
        x[:, 0] = x[:, 1] + x[:, 2]
        call(g, "matrix_rank", x)
        x = x.copy()
        x[:, 3] = x[:, 4] + x[:, 5]
        call(g, "matrix_rank", x)
        call(g, "matrix_rank", x.T.copy())


def objects():
    g = Golden("linalg", "linalg_norms_object", duplicates="skip")
    vectors = [
        np.array([3, 4], object), np.array([3.0, -4.0], object), np.array([3 + 4j, 1.0], object),
        np.array([10**20, 1], object), np.array([], object), np.array([True, 2], object),
        np.array([None, 1], object), np.array(["a"], object), np.array(3, object),
    ]
    matrices = [
        np.array([[3, 4], [1, 2]], object), np.array([[3.0, -4.0], [1.0, 2.0]], object),
        np.array([[1, 2.5, 3], [4, 5, 6]], object), np.zeros((0, 2), object),
    ]
    for x in vectors:
        norm_case(g, x)
        call(g, "vector_norm", x)
        for ord in [*VECTOR_ORDERS, "fro"]:
            for keepdims in [False, True]:
                call(g, "norm", x, ord, keepdims=keepdims)
                call(g, "norm", x, ord, 0, keepdims=keepdims)
                call(g, "vector_norm", x, ord=ord, keepdims=keepdims)
    for x in matrices:
        norm_case(g, x)
        for ord in MATRIX_ORDERS:
            for keepdims in [False, True]:
                call(g, "norm", x, ord, keepdims=keepdims)
        for ord in VECTOR_ORDERS:
            for axis in [0, 1]:
                call(g, "norm", x, ord, axis)
        call(g, "cond", x)
        call(g, "cond", x, 1)
        call(g, "matrix_rank", x)
        for name in ["eig", "eigvals", "pinv"]:
            call(g, name, x[:, :2].copy())
    call(g, "matrix_rank", vectors[0])
    call(g, "matrix_rank", np.zeros(3, object))
    # Integers that need objects.
    for ord in [2**70, -(2**70), 10**400]:
        call(g, "norm", np.array([3.0, 4.0, 5.0]), ord)
        call(g, "norm", np.array([[3.0, 4.0], [5.0, 1.0]]), ord)
    g.save()

    g = Golden("linalg", "linalg_norms_datetime", duplicates="skip")
    for dtype in ["M8[s]", "m8[s]"]:
        x = np.array([3, -4], dtype)
        for ord in [None, 1, 2, 3, inf]:
            norm_case(g, x, ord)
        call(g, "matrix_rank", x)
        call(g, "matrix_rank", np.stack([x, x]))
        call(g, "cond", np.stack([x, x]))
        for name in ["eig", "eigvals", "pinv"]:
            call(g, name, np.stack([x, x]))
    g.save()


# --- gufuncs ------------------------------------------------------------------------------


def ufunc(name, *args, **kwargs):
    return getattr(_umath_linalg, name)(*args, **kwargs)


def raising(name, *args):
    """A call that raises a FloatingPointError for invalid values, and is silent about others."""
    with np.errstate(divide="ignore", under="ignore", over="ignore", invalid="raise"):
        return getattr(_umath_linalg, name)(*args)


def without_noise(name, *args):
    """After a failure NumPy also reports what happened inside of its LAPACK: divisions by zero and
    underflow on the way to the error. Only the error itself is specified."""
    with np.errstate(divide="ignore", under="ignore", over="ignore"):
        return getattr(_umath_linalg, name)(*args)


def describe(name):
    f = getattr(_umath_linalg, name)
    return f.__name__, f.nin, f.nout, f.signature, f.types, repr(f), f.identity


def gufuncs():
    """Matrices whose vectors are known up to their signs, which the test takes out."""
    g = Golden("linalg", "linalg_spectral_gufuncs", duplicates="skip")
    rng = g.rng
    square = ["eigh_lo", "eigh_up", "eigvalsh_lo", "eigvalsh_up", "eig", "eigvals", "svd", "svd_s", "svd_f"]
    for name in [*square, "lstsq"]:
        g.case("describe", describe, name)

    def run(name, *args, **kwargs):
        g.case("gufunc", ufunc, name, *args, **kwargs)

    base = np.array([[4.0, 1, 0], [1, 3, 1], [0, 1, 1]])
    b = np.array([1.0, 2, 3])
    tall = base[:, :2].copy()
    # Types: the single precision loops really compute in single precision.
    for dtype in ALL_NUMERIC:
        a = base.astype(dtype)
        for name in square:
            run(name, a)
        run("lstsq", a[:, :2].copy(), b.astype(dtype)[:, None], 1e-3)
        run("lstsq", a[:, :2].copy(), b[:, None], np.float32(1e-3))
        run("lstsq", a[:2].copy(), b[:2, None], 1e-3)
    for dtype in ["O", "U1", "M8[s]", "V4"]:
        for name in ["eigh_lo", "eig", "svd"]:
            run(name, np.zeros((2, 2), dtype))
        run("lstsq", np.zeros((2, 2), dtype), np.eye(2), 0.1)

    # Core dimensions
    for shape in [(), (3,), (2, 3), (4, 3, 2), (0, 0), (2, 0, 0), (0, 2, 2), (0, 3), (3, 0)]:
        for name in square:
            run(name, np.ones(shape))
        run("lstsq", np.ones(shape), np.ones((3, 2)), 0.5)
    for shape in [(2, 2), (3, 2), (2, 3)]:
        a = base[: shape[0], : shape[1]].copy()
        for p in [1, 2, 3]:
            run("svd", a, out=np.zeros(p), mutates="out")
            run("lstsq", a, np.ones((shape[0], 1)), 0.1, out=(None, None, None, np.zeros(p)), mutates="out")
        run("svd_s", a, out=(np.zeros((shape[0], 2)), None, None), mutates="out")
        run("svd_f", a, out=(np.zeros((shape[0], 2)), None, None), mutates="out")
    # The residuals are NaN without full rank and with fewer equations than unknowns.
    for a in [tall, base, tall.T.copy(), np.ones((3, 2)), np.zeros((3, 2)), np.zeros((3, 0)), np.zeros((0, 3))]:
        for k in [0, 1, 2]:
            for rcond in [0.1, -1.0]:
                if a.size:
                    run("lstsq", a, np.arange(len(a) * k).reshape(len(a), k) + 1.0, rcond)
    run("lstsq", np.stack([tall, 2 * tall]), np.arange(6.0).reshape(3, 2), np.array([0.5, 1e-3]))
    run("lstsq", tall, np.arange(12.0).reshape(2, 3, 2), np.array([[0.9], [0.5], [1e-3]]))

    # out, casting, order, axes, signature
    stack = np.stack([base, 2 * base, base + 1])
    for out in layouts(np.zeros((3, 3, 3)), skip=["broadcast", "readonly"]):
        for name in ["eigh_lo", "eigh_up"]:
            run(name, stack, out=(None, out), mutates="out")
        run("svd_f", stack, out=(out, None, None), mutates="out")
        run("svd_s", stack, out=(None, None, out), mutates="out")
    for out in layouts(np.zeros((3, 3)), skip=["broadcast", "readonly"]):
        for name in ["eigvalsh_lo", "eigvalsh_up", "svd"]:
            run(name, stack, out=out, mutates="out")
    for out in layouts(np.zeros((3, 3), "D"), skip=["broadcast", "readonly"]):
        run("eigvals", stack, out=out, mutates="out")
    for out in layouts(np.zeros((2, 1)), skip=["broadcast", "readonly"]):
        run("lstsq", tall, b[:, None], 0.1, out=(out, None, None, None), mutates="out")
    for out in layouts(np.zeros(1), skip=["broadcast", "readonly"]):
        run("lstsq", tall, b[:, None], 0.1, out=(None, out, None, None), mutates="out")
    run("lstsq", tall, b[:, None], 0.1, out=(None, None, np.zeros((), "l"), None), mutates="out")
    run("lstsq", tall, b[:, None], 0.1, out=(None, None, np.zeros((), "h"), None), mutates="out")
    run("eigvals", base, out=np.zeros(3), mutates="out")
    x = base.copy()
    run("eigh_lo", x, out=(None, x), mutates=(1, "out"))
    x = base.copy()
    run("eigvalsh_lo", x, out=x[0], mutates=(1, "out"))
    for name in square[:7]:
        for signature in ["D->D", "f->f", "d->d", "F->F", "d->D", "D->d", "F->f", "f->F", "d->dd", "D->DD", "D->dD"]:
            run(name, base, signature=signature)
    for name in ["eigvalsh_lo", "eigvals", "svd"]:
        for axes in [[(0, 1), 0], [(-1, -2), 0], [(1, 2), 1], [(0, 1)], [(0, 0), 0]]:
            run(name, np.moveaxis(stack, 0, 2), axes=axes)
        for order in "CFAK":
            run(name, np.asfortranarray(stack), order=order)
        run(name, stack.astype("l"), casting="no")
        run(name, stack, keepdims=True)

    # Failures: a warning, NaN for the matrix that failed, and the others are right.
    bad = np.stack([base, base, 2 * base])
    bad[1, 1, 0] = nan
    for dtype in TYPES:
        x = bad.astype(dtype)
        for name in ["eig", "eigvals", "svd", "svd_s", "svd_f"]:
            if dtype == "F" and name[0] == "e":
                continue
            g.case("without_noise", without_noise, name, x)
            if dtype == "d":
                g.case("raising", raising, name, x)
                g.case("raising", raising, name, base)
        g.case("without_noise", without_noise, "lstsq", x, np.ones((3, 1), dtype), 1e-3)
        g.case("without_noise", without_noise, "lstsq", x[..., :2].copy(), np.ones((3, 1), dtype), 1e-3)
    g.case("raising", raising, "lstsq", bad, np.ones((3, 1)), 0.1)
    for a in [np.eye(2) * 1e200, np.eye(2) * 1e-200]:
        for name in square:
            g.case("raising", raising, name, a)
    g.save()


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    spectral()
    norms()
    objects()
    gufuncs()
