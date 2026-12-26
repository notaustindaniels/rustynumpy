"""Random golden cases for the second half of `numpy.linalg`: `linalg_spectral_random`.

Where `gen_linalg_spectral.py` goes through options one by one, this mixes them: any dtype, shape,
stack and memory layout with any order, axes and tolerance, also those that do not fit together, and
matrices with small integers, wide ranges, low rank and structure. The error bounds are those of the
other generator, whose text explains them.
"""

import warnings

from golden import *  # must come before numpy
import numpy as np
from gen_linalg_basic import random, unitary, wide
from gen_linalg_spectral import (
    call, cond_bound, eig_bound, is_single, lstsq_bound, norm_bound, pinv_bound, ufunc, usable,
)
from numpy import linalg
from numpy.linalg import _umath_linalg

nan, inf = np.nan, np.inf

g = Golden("linalg", "linalg_spectral_random", duplicates="skip")
rng = g.rng


def pick(*options):
    return options[rng.integers(len(options))]


def layout(a):
    """The same elements, often with another order, step, byte order or alignment."""
    kind = rng.integers(8)
    if a.ndim == 0 or kind > 5:
        return a
    if kind == 0:
        return np.asfortranarray(a)
    if kind == 1:
        return a.astype(a.dtype.newbyteorder())
    if kind == 2:
        backwards = (slice(None, None, -1),) * a.ndim
        return a[backwards].copy()[backwards]
    if kind == 3:
        view = np.zeros([2 * n for n in a.shape], a.dtype)[(slice(None, None, 2),) * a.ndim]
        view[...] = a
        return view
    if kind == 4 and a.size and a.dtype.kind in "fciub":
        view = np.zeros(a.nbytes + 1, "B")[1:].view(a.dtype).reshape(a.shape)
        view[...] = a
        return view
    order = rng.permutation(a.ndim)
    return a.transpose(order).copy().transpose(np.argsort(order))


# --- matrices -----------------------------------------------------------------------------


def normal(dtype, m, n):
    return random(rng, "D" if np.dtype(dtype).kind == "c" else "d", (m, n))


def matrix(dtype, m, n):
    kind = pick("integers", "sparse", "graded", "low rank", "triangle", "band", "scaled", "toeplitz")
    a = normal(dtype, m, n)
    if kind == "integers":
        a = np.round(pick(1, 2, 50) * a)
    elif kind == "sparse":
        a = a * (rng.random((m, n)) < 0.3)
    elif kind == "graded":
        a = a * 10.0 ** rng.integers(-3, 4, n)
    elif kind == "low rank":
        k = max(1, min(m, n) // 2)
        a = normal(dtype, m, k) @ normal(dtype, k, n)
    elif kind == "triangle":
        a = np.triu(a)
    elif kind == "band":
        a = np.triu(np.tril(a, 1), -1)
    elif kind == "scaled":
        a = a * pick(1e-12, 1e10)
    elif kind == "toeplitz":
        diagonals = rng.integers(-3, 4, m + n)
        a = a * 0 + [[diagonals[n + i - j] for j in range(n)] for i in range(m)]
    if np.dtype(dtype).kind in "biu":
        a = np.clip(np.round(a), 0 if np.dtype(dtype).kind == "u" else -100, 100)
    return a.astype(dtype)


def separated(dtype, m, n, hermitian):
    """A matrix whose singular values, or eigenvalues, are far apart from each other and from zero."""
    k = min(m, n)
    if hermitian:
        u = unitary(rng, dtype, m)
        a = (u * (3.0 * (np.arange(m) - m // 2) + 1 + rng.random(m))) @ u.conj().T
        return ((a + a.conj().T) / 2).astype(dtype)
    s = np.arange(k, 0, -1.0) + 0.3 * rng.random(k)
    return ((unitary(rng, dtype, m)[:, :k] * s) @ unitary(rng, dtype, n)[:k]).astype(dtype)


def lower_part(a):
    """The Hermitian matrices that `hermitian=True` sees."""
    a = wide(a)
    lower = np.tril(a, -1)
    diagonal = np.where(np.eye(a.shape[-1], dtype=bool), a.real, 0)
    return lower + lower.conj().swapaxes(-1, -2) + diagonal


def decomposition():
    name = pick("eig", "eigh", "eigh", "eigvalsh", "svd", "svd", "svdvals", "pinv", "lstsq", "cond")
    dtype = pick(*"fddFDD", "l", "?", "B")
    m, n = pick(1, 2, 3, 4, 5, 6, 8, 13), pick(1, 2, 3, 4, 5, 6, 8, 13)
    square = name[:3] == "eig" or rng.random() < 0.3
    a = matrix(dtype, m, m if square else n)
    if name == "eig":
        # The order of the eigenvalues of other matrices depends on rounding.
        a = normal(dtype, m, m).astype(dtype if dtype in "fdFD" else "d")
        call(g, name, layout(a), **eig_bound(a))
    elif name in ("eigh", "eigvalsh"):
        call(g, name, layout(a), UPLO=pick("L", "U"))
    elif name == "svd":
        options = {"full_matrices": pick(True, False), "compute_uv": pick(True, True, False)}
        if square:
            options["hermitian"] = True
        call(g, name, layout(a), **options)
    elif name == "svdvals":
        call(g, name, layout(a))
    elif name == "lstsq":
        b = matrix(pick(*"fdFDl"), a.shape[0], pick(1, 2, 3))
        if rank_is_clear(a, 1e-6):
            call(g, name, layout(a), layout(b), rcond=1e-6, **lstsq_bound(a, b, 1e-6))
    elif name == "pinv":
        seen = lower_part(a).astype(a.dtype if dtype in "fdFD" else "d") if square else a
        if rank_is_clear(seen, 1e-4):
            call(g, name, layout(a), rcond=1e-4, hermitian=square, **pinv_bound(seen, 1e-4))
    else:
        p = pick(None, 2, -2, 1, -1, inf, -inf, "fro", "nuc")
        s = linalg.svdvals(wide(a))
        if not square or s[-1] > 1e-6 * s[0]:
            call(g, name, layout(a), p, **cond_bound(a, p))


def rank_is_clear(a, limit):
    """No singular value is close to the limit, or is lost in the rounding errors of `float32`."""
    s = linalg.svdvals(wide(a))
    return s[0] > 0 and not ((s > limit * s[0] / 100) & (s < limit * s[0] * 100)).any()


# --- arguments that need not fit ----------------------------------------------------------


def any_array():
    dtype = pick(*"dddfDFl?eg", "S3", "U2")
    shape = tuple(int(n) for n in rng.integers(0, 4, pick(0, 1, 2, 2, 2, 2, 3)))
    if len(shape) > 1 and rng.random() < 0.6:
        shape = shape[:-1] + shape[-2:-1]
    if dtype in ("S3", "U2"):
        return np.full(shape, "1", dtype)
    a = np.array(rng.integers(1, 9, shape), float)
    if a.size and len(shape) > 1:
        for i in np.ndindex(shape[:-2]):
            a[i] = separated("d", *shape[-2:], shape[-1] == shape[-2])
        if dtype == "l":
            a = np.round(5 * a)
    if a.size and dtype != "l" and rng.random() < 0.1:
        a.flat[0] = nan
    return a.astype(dtype)


def tolerance():
    return pick(
        0.01, 1e-3, 1, True, 1j, np.float32(0.01), np.array([0.1, 1e-3]), np.array([[0.1]]),
        np.array([1e-3]), np.array([]), np.array([0.1, 0.02, 0.003]),
    )


def arguments():
    a = any_array()
    name = pick("eigh", "svd", "svdvals", "lstsq", "pinv", "pinv", "cond", "matrix_rank", "matrix_rank")
    if name == "eigh":
        call(g, name, a, UPLO=pick("L", "u", "x"))
    elif name == "svd":
        call(g, name, a, compute_uv=pick(True, False), hermitian=pick(True, False))
    elif name == "svdvals":
        call(g, name, a)
    elif name == "lstsq":
        b = any_array()
        bound = lstsq_bound(a, b, 1e-3) if a.ndim == 2 and b.ndim in (1, 2) else {}
        call(g, name, a, b, rcond=tolerance(), **bound)
    elif name == "pinv":
        hermitian = pick(True, False, False)
        bound = {}
        if usable(a) and a.ndim > 1:
            seen = lower_part(a) if hermitian and a.shape[-1] == a.shape[-2] else a
            bound = pinv_bound(seen, 1e-3)
            if bound:
                bound = {"atol_": 1e2 * bound["atol_"] + (1e-5 if is_single(a) else 0)}
        call(g, name, a, **{pick("rcond", "rtol"): tolerance()}, hermitian=hermitian, **bound)
    elif name == "cond":
        p = pick(None, 2, -2, 1, inf, "fro", "nuc", 0, 3, "x", True, -2.0, 1j, np.array([1]))
        call(g, name, a, p, **cond_bound(a, p if type(p) in (int, float, str) else None))
    else:
        call(g, name, a, **{pick("tol", "rtol"): tolerance()}, hermitian=pick(True, False, False))


# --- norms --------------------------------------------------------------------------------

EDGES = np.array([0.0, -0.0, inf, -inf, nan, 1, 2, -1])
ORDERS = [
    None, "fro", "f", "nuc", 0, 1, 2, -1, -2, inf, -inf, 3, 4, 0.5, -0.5, 2.5, 1 / 3, -3, 1e-3, nan,
    np.float32(3), np.float64(0.5), np.float32(2), np.int64(3), np.array(2.5), np.float16(1.5),
]


def norm():
    dtype = pick(*"eeffdddFFDD", "l", "?", "b", "Q")
    shape = tuple(int(n) for n in rng.choice([0, 1, 2, 3, 4, 7, 9, 17], pick(0, 1, 1, 2, 2, 2, 3, 4)))
    if np.prod(shape) > 100:
        shape = shape[:2]
    kind = pick("normal", "integers", "range", "edges")

    def numbers():
        x = rng.normal(size=shape)
        if kind == "integers":
            return np.round(3 * x)
        if kind == "range":
            return x * 10.0 ** rng.integers(-3, 4, shape)
        return np.where(rng.random(shape) < 0.3, rng.choice(EDGES, shape), x) if kind == "edges" else x

    x = numbers()
    if np.dtype(dtype).kind == "c":
        z = np.empty(shape, "D")
        z.real, z.imag = x, numbers()
        x = z
    with np.errstate(all="ignore"):
        x = layout(np.asarray(x).astype(dtype))
    ord, keepdims, name = pick(*ORDERS), pick(True, False), pick("norm", "norm", "norm", "vector_norm", "matrix_norm")
    number = ord.item() if isinstance(ord, (np.generic, np.ndarray)) else ord
    if name == "matrix_norm":
        call(g, name, x, ord=ord, keepdims=keepdims, **norm_bound(x, number, (0, 1)))
        return
    axis = None
    if x.ndim and rng.random() < 0.8:
        count = pick(1, min(2, x.ndim), min(2, x.ndim), int(rng.integers(0, x.ndim + 1)))
        axis = tuple(int(i) - pick(0, 0, x.ndim) for i in rng.permutation(x.ndim)[:count])
        if count == 1:
            axis = pick(axis, axis[0])
    bound = norm_bound(x, number, axis if name == "norm" else 0)
    call(g, name, x, ord=ord, axis=axis, keepdims=keepdims, **bound)


# --- gufuncs ------------------------------------------------------------------------------


def generalized_ufunc():
    """Stacks and outputs with any layout and precision."""
    names = ["eigh_lo", "eigh_up", "eigvalsh_lo", "eigvalsh_up", "eig", "eigvals", "svd", "svd_s", "svd_f"]
    name, dtype = pick(*names, "lstsq", "lstsq", "lstsq"), pick(*"fdFD")
    m, n = int(rng.integers(1, 6)), int(rng.integers(1, 6))
    stack = pick((), (), (2,), (2, 2), (1,), (0,), (2, 1))
    hermitian = name[:3] == "eig"
    if hermitian:
        n = m
    a = np.zeros(stack + (m, n), dtype)
    for i in np.ndindex(stack):
        a[i] = separated(dtype, m, n, hermitian)
    args = [layout(a)]
    if name == "lstsq":
        b = random(rng, dtype, pick((), stack, (1, *stack)) + (m, pick(1, 2, 3)))
        args += [layout(b), pick(1e-3, 0.0, np.full(stack, 1e-3), np.float32(1e-3))]
    if rng.random() < 0.5:
        g.case("gufunc", ufunc, name, *args, order=pick("C", "F", "A", "K"))
        return
    results = getattr(_umath_linalg, name)(*args)
    out = []
    for r in results if isinstance(results, tuple) else (results,):
        r = np.asarray(r)
        other = {"f": "d", "d": "f", "F": "D", "D": "F"}
        dtype = pick(r.dtype.char, r.dtype.char, r.dtype.char, other.get(r.dtype.char, "i"))
        out.append(pick(None, *[layout(np.full(r.shape, 7, dtype))] * 5))
    if any(r is not None for r in out):
        g.case("gufunc", ufunc, name, *args, out=tuple(out), mutates=("out",))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for kind, count in [(decomposition, 350), (arguments, 800), (norm, 1500), (generalized_ufunc, 300)]:
        for _ in range(count):
            kind()
    g.save()
