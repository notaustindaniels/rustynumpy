"""Golden records of every BLAS routine, computed by the OpenBLAS library that NumPy
bundles and called through ctypes. They pin down the meaning of every option
(side, uplo, trans, diag, conjugations) independently of our own code. Their last bits
depend on the CPU, so the test allows for rounding errors.

    python tools/golden/gen_blas.py
"""

import golden  # noqa: I001  (must come before numpy)

import ctypes
import itertools
import math
import pathlib
import random

import numpy as np

(library,) = (pathlib.Path(np.__file__).parents[1] / "numpy.libs").glob("libscipy_openblas64_*.so")
blas = ctypes.CDLL(str(library))

M, N, K, LD = 7, 5, 4, 9
TYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}


def arg(v):
    """Fortran passes everything by reference."""
    if isinstance(v, np.ndarray):
        return v.ctypes.data_as(ctypes.c_void_p)
    if isinstance(v, str):
        return ctypes.c_char_p(v.encode())
    return ctypes.byref(ctypes.c_int64(v))


def call(name, *args, result=None):
    f = getattr(blas, f"scipy_{name}_64_")
    f.restype = result
    return f(*map(arg, args))


def records():
    rng = np.random.default_rng(20260101)
    for p, dt in TYPES.items():
        dt = np.dtype(dt)
        cx = dt.kind == "c"
        real = np.empty(0, dt).real.dtype

        def numbers(*shape):
            v = rng.uniform(-1, 1, shape)
            if cx:
                v = v + 1j * rng.uniform(-1, 1, shape)
            return np.asfortranarray(v.astype(dt))

        a, b, c = numbers(LD, LD), numbers(LD, LD), numbers(LD, LD)
        # A well conditioned triangle.
        t = np.asfortranarray(a + (3 * np.eye(LD)).astype(dt))
        alpha, beta = numbers(1), numbers(1)
        ralpha, rbeta = alpha.real.copy(), beta.real.copy()
        x, y = numbers(LD), numbers(LD)
        yield {
            "op": "inputs", "type": p, "m": M, "n": N, "k": K, "ld": LD,
            "a": golden.raw(a.T), "b": golden.raw(b.T), "c": golden.raw(c.T), "t": golden.raw(t.T),
            "alpha": golden.raw(alpha), "beta": golden.raw(beta), "x": golden.raw(x), "y": golden.raw(y),
        }

        def out(op, result, **options):
            # Only the part the routine may write; the test checks the rest itself.
            return {"op": op, "type": p, **options, "out": golden.raw(result.T)}

        trans = "NTC" if cx else "NT"
        he = "he" if cx else "sy"

        for ta, tb in itertools.product(trans, trans):
            r = c.copy(order="F")
            call(p + "gemm", ta, tb, M, N, K, alpha, a, LD, b, LD, beta, r, LD)
            yield out("gemm", r[:M, :N], ta=ta, tb=tb)
        for ta in trans:
            r = y.copy()
            call(p + "gemv", ta, M, N, alpha, a, LD, x, 1, beta, r, 1)
            yield out("gemv", r[: M if ta == "N" else N], ta=ta)
        for conj, name in ((False, "geru"), (True, "gerc")) if cx else ((False, "ger"),):
            r = a.copy(order="F")
            call(p + name, M, N, alpha, x, 1, y, 1, r, LD)
            yield out("ger", r[:M, :N], conj=conj)

        for uplo in "UL":
            r = y.copy()
            call(p + he + "mv", uplo, M, alpha, a, LD, x, 1, beta, r, 1)
            yield out("hemv", r[:M], uplo=uplo)
            r = a.copy(order="F")
            call(p + he + "r2", uplo, M, alpha, x, 1, y, 1, r, LD)
            yield out("her2", r[:M, :M], uplo=uplo)
            for ta in "NC" if cx else "NT":
                r = c.copy(order="F")
                call(p + he + "rk", uplo, ta, M, K, ralpha, a, LD, rbeta, r, LD)
                yield out("herk", r[:M, :M], uplo=uplo, ta=ta)
                r = c.copy(order="F")
                call(p + he + "r2k", uplo, ta, M, K, alpha, a, LD, b, LD, rbeta if cx else beta, r, LD)
                yield out("her2k", r[:M, :M], uplo=uplo, ta=ta)
            for side in "LR":
                r = c.copy(order="F")
                call(p + he + "mm", side, uplo, M, N, alpha, a, LD, b, LD, beta, r, LD)
                yield out("hemm", r[:M, :N], uplo=uplo, side=side)
            if cx:
                r = y.copy()
                call(p + "symv", uplo, M, alpha, a, LD, x, 1, beta, r, 1)
                yield out("symv", r[:M], uplo=uplo)
                for ta in "NT":
                    r = c.copy(order="F")
                    call(p + "syrk", uplo, ta, M, K, alpha, a, LD, beta, r, LD)
                    yield out("syrk", r[:M, :M], uplo=uplo, ta=ta)
                    r = c.copy(order="F")
                    call(p + "syr2k", uplo, ta, M, K, alpha, a, LD, b, LD, beta, r, LD)
                    yield out("syr2k", r[:M, :M], uplo=uplo, ta=ta)
                for side in "LR":
                    r = c.copy(order="F")
                    call(p + "symm", side, uplo, M, N, alpha, a, LD, b, LD, beta, r, LD)
                    yield out("symm", r[:M, :N], uplo=uplo, side=side)
            for ta, diag in itertools.product(trans, "NU"):
                for name in ("trmv", "trsv"):
                    r = x.copy()
                    call(p + name, uplo, ta, diag, M, t, LD, r, 1)
                    yield out(name, r[:M], uplo=uplo, ta=ta, diag=diag)
                for name, side in itertools.product(("trmm", "trsm"), "LR"):
                    r = b.copy(order="F")
                    call(p + name, side, uplo, ta, diag, M, N, alpha, t, LD, r, LD)
                    yield out(name, r[:M, :N], side=side, uplo=uplo, ta=ta, diag=diag)

        # Level 1, with increments. OpenBLAS returns complex numbers in ways that
        # ctypes does not know, so the products go through the CBLAS functions.
        for conj in (False, True) if cx else (False,):
            r = np.zeros(1, dt)
            if cx:
                f = getattr(blas, f"scipy_cblas_{p}dot{'c' if conj else 'u'}_sub64_")
                f.restype = None
                f(ctypes.c_int64(4), arg(x), ctypes.c_int64(2), arg(y), ctypes.c_int64(1), arg(r))
            else:
                kind = ctypes.c_float if p == "s" else ctypes.c_double
                r[0] = call(p + "dot", 4, x, 2, y, 1, result=kind)
            yield out("dot", r, conj=conj)
        r = y.copy()
        call(p + "axpy", 4, alpha, x, 2, r, 1)
        yield out("axpy", r[:4])
        r = x.copy()
        call(p + "scal", LD, alpha, r, 1)
        yield out("scal", r)
        r = x.copy()
        call({"s": "sscal", "d": "dscal", "c": "csscal", "z": "zdscal"}[p], LD, ralpha, r, 1)
        yield out("scal_real", r)
        r, q = x.copy(), y.copy()
        cs, sn = np.array([0.6], real), np.array([0.8], real)
        call({"s": "srot", "d": "drot", "c": "csrot", "z": "zdrot"}[p], LD, r, 1, q, 1, cs, sn)
        yield out("rot", np.concatenate([r, q]))
        kind = ctypes.c_float if real == np.float32 else ctypes.c_double
        value = call({"s": "sasum", "d": "dasum", "c": "scasum", "z": "dzasum"}[p], LD, x, 1, result=kind)
        yield out("asum", np.array([value], real))
        value = call(f"i{p}amax", LD, x, 1, result=ctypes.c_int64)
        yield {"op": "iamax", "type": p, "out": value - 1}

    # Norms over the whole range of the types. `math.hypot` is correctly rounded
    # to within one unit in the last place, and knows no overflow.
    random.seed(7)
    for code, dt, low, high in (("f4", np.float32, -44, 38), ("f8", np.float64, -322, 308)):
        for _ in range(150):
            n = random.choice([1, 2, 3, 5, 17, 64, 65])
            top = random.uniform(low, high - 1)
            spread = random.choice([0, 1, 30])
            v = [
                random.uniform(-1, 1) * 10.0 ** max(top - random.uniform(0, spread), -323)
                for _ in range(n)
            ]
            v = np.array(v, dt)
            norm = dt(math.hypot(*map(float, v)))
            if np.isfinite(norm):
                yield {"op": "nrm2", "type": code, "x": golden.raw(v), "out": golden.raw([norm], dt)}


def special_records():
    """Products with inf and NaN by NumPy itself. The operands are small integers, so
    that everything but the pattern of inf and NaN is exact, too."""
    rng = np.random.default_rng(99)
    for p, dt in TYPES.items():

        def numbers(*shape):
            def part():
                v = rng.integers(-2, 3, shape).astype(np.float64)
                return np.where(rng.random(shape) < 0.05, rng.choice([np.nan, np.inf, -np.inf], shape), v)

            v = np.empty(shape, np.complex128)
            v.real = part()
            v.imag = part() if rng.random() < 0.5 else 0
            return (v if p in "cz" else v.real).astype(dt)

        for _ in range(60):
            # At least two rows and columns: NumPy has other loops for the rest.
            m, n, k = (int(v) for v in rng.integers(2, 20, 3))
            a, b, x, y = numbers(m, k), numbers(k, n), numbers(k), numbers(k)
            with np.errstate(invalid="ignore"):
                ab, ax, dot, vdot = a @ b, a @ x, np.dot(x, y), np.vdot(x, y)
            yield {
                "op": "special", "type": p, "m": m, "n": n, "k": k,
                "a": golden.raw(a), "b": golden.raw(b), "x": golden.raw(x), "y": golden.raw(y),
                "ab": golden.raw(ab), "ax": golden.raw(ax),
                "dot": golden.raw([dot], dt), "vdot": golden.raw([vdot], dt),
            }


golden.write_records("math", "blas", itertools.chain(records(), special_records()))
