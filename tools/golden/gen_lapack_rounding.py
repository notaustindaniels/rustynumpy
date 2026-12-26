"""Golden records of LAPACK routines whose results have to agree to the last bit or for
numbers that are not finite, computed by the LAPACK inside of real NumPy.

Rounding decides whether NumPy calls a matrix singular or not positive definite, and it
depends on the instruction set. So the small factorisations are recorded for three kinds
of CPUs; the machine has to support AVX-512.

    python tools/golden/gen_lapack_rounding.py
"""

import json
import os
import subprocess
import sys

CORES = {"base": "Nehalem", "v3": "Haswell", "v4": "SkylakeX"}
if __name__ == "__main__" and "OPENBLAS_CORETYPE" not in os.environ:
    # OpenBLAS reads this when it is loaded.
    os.environ["OPENBLAS_CORETYPE"] = CORES["v4"]

import golden  # noqa: E402, I001  (must come before numpy)

import itertools  # noqa: E402

import numpy as np  # noqa: E402

import wheel_lapack  # noqa: E402
from wheel_lapack import REAL, TYPES, call, function, integers  # noqa: E402

raw = golden.raw
rng = np.random.default_rng(20260301)
nan, inf = np.nan, np.inf

# Largest order for which every bit agrees, by level, for LU and Cholesky.
SIZES = {
    "base": {"s": (3, 3), "d": (3, 3), "c": (2, 3), "z": (2, 3)},
    "v3": {"s": (10, 16), "d": (5, 8), "c": (6, 6), "z": (6, 6)},
    "v4": {"s": (6, 8), "d": (8, 32), "c": (6, 6), "z": (6, 6)},
}


def singular(n, cx, kind):
    """A matrix that is singular in exact arithmetic, or a random one."""
    if kind == 0:
        a = rng.integers(-9, 10, (n, n)) + (1j * rng.integers(-9, 10, (n, n)) if cx else 0.0)
        a[:, rng.integers(n)] = a @ rng.integers(-1, 2, n)
        return a
    if kind == 1:
        return (rng.integers(0, 9) + rng.integers(1, 9) * np.arange(n * n, dtype=float)).reshape(n, n)
    return rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cx else 0)


def semidefinite(n, cx, kind):
    if kind == 0:
        return np.cov(rng.integers(0, 9, (n, rng.integers(2, n + 2)))).reshape(n, n)
    a = singular(n, cx, 0 if kind == 1 else 2)[:, : max(1, n - (kind == 1))]
    return a @ a.conj().T


def special(tiny):
    """Pivots that are NaN or subnormal."""
    return [
        [[nan, 1], [1, 1]], [[1, nan], [1, 1]], [[1, 1], [nan, 1]], [[1, 1], [1, nan]], [[nan, 2], [1, 1]],
        [[1, 0, 0], [0, nan, 0], [0, 0, 2]], [[nan, 1, 2], [1, 1, 3], [2, 3, 4]],
        [[1, 0, 0], [0, tiny, 0], [0, 0, 2]], [[tiny, 1], [2 * tiny, 1]], [[tiny, 1], [tiny / 8, 3]],
    ]


def factors(level):
    for p, (lu, cholesky) in SIZES[level].items():
        dt, cx = TYPES[p], p in "cz"
        matrices = [singular(n, cx, i % 3) for n in range(1, lu + 1) for i in range(18)]
        matrices += map(np.array, special(float(np.finfo(dt).tiny) / 64))
        for a in matrices:
            n = len(a)
            r, ipiv, info = np.asfortranarray(a.astype(dt)), integers(n), integers(1)
            a = r.T.copy()
            call(p + "getrf", n, n, r, n, ipiv, info)
            yield {"op": "getrf", "level": level, "type": p, "n": n, "a": raw(a), "out": raw(r.T),
                   "ipiv": (ipiv - 1).tolist(), "info": int(info[0])}
        for n in range(1, cholesky + 1):
            for i in range(12 if n <= 8 else 1):
                r, info = np.asfortranarray(semidefinite(n, cx, i % 3).astype(dt)), integers(1)
                r[np.triu_indices(n, 1)] = 0
                a = r.T.copy()
                call(p + "potrf", "L", n, r, n, info)
                yield {"op": "potrf", "level": level, "type": p, "n": n, "a": raw(a), "out": raw(r.T),
                       "info": int(info[0])}


def not_finite():
    """Functions of numbers that are not finite, and scaling by and of them."""
    outputs = {"las2": 2, "lasv2": 6, "lae2": 2, "laev2": 4, "lartg": 3, "ladiv": 2}
    inputs = {"las2": 3, "lasv2": 3, "lae2": 3, "laev2": 3, "lartg": 2, "ladiv": 4}
    for p in "sd":
        dt = TYPES[p]
        for op, count in inputs.items():
            values = [0, 1, nan, inf] if count == 4 else [0, 1, -2, nan, inf, -inf]
            args = np.array(list(itertools.product(values, repeat=count)), dt)
            args = args[~np.isfinite(args).all(1)]
            result = np.zeros((len(args), outputs[op]), dt)
            for a, r in zip(args, result):
                call(p + op, *(a[i : i + 1].copy() for i in range(count)), *(r[i : i + 1] for i in range(len(r))))
            yield {"op": op, "type": p, "x": raw(args), "out": raw(result)}
    for p, dt in TYPES.items():
        # Real numbers, or pairs of real and imaginary parts.
        a = np.array(list(itertools.product([0, 2, nan, inf, -inf], repeat=1 + (p in "cz"))), REAL[p]).ravel().view(dt)
        for cfrom, cto in ((3, 1), (1, 1), (1, 0), (inf, 1), (1, inf), (np.finfo(REAL[p]).tiny, 7)):
            r, info = a.copy(), integers(1)
            cfrom, cto = np.array([cfrom], REAL[p]), np.array([cto], REAL[p])
            call(p + "lascl", "G", 0, 0, cfrom, cto, len(r), 1, r, len(r), info)
            assert info[0] == 0
            yield {"op": "lascl", "type": p, "cfrom": raw(cfrom), "cto": raw(cto), "a": raw(a), "out": raw(r)}


def squares():
    """Sums of squares, whose errors must not grow with the number of elements."""
    for p, dt in TYPES.items():
        real = REAL[p]
        info = np.finfo(real)

        def numbers(*shape):
            v = rng.standard_normal(shape) + (1j * rng.standard_normal(shape) if p in "cz" else 0)
            return np.asfortranarray(v.astype(dt))

        scales = [1, info.tiny, info.max / 100, np.sqrt(info.max), np.sqrt(info.tiny)]
        for x, y in itertools.product(scales, repeat=2):
            a = numbers(12)
            a[::3] *= real(x)
            a[1::3] *= real(y)
            for scale, sumsq in ((0, 1), (1, 0), (2, 3), (info.max / 4, 5), (info.tiny * 2, 5), (0.5, info.max / 8),
                                 (3, info.tiny * 4), (nan, 1)):
                start = np.array([scale, sumsq], real)
                r = start.copy()
                call(p + "lassq", len(a), a, 1, r[:1], r[1:])
                yield {"op": "lassq", "type": p, "a": raw(a), "start": raw(start), "out": raw(r)}
        a = numbers(50, 30)
        value = function(p + "lange", "F", 50, 30, a, 50, np.zeros(1, real))
        yield {"op": "lange", "type": p, "m": 50, "n": 30, "a": raw(a.T), "out": raw([value], real)}


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] in CORES:
        level = sys.argv[1]
        name = wheel_lapack.core_name()
        assert name == CORES[level], name
        for record in factors(level):
            print(json.dumps(record))
    else:
        records = [*not_finite(), *squares()]
        for level, core in CORES.items():
            run = subprocess.run([sys.executable, __file__, level], env={**os.environ, "OPENBLAS_CORETYPE": core},
                                 check=True, capture_output=True, text=True)
            records += map(json.loads, run.stdout.splitlines())
        golden.write_records("linalg", "lapack_rounding", records)
