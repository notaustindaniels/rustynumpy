"""Golden records of the gufuncs behind `numpy.linalg.eig` and `eigvals`, with LAPACK's left eigenvectors and
condition numbers from the library that they call.

    python tools/golden/gen_lapack_geev.py
"""

import golden  # noqa: I001  (must come before numpy)

import numpy as np

from wheel_lapack import REAL, TYPES, call, integers

raw = golden.raw
umath = np.linalg._umath_linalg
rng = np.random.default_rng(20260418)
COMPLEX = {"s": np.complex64, "d": np.complex128, "c": np.complex64, "z": np.complex128}


def col(a):
    """Elements in the order of columns."""
    return raw(np.asarray(a).T)


def split_mix(seed, n):
    """`n` numbers of the SplitMix64 generator, which the test has, too."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.uint64(0x9E37_79B9_7F4A_7C15) * np.arange(1, n + 1, dtype=np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58_476D_1CE4_E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D0_49BB_1331_11EB)
        return z ^ (z >> np.uint64(31))


def seeded(dt, seed, n):
    """A matrix that both sides can make."""
    cx = np.dtype(dt).kind == "c"
    v = (split_mix(seed, n * n * (1 + cx)) >> np.uint64(11)).astype(np.float64) / 2**52 - 1
    if cx:
        v = v[::2] + 1j * v[1::2]
    return np.asfortranarray(v.reshape(n, n).T.astype(dt))


def geev(p, a, jobs="VV"):
    """Eigenvalues, left and right eigenvectors of LAPACK as complex numbers."""
    n, dt = len(a), TYPES[p]
    vl, vr = np.zeros((n, n), dt, "F"), np.zeros((n, n), dt, "F")
    work, info = np.zeros(40 * n + 400, dt), integers(1)
    if p in "cz":
        w, rwork = np.zeros(n, dt), np.zeros(2 * n, REAL[p])
        call(p + "geev", *jobs, n, a.copy("F"), n, w, vl, n, vr, n, work, len(work), rwork, info)
    else:
        wr, wi = np.zeros(n, dt), np.zeros(n, dt)
        call(p + "geev", *jobs, n, a.copy("F"), n, wr, wi, vl, n, vr, n, work, len(work), info)
        w = (wr + 1j * wi).astype(COMPLEX[p])
        vl, vr = (v.astype(COMPLEX[p]) for v in (vl, vr))
        for i in np.flatnonzero(wi > 0):
            for v in (vl, vr):
                v[:, i] = v[:, i] + 1j * v[:, i + 1]
                v[:, i + 1] = v[:, i].conj()
    assert info[0] == 0
    return w, vl, vr


def record(p, a, **extra):
    n = len(a)
    lw, vl, vr = geev(p, a)
    if p == "c":
        # There is no gufunc for this type.
        values, vectors, w = lw, vr, geev(p, a, "NN")[0]
    else:
        # `np.linalg.eig` and `eigvals` compute single precision in double precision; the
        # gufuncs behind them do not.
        values, vectors = umath.eig(a)
        w = umath.eigvals(a)
    assert values.dtype == w.dtype == COMPLEX[p]
    if p in "dz" and n < 100:
        # Real numbers if all eigenvalues are real.
        assert np.array_equal(np.linalg.eigvals(a), w)
    if n < 10:
        assert np.array_equal(values, lw) and np.array_equal(vectors, vr)
    # The reciprocal condition numbers.
    s = np.abs(np.sum(vl.conj() * vr, axis=0))
    r = {**extra, "type": p, "n": n, "w": raw(values), "s": raw(s, np.float32)}
    if n < 10:
        r["only"] = raw(w)
    return r, vl, vr


def random(p):
    for n in [*range(61), 75, 76, 100, 150, 300]:
        a = seeded(TYPES[p], n, n)
        if n == 0:
            values, vectors = np.linalg.eig(a)
            assert values.shape == (0,) and vectors.shape == (0, 0)
            continue
        yield record(p, a, op="random", seed=n)[0]


def companion(roots):
    c = np.poly(roots)
    n = len(roots)
    a = np.zeros((n, n), c.dtype)
    a[0] = -c[1:] / c[0]
    a[np.arange(1, n), np.arange(n - 1)] = 1
    return a


def matrices(p):
    """Names, matrices and what the test may expect: "bits" are the same eigenvalues in the
    same order, "order" is the same order, "set" are the same values in any order."""
    cx = p in "cz"
    unit = 1j if cx else 1

    def u(*shape):
        v = rng.uniform(-1, 1, shape)
        return v + 1j * rng.uniform(-1, 1, shape) if cx else v

    def ints(low, high, *shape):
        v = rng.integers(low, high + 1, shape)
        return v + 1j * rng.integers(low, high + 1, shape) if cx else v

    for n in (1, 2, 5, 9):
        yield "diagonal", "bits", np.diag(u(n))
        yield "upper triangular", "bits", np.triu(u(n, n))
        yield "lower triangular", "bits", np.tril(u(n, n))
        yield "zero", "bits", np.zeros((n, n))
        yield "identity", "bits", np.eye(n)
        yield "ones", "set", np.ones((n, n))
        order = rng.permutation(n)
        yield "permuted triangular", "bits", np.triu(u(n, n))[np.ix_(order, order)]
        yield "unit", "bits", np.eye(n)[:, ::-1] * (np.arange(n) == 0)
    # Isolated eigenvalues around a block that has to be solved.
    for n, k in ((5, 2), (7, 3), (9, 4)):
        a = np.triu(u(n, n))
        a[1 : 1 + k, 1 : 1 + k] = u(k, k)
        order = rng.permutation(n)
        yield "partly triangular", "order", a[np.ix_(order, order)]
        a = np.zeros((n, n), complex if cx else float)
        a[:k, :k], a[k:, k:] = u(k, k), u(n - k, n - k)
        yield "block diagonal", "order", a
    for roots in ([1, 2], [3, 2, 1], [1, -1, 1j, -1j], [5, 4, 3, 2, 1], [0.5, -2, 3, 1 + 2j, 1 - 2j], [0, 1, 2, 3]):
        a = companion(np.array(roots))
        yield "companion", "order", a if cx else a.real
        yield "transposed companion", "order", a.T if cx else a.real.T
    for n in (2, 2, 3, 3, 3, 4, 4, 4, 5, 6):
        yield "integers", "order", ints(-3, 3, n, n)
        yield "small integers", "set", ints(0, 1, n, n)
    yield "documentation", "order", np.array([[1, -1], [1, 1]])
    yield "documentation", "order", np.array([[1 + 1e-9, 0], [0, 1 - 1e-9]])
    yield "documentation", "order", np.array([[1, unit], [-unit, 1]])
    yield "magic", "order", np.array([[2, 7, 6], [9, 5, 1], [4, 3, 8]])
    yield "counting", "set", np.arange(9).reshape(3, 3)
    yield "counting", "set", np.arange(16).reshape(4, 4)
    # Defective matrices.
    for n in (2, 3, 5, 8):
        jordan = np.eye(n, k=1) + 2 * unit * np.eye(n)
        yield "jordan", "bits", jordan
        yield "transposed jordan", "bits", jordan.T
        yield "nilpotent", "bits", np.eye(n, k=1)
        x = ints(-2, 2, n, n) + 5 * np.eye(n)
        yield "similar to jordan", "set", x @ jordan @ np.linalg.inv(x)
        y = np.linalg.qr(u(n, n))[0]
        values = np.repeat([1, 2, -1], n)[:n]
        yield "repeated", "set", y * values @ y.conj().T
        yield "orthogonal", "set", y
        yield "cyclic", "set", np.roll(np.eye(n), 1, 0)
        if not cx and n % 2 == 0:
            block = np.kron(np.eye(n // 2), [[1, 2], [-2, 1]])
            block += np.kron(np.eye(n // 2, k=1), np.eye(2))
            yield "conjugate jordan", "set", block
    # Badly scaled rows and columns.
    small = p in "sc"
    span = 5 if small else 10
    for n in (3, 5, 8, 20):
        f = 10.0 ** rng.uniform(-span, span, n)
        yield "similar by scaling", "set", u(n, n) * f[:, None] / f
        yield "scaled rows", "set", u(n, n) * f[:, None]
        yield "graded", "set", u(n, n) * f[:, None] * f
    limit = np.finfo(REAL[p])
    for n in (2, 4, 7):
        for f in (limit.tiny, limit.tiny * 1e4, limit.max / 16, limit.max / 1e4):
            yield "extreme", "order", u(n, n) * float(f)
    # Nearly singular ones.
    for n in (3, 6, 12):
        a = u(n, n - 1) @ u(n - 1, n)
        yield "singular", "set", a
        yield "nearly singular", "set", a + float(limit.eps) * 100 * u(n, n)
    for n in (4, 8, 12):
        yield "hilbert", "set", 1 / (np.arange(n)[:, None] + np.arange(n) + 1)
        yield "frank", "set", np.triu(np.minimum.outer(np.arange(n, 0, -1), np.arange(n, 0, -1)), -1)
        yield "toeplitz", "set", 4 * np.eye(n) - np.eye(n, k=1) * 2 - np.eye(n, k=-1)


def listed(p):
    for name, expect, a in matrices(p):
        a = np.asfortranarray(np.asarray(a).astype(TYPES[p]))
        r, vl, vr = record(p, a, op="listed", name=name, expect=expect)
        r["a"] = col(a)
        if len(a) <= 9:
            r.update(vl=col(vl), vr=col(vr))
        yield r


def large(p):
    """Eigenvalues that come in clusters, or matrices that deflate often."""
    dt = TYPES[p]
    for n in (90, 160):
        a = np.triu(seeded(dt, n, n)) / n + np.diag(np.arange(n) % 7) + np.eye(n, k=-1)
        yield record(p, np.asfortranarray(a.astype(dt)), op="large", name="hessenberg", seed=n)[0]
        a = seeded(dt, n, n) * np.exp2(-(np.arange(n) // 8)).astype(REAL[p])
        yield record(p, np.asfortranarray(a.astype(dt)), op="large", name="graded", seed=n)[0]


def main():
    with np.errstate(all="ignore"):
        records = [r for p in TYPES for part in (listed, random, large) for r in part(p)]
    golden.write_records("linalg", "lapack_geev", records)


if __name__ == "__main__":
    main()
