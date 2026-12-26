"""Golden records of `numpy.linalg.svd` and `numpy.linalg.lstsq`, and of LAPACK's
routines for bidiagonal matrices behind them.

NumPy converts matrices in single precision to double precision first, so the records of
`s` and `c` come from the routines for these types that NumPy does not use.

    python tools/golden/gen_lapack_svd.py

Most matrices are not in the records: the test makes them from the kind and the seed as
`matrix` does.
"""

import golden  # noqa: I001  (must come before numpy)

import itertools
import warnings

import numpy as np

from wheel_lapack import REAL, TYPES, call, integers

raw = golden.raw
rng = np.random.default_rng(20260611)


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


def uniform(cx, seed, m, n):
    """An `m` by `n` matrix of numbers in [-1, 1), in double precision."""
    v = (split_mix(seed, m * n * (1 + cx)) >> np.uint64(11)).astype(np.float64) / 2**52 - 1
    if cx:
        v = v[::2] + 1j * v[1::2]
    return v.reshape(n, m).T


def matrix(dt, kind, seed, m, n):
    """A matrix that both sides can make without a difference."""
    dt = np.dtype(dt)
    cx = dt.kind == "c"
    v = uniform(cx, seed, m, n)
    name, _, number = kind.partition(":")
    number = int(number or 0)
    if name == "random":
        pass
    elif name == "scaled":
        v = v * 2.0**number
    elif name == "rank":
        # Products of integers.
        a, b = (np.floor(4 * uniform(False, seed + i, *shape)) for i, shape in enumerate(((m, number), (number, n))))
        v = a @ b + (0j if cx else 0)
    elif name == "eye":
        v = np.eye(m, n)
    elif name == "zeros":
        v = np.zeros((m, n))
    elif name == "ones":
        v = np.ones((m, n))
    elif name == "clustered":
        v = np.eye(m, n) + v * 2.0**-number
    elif name == "hadamard":
        # Blocks of [[1, 1], [1, -1]] on the diagonal.
        i, j = np.indices((m, n))
        v = np.where(i // 2 == j // 2, np.where(i % 2 * (j % 2) == 1, -1.0, 1.0), 0.0)
    elif name == "graded":
        v = v * 2.0 ** -(np.arange(n) * number)
    elif name == "steps":
        # Two groups of equal values and one that is smaller.
        i, j = np.indices((m, n))
        v = np.where(i == j, np.choose(i % 3, (2.0, 1.0, 2.0**-30)), 0.0)
    else:
        raise ValueError(kind)
    return np.asfortranarray(v.astype(dt))


def workspace(p, m, n):
    """More than enough for the drivers. Complex types also need real numbers."""
    size = 10 * (max(m, n) + 100) ** 2
    return [np.zeros(size, TYPES[p])] + [np.zeros(size, REAL[p])] * (p in "cz")


def gesdd(p, a, job):
    """`numpy.linalg.svd` in the precision of `a`."""
    if p in "dz" or a.size == 0:
        return np.linalg.svd(a, full_matrices=False, compute_uv=job == "S")
    m, n = a.shape
    k = min(m, n)
    s, u, vt, info = np.zeros(k, REAL[p]), np.zeros((m, k), a.dtype, "F"), np.zeros((k, n), a.dtype, "F"), integers(1)
    work, *real = workspace(p, m, n)
    call(p + "gesdd", job, m, n, a.copy("F"), m, s, u, m, vt, k, work, len(work), *real, integers(8 * k), info)
    assert info[0] == 0
    return s if job == "N" else (u, s, vt)


def gelsd(p, a, b, rcond):
    """`numpy.linalg.lstsq` in the precision of `a`."""
    m, n = a.shape
    nrhs = b.shape[1]
    if p in "dz" or 0 in (m, n, nrhs):
        return np.linalg.lstsq(a, b, rcond=rcond)
    if rcond is None:
        rcond = np.finfo(a.dtype).eps * max(m, n)
    k, rows = min(m, n), max(m, n)
    s, x, rank, info = np.zeros(k, REAL[p]), np.zeros((rows, nrhs), a.dtype, "F"), integers(1), integers(1)
    x[:m] = b
    work, *real = workspace(p, m, n)
    call(p + "gelsd", m, n, nrhs, a.copy("F"), m, x, rows, s, np.array([rcond], REAL[p]), rank, work, len(work), *real,
         integers(60 * k + 100), info)
    assert info[0] == 0
    residual = np.square(np.abs(x[n:])).sum(0) if m > n and rank[0] == n else np.zeros(0, REAL[p])
    return x[:n], residual, rank[0], s


def svd_record(p, kind, seed, m, n, vectors):
    a = matrix(TYPES[p], kind, seed, m, n)
    record = {"op": "svd", "type": p, "kind": kind, "seed": seed, "m": m, "n": n}
    if vectors == 0:
        return record | {"s": raw(gesdd(p, a, "N"))}
    # Some or all vectors. Those that belong to no singular value are not unique.
    u, s, vt = gesdd(p, a, "S")
    k = min(m, n, vectors)
    return record | {"s": raw(s), "vectors": k, "u": col(u[:, :k]), "vt": col(vt[:k])}


def svd(p):
    # Small ones with all their vectors.
    for m, n in itertools.product(range(1, 7), repeat=2):
        yield svd_record(p, "random", m * 10 + n, m, n, 6)
    for m, n in ((0, 0), (0, 3), (3, 0)):
        yield svd_record(p, "random", 1, m, n, 0)
    # All sizes up to 70, each with another.
    for m in range(1, 71) if p in "dz" else range(2, 71, 2):
        n = (m * 37 + 11) % 70 + 1
        yield svd_record(p, "random", m * 100 + n, m, n, 0)
    # The first vectors of the kinds of shapes that LAPACK treats in different ways:
    # 5/3, 11/6 and 17/9 times as long as wide.
    for k, vectors in ((9, 2), (30, 1), (60, 0)):
        for longer in (k, k + 1, k * 5 // 3 - 1, k * 5 // 3, k * 11 // 6 - 1, k * 11 // 6, k * 17 // 9, 3 * k):
            for m, n in {(longer, k), (k, longer)}:
                yield svd_record(p, "random", m * 100 + n, m, n, vectors)
    for m, n in ((150, 100), (300, 300), (500, 20), (20, 500)):
        yield svd_record(p, "random", m + n, m, n, 1)
    # Special matrices. Their vectors are not unique.
    big = 900 if p in "dz" else 110
    kinds = ("zeros", "ones", "eye", "hadamard", "steps", "rank:1", "rank:2", "clustered:12", "clustered:20",
             "graded:1", f"scaled:{big}", f"scaled:-{big}")
    for kind in kinds:
        for m, n in ((1, 1), (3, 3), (7, 4), (12, 30), (40, 40), (60, 20)):
            yield svd_record(p, kind, m * n, m, n, 0)


def lstsq_record(p, kind, seed, m, n, nrhs, rcond, scale=0):
    dt = TYPES[p]
    a = matrix(dt, kind, seed, m, n)
    b = matrix(dt, f"scaled:{scale}", seed + 1, m, nrhs)
    with warnings.catch_warnings():
        # Computing the residual of a huge right-hand side overflows.
        warnings.simplefilter("ignore")
        x, residual, rank, s = gelsd(p, a, b, rcond)
    return {"op": "lstsq", "type": p, "kind": kind, "seed": seed, "m": m, "n": n, "nrhs": nrhs, "scale": scale,
            "rcond": rcond, "x": col(x), "residual": raw(residual), "rank": int(rank), "s": raw(s)}


def lstsq(p):
    for m, n in itertools.product(range(5), repeat=2):
        for nrhs in (0, 1, 3):
            yield lstsq_record(p, "random", m * 10 + n, m, n, nrhs, None)
    # 1.6 times is where LAPACK factors the matrix first.
    for k in (3, 10, 26, 40):
        for longer in (k, k + 1, k * 8 // 5 - 1, k * 8 // 5):
            for m, n in {(longer, k), (k, longer)}:
                yield lstsq_record(p, "random", m * 100 + n, m, n, 1 + (m + n) % 3, None)
    yield lstsq_record(p, "random", 7, 130, 110, 1, None)
    yield lstsq_record(p, "random", 7, 110, 130, 1, None)
    for kind, rcond in itertools.product(("rank:1", "rank:3", "eye", "ones", "zeros"), (None, 1e-5)):
        for m, n in ((3, 3), (8, 5), (5, 8), (45, 28), (28, 45), (60, 30)):
            yield lstsq_record(p, kind, m * n, m, n, 1, rcond)
    # The values are 2^0, 2^-1, .. or so.
    for rcond in (-1, 0, 1e-3, 0.02, 0.3, 1, 2):
        for m, n in ((6, 6), (12, 8), (30, 30)):
            yield lstsq_record(p, "clustered:4", m, m, n, 1, rcond)
        yield lstsq_record(p, "graded:1", 5, 12, 8, 1, rcond)
    # Scaled matrices and right-hand sides.
    big = 900 if p in "dz" else 110
    for a, b in itertools.product((-big, 0, big), repeat=2):
        if abs(a - b) < 1000 if p in "dz" else abs(a - b) < 120:
            for m, n in ((3, 3), (7, 4), (4, 7)):
                yield lstsq_record(p, f"scaled:{a}", m, m, n, 1, None, b)


def bidiagonal(p):
    """The routines below `gesdd`, which exist for real types."""
    dt = TYPES[p]
    for n in (1, 2, 3, 4, 5, 10, 25, 26, 40, 100):
        for grade in (0, 1):
            d, e = (uniform(False, 9 * n + i, n, 1)[:, 0] * 2.0 ** -(grade * np.arange(n)) for i in range(2))
            d, e = d.astype(dt), e.astype(dt)
            values, work, info = d.copy(), np.zeros(4 * n + 8, dt), integers(1)
            call(p + "lasq1", n, values, e.copy(), work, info)
            assert info[0] == 0
            record = {"op": "bidiagonal", "type": p, "n": n, "d": raw(d), "e": raw(e), "lasq1": raw(values)}
            for uplo in "UL":
                s, u, vt = d.copy(), np.zeros((n, n), dt, "F"), np.zeros((n, n), dt, "F")
                work, iwork = np.zeros(3 * n * n + 4 * n + 9, dt), integers(8 * n)
                call(p + "bdsdc", uplo, "I", n, s, e.copy(), u, n, vt, n, work, iwork, work, iwork, info)
                assert info[0] == 0
                record["bdsdc" + uplo] = [raw(s), raw(u[0]), raw(vt[:, 0])]
                s, u, vt = d.copy(), np.eye(n, dtype=dt, order="F"), np.eye(n, dtype=dt, order="F")
                c = matrix(dt, "random", n, n, 1)
                call(p + "bdsqr", uplo, n, n, n, 1, s, e.copy(), vt, n, u, n, c, n, work, info)
                assert info[0] == 0
                record["bdsqr" + uplo] = [raw(s), raw(u[0]), raw(vt[:, 0]), raw(c)]
            yield record

    # Roots of secular equations. The first ones depend on the order of a sum of three numbers.
    def lasd4(d, z, rho):
        n = len(d)
        roots, minus, plus = [], [], []
        for i in range(n):
            delta, work, sigma, info = np.zeros(n, dt), np.zeros(n, dt), np.zeros(1, dt), integers(1)
            call(p + "lasd4", n, i + 1, d, z, delta, rho, sigma, work, info)
            assert info[0] == 0
            roots.append(sigma[0])
            minus.append(delta)
            plus.append(work)
        return {"op": "lasd4", "type": p, "n": n, "d": raw(d), "z": raw(z), "rho": raw(rho),
                "sigma": raw(np.array(roots)), "delta": raw(np.array(minus)), "work": raw(np.array(plus))}

    for seed in (20, 72, 82) if p == "s" else (32, 55, 72):
        random = np.random.default_rng(seed)
        d = np.sort(random.uniform(0, 1, 12)).astype(dt)
        z = random.uniform(-1, 1, 12)
        d[0] = 0
        yield lasd4(d, (z / np.linalg.norm(z)).astype(dt), np.array([2.0 ** random.integers(-6, 3) * 1.3], dt))
    for n in range(1, 9):
        for case in range(6):
            d = np.sort(rng.uniform(0, 1, n))
            z = rng.uniform(-1, 1, n)
            if case == 1:
                d = np.sort(2.0 ** -rng.uniform(0, 40, n))
            elif case == 2:
                z = z * 2.0 ** -rng.uniform(0, 30, n)
            elif case == 3:
                d = 1 + d * 2.0**-15
            elif case == 4:
                # The second pole next to zero, with a small weight.
                d[: n // 2 + 1] *= 2.0**-26
                z[: n // 2 + 1] *= 2.0**-26
            elif case == 5:
                d, z = 2.0 ** (np.arange(n) - n), 2.0 ** -np.arange(n)
            d[0] = 0
            d, z = d.astype(dt), (z / np.linalg.norm(z)).astype(dt)
            if len(set(d)) < n:
                continue
            rho = np.array([2.0 ** rng.integers(-6, 3) * 1.3], dt)
            yield lasd4(d, z, rho)
    for case in range(60):
        # A root with poles on both sides, or the poles and values next to the smallest numbers.
        poles = np.sort(rng.uniform(0.1, 1, 3))
        upper = case % 2
        d = (poles - poles[upper] - (poles[upper + 1] - poles[upper]) * rng.uniform(0.2, 0.8)).astype(dt)
        scale = dt(np.finfo(dt).tiny ** 0.5 if case % 5 == 4 else 1)
        z = rng.uniform(0.01, 1, 3).astype(dt) * scale
        d, rho = d * scale, rng.uniform(-1, 1, 1).astype(dt)
        f = np.array([rho[0] + z[0] / d[0] + z[1] / d[1] + z[2] / d[2]], dt)
        tau, info = np.zeros(1, dt), integers(1)
        step = 1 + case % 3
        call(p + "laed6", step, upper, rho, d, z, f, tau, info)
        yield {"op": "laed6", "type": p, "guess": step == 2, "upper": bool(upper), "rho": raw(rho), "d": raw(d),
               "z": raw(z), "f": raw(f), "tau": raw(tau), "info": int(info[0]), "scale": float(scale)}

def reductions(p):
    dt = TYPES[p]
    q, r = ("ungbr", "unmbr") if p in "cz" else ("orgbr", "ormbr")
    adjoint = "C" if p in "cz" else "T"
    for m, n in ((1, 1), (4, 1), (1, 4), (4, 4), (6, 3), (3, 6), (140, 130), (130, 160)):
        k = min(m, n)
        a = matrix(dt, "random", m * n, m, n)
        f = a.copy("F")
        d, e, tauq, taup = (np.zeros(k, t) for t in (REAL[p], REAL[p], dt, dt))
        work, info = np.zeros(200 * (m + n), dt), integers(1)
        call(p + "gebrd", m, n, f, m, d, e, tauq, taup, work, len(work), info)
        assert info[0] == 0
        record = {"op": "gebrd", "type": p, "m": m, "n": n, "seed": m * n, "d": raw(d), "e": raw(e[: k - 1]),
                  "tauq": raw(tauq), "taup": raw(taup)}
        if m > 10:
            yield record
            continue
        record["out"] = col(f)
        for name, size, tau in (("Q", m, tauq), ("P", n, taup)):
            full = np.zeros((size, size), dt, "F")
            full[: m if name == "Q" else k, : k if name == "Q" else n] = f[:, :k] if name == "Q" else f[:k]
            call(p + q, name, size, size, n if name == "Q" else m, full, size, tau, work, len(work), info)
            assert info[0] == 0
            record[name] = col(full)
            for side, trans in itertools.product("LR", ("N", adjoint)):
                shape = (size, 2) if side == "L" else (2, size)
                c = matrix(dt, "random", 5, *shape)
                call(p + r, name, side, trans, *shape, n if name == "Q" else m, f, m, tau, c, shape[0], work, len(work),
                     info)
                assert info[0] == 0
                record[name + side + ("N" if trans == "N" else "C")] = col(c)
        yield record


def everything():
    for part in (svd, lstsq, reductions):
        for p in TYPES:
            yield from part(p)
    for p in "sd":
        yield from bidiagonal(p)


golden.write_records("linalg", "lapack_svd", everything())
