"""Golden records of the symmetric and Hermitian eigenvalue problem, computed by
`numpy.linalg.eigh` and `eigvalsh` (their kernels, because the functions themselves convert
single precision to double) or, for the routines below them, by the LAPACK library
that these call.

    python tools/golden/gen_lapack_eig_symmetric.py
"""

import golden  # noqa: I001  (must come before numpy)

import itertools

import numpy as np
from numpy.linalg import _umath_linalg

from wheel_lapack import REAL, TYPES, call, ilaenv, integers

raw = golden.raw
rng = np.random.default_rng(20261226)
SEED = 1

assert ilaenv(1, "DSYTRD", 500) == ilaenv(1, "ZHETRD", 500) == 32
assert ilaenv(3, "DSYTRD", 500) == ilaenv(3, "ZHETRD", 500) == 32
assert ilaenv(9, "DSTEDC", 0) == ilaenv(9, "DLAED0", 0) == 25


def seeded(dt, seed, m, n, scale=1.0):
    """A matrix of numbers of the SplitMix64 generator, which the test has, too."""
    cx = np.dtype(dt).kind == "c"
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.uint64(0x9E37_79B9_7F4A_7C15) * np.arange(1, m * n * (1 + cx) + 1, dtype=np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58_476D_1CE4_E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D0_49BB_1331_11EB)
        z ^= z >> np.uint64(31)
    v = ((z >> np.uint64(11)).astype(np.float64) / 2**52 - 1) * scale
    if cx:
        v = v[::2] + 1j * v[1::2]
    return np.asfortranarray(v.reshape(n, m).T.astype(dt))


def failed(err, flag):
    raise np.linalg.LinAlgError


def solve(a, uplo="L", vectors=True):
    """`eigh` or `eigvalsh` in the precision of `a`."""
    name = ("eigh" if vectors else "eigvalsh") + ("_lo" if uplo == "L" else "_up")
    dt = a.dtype.char
    signature = f"{dt}->{REAL_CHAR[dt]}{dt if vectors else ''}"
    with np.errstate(call=failed, invalid="call", over="ignore", divide="ignore", under="ignore"):
        return getattr(_umath_linalg, name)(a, signature=signature)


REAL_CHAR = {"f": "f", "d": "d", "F": "f", "D": "d"}


def rounded(a):
    """`a` with other rounding errors."""
    eps = np.finfo(a.dtype).eps
    return (a * (1 + rng.integers(-1, 2, a.shape) * eps).astype(a.real.dtype)).astype(a.dtype, order="F")


def stable(v, others):
    """The columns that keep their sign if the input changes by rounding errors. Some depend on
    the rounding of numbers near zero; in single precision that is so common that the test does
    not compare signs at all."""
    ok = np.ones(v.shape[1], bool)
    for other in others:
        ok &= (v.conj() * other).sum(0).real > 0.5
    return raw(ok)


def matrix(p, kind, n, scale=1.0):
    """The lower triangle of a Hermitian matrix that the test can make, too. What is above it
    does not matter."""
    dt = TYPES[p]
    double = np.complex128 if p in "cz" else np.float64
    i, j = np.indices((n, n)).astype(np.float64)
    if kind == "random":
        a = seeded(dt, SEED + n, n, n, scale)
    elif kind == "diagonal":
        a = np.diag(np.diag(seeded(np.float64, SEED + n, n, n)))
    elif kind == "zero":
        a = np.zeros((n, n))
    elif kind == "identity":
        a = np.eye(n)
    elif kind == "rank one":
        x = np.arange(n) % 5 - 2.0
        if p in "cz":
            x = x + 1j * (np.arange(n) % 3 - 1.0)
        a = np.outer(x, x.conj())
    elif kind == "wilkinson":
        a = np.diag(abs(np.arange(n) - (n - 1) / 2)) + (i - j == 1)
    elif kind == "glued":
        # Copies of W21+ held together by small numbers: eigenvalues in tight clusters.
        glue = 2.0**-12 if p in "sc" else 2.0**-28
        a = np.diag(abs(np.arange(n) % 21 - 10.0)) + (i - j == 1) * np.where(i % 21 == 0, glue, 1.0)
    elif kind == "laplace":
        a = 2.0 * np.eye(n) - (i - j == 1)
    elif kind == "hilbert":
        a = 1 / (i + j + 1)
    elif kind == "clustered":
        a = np.diag(np.arange(n) % 4.0) + seeded(double, SEED + n, n, n, 2.0**-15)
    elif kind == "graded":
        a = seeded(double, SEED + n, n, n) * 2.0 ** -((i + j) // 2)
    return np.asfortranarray(a.astype(dt) if kind == "random" else (a * scale).astype(dt))


def mirrored(a):
    """The same matrix, given by its upper triangle."""
    return np.asfortranarray(np.tril(a).conj().T)


def scales(p):
    if p in "sc":
        return (1e-30, 1e-38, 1e-42, 1e18, 1e37)
    return (1e-150, 1e-300, 1e-318, 1e155, 1e300)


def eigh(p):
    cases = [("random", n, 1.0, n <= 30 or n in (33, 50, 65)) for n in range(71)]
    cases += [("random", n, 1.0, n <= 200 or p == "d") for n in (100, 200, 400)]
    cases += [("random", n, s, True) for n, s in itertools.product((2, 5, 30), scales(p))]
    cases += [("diagonal", n, 1.0, True) for n in (2, 5, 25, 26, 40)]
    for kind in ("zero", "identity", "rank one", "wilkinson", "glued", "laplace", "hilbert", "clustered",
                 "graded"):
        cases += [(kind, n, 1.0, False) for n in (2, 3, 10, 21, 25, 26, 42, 63, 105)]
    cases += [("wilkinson", 30, s, False) for s in scales(p)]
    for kind, n, scale, vectors in cases:
        a = matrix(p, kind, n, scale)
        w, v = solve(a)
        rec = {"op": "eigh", "type": p, "kind": kind, "n": n, "scale": raw([scale]), "w": raw(w)}
        if n % 7 == 0:
            rec["only"] = raw(solve(a, vectors=False))
        if vectors and n:
            # One row tells the signs.
            for name, uplo, b, row in (("last", "L", a, -1), ("first_upper", "U", mirrored(a), 0)):
                v = solve(b, uplo)[1]
                rec[name] = raw(v[row])
                if p in "dz":
                    others = [solve(rounded(b), uplo)[1] for _ in range(40 if n <= 100 else 4)]
                    rec[name + "_stable"] = stable(v, others)
        yield rec


def small_integers():
    """Matrices with an element of the tridiagonal matrix that would be zero without rounding errors.
    Its sign decides those of the eigenvectors, and is the same for all processors here."""
    for a in (np.ones((3, 3)), -np.ones((3, 3)), np.array([[0, 1, 1], [1, 1, 1], [1, 1, 1.0]])):
        for uplo in "LU":
            w, v = solve(a, uplo)
            yield {"op": "small integers", "type": "d", "uplo": uplo, "a": raw(a), "w": raw(w), "v": raw(v.T)}


def not_finite(p):
    """Whether NumPy raises LinAlgError, or which numbers are NaN."""
    for n in (1, 2, 3, 4, 10, 25, 26, 33, 40):
        for bad in (np.nan, np.inf, -np.inf):
            for i, j in sorted({(0, 0), (n - 1, n - 1), (n - 1, 0), (n // 2, n // 2), (n // 2, 0)}):
                a = matrix(p, "random", n)
                a[i, j] = bad
                rec = {"op": "not finite", "type": p, "n": n, "i": i, "j": j, "value": raw([REAL[p](bad)])}
                try:
                    rec["only"] = raw(np.isnan(solve(a, vectors=False)))
                except np.linalg.LinAlgError:
                    rec["only"] = None
                try:
                    w, v = solve(a)
                    rec["w"], rec["v"] = raw(np.isnan(w)), raw(np.isnan(v).any(0))
                except np.linalg.LinAlgError:
                    rec["w"] = None
                yield rec


def not_finite_sparse(p):
    """The same for matrices that fall apart, so that some eigenvalues are NaN and others not."""
    special = np.random.default_rng(20261227)
    dt = TYPES[p]
    for case in range(90):
        n = (3, 4, 6, 9, 24, 30)[case % 6]
        a = np.zeros((n, n), dt, "F")
        a[np.diag_indices(n)] = special.integers(-2, 3, n)
        used = special.random(n - 1) < 0.4
        a[np.arange(1, n), np.arange(n - 1)] = np.where(used, special.integers(1, 4, n - 1), 0)
        for bad in special.choice([np.nan, np.nan, np.inf], 1 + case % 2):
            j = special.integers(n)
            a[min(j + special.integers(2), n - 1), j] = bad
        rec = {"op": "not finite sparse", "type": p, "n": n, "a": raw(a.T)}
        for name, vectors in (("only", False), ("w", True)):
            try:
                w = solve(a, vectors=vectors)
                rec[name] = raw(np.isnan(w[0] if vectors else w))
            except np.linalg.LinAlgError:
                rec[name] = None
        yield rec


def tridiagonal(p, kind, n):
    """Diagonal and off-diagonal."""
    dt = REAL[p]
    d, e = rng.uniform(-1, 1, n).astype(dt), rng.uniform(-1, 1, max(n - 1, 0)).astype(dt)
    if kind == "split":
        e[rng.uniform(size=n - 1) < 0.2] = 0
    elif kind == "negligible":
        e[n // 2 - 1] = np.finfo(dt).eps / 1024
        e[1] = -np.finfo(dt).tiny
    elif kind == "reversed":
        # QR iteration instead of QL.
        d *= (np.arange(n, 0, -1) / n).astype(dt)
        d[-1] = d[0] / 1024
    elif kind == "large":
        d, e = d * dt(np.finfo(dt).max / 8), e * dt(np.finfo(dt).max / 8)
    elif kind == "small":
        d, e = d * dt(np.finfo(dt).tiny * 64), e * dt(np.finfo(dt).tiny * 64)
    elif kind == "constant":
        d[:], e[:] = 2, -1
    elif kind == "nan":
        d[n // 2] = np.nan
    elif kind == "nan beside":
        e[n // 2 - 1] = np.nan
    elif kind == "nan and zero":
        d[n // 2] = np.nan
        e[n // 2 - 1:n // 2 + 1] = 0
    return d, e


def iterate(p, name, z, d, e):
    n, dt = len(d), TYPES[p]
    w, off, v = d.copy(), e.copy(), seeded(dt, 1000 + n, n, n)
    info = integers(1)
    if name == "steqr":
        call(p + name, z, n, w, off, v, n, np.zeros(2 * n + 2, REAL[p]), info)
    else:
        size = 8 * n * n + 100 * n + 100
        work, iwork = np.zeros(size, dt), integers(size)
        real = [np.zeros(size, REAL[p]), size] if p in "cz" else []
        call(p + name, z, n, w, off, v, n, work, size, *real, iwork, size, info)
    return w, v, info


def infinite(p):
    """The number of elements that have not converged, for tridiagonal matrices with infinities."""
    # The last ones become a merge with NaN that must not be taken for negligible.
    cases = [(case, "steqr", (4, 9, 15)[case % 3]) for case in range(60)]
    cases += [(case, "stedc", 26 + case % 5) for case in (17, 34, 40, 46)]
    dt = REAL[p]
    for case, name, n in cases:
        special = np.random.default_rng(case)
        d, e = special.uniform(-1, 1, n).astype(dt), special.uniform(-1, 1, n - 1).astype(dt)
        for x in (d, e, e)[special.integers(3):]:
            x[special.integers(n - 1)] = np.inf
        for z in "NI" if name == "steqr" else "IV":
            w, _, info = iterate(p, name, z, d, e)
            yield {"op": name, "type": p, "kind": "infinite", "n": n, "d": raw(d), "e": raw(e), "compz": z,
                   "w": raw(w) if info[0] == 0 else None, "info": int(info[0])}


KINDS = ("random", "split", "negligible", "reversed", "large", "small", "constant", "nan", "nan beside", "nan and zero")


def iterations(p):
    dt = TYPES[p]
    for kind in KINDS:
        for n in (1, 2, 3, 4, 8, 25, 26, 40, 70):
            if n < 4 and kind != "random" and not (n == 2 and kind in ("constant", "large", "small")):
                continue
            d, e = tridiagonal(p, kind, n)
            rec = {"type": p, "kind": kind, "n": n, "d": raw(d), "e": raw(e)}
            info = integers(1)
            if p in "sd":
                w, off = d.copy(), e.copy()
                call(p + "sterf", n, w, off, info)
                yield rec | {"op": "sterf", "w": raw(w) if info[0] == 0 else None, "info": int(info[0])}
            for name, z in itertools.product(("steqr", "stedc"), "NVI"):
                w, v, info = iterate(p, name, z, d, e)
                ok = info[0] == 0
                rec2 = rec | {"op": name, "compz": z, "w": raw(w) if ok else None, "info": int(info[0])}
                if z != "N" and ok:
                    rec2["last"] = raw(v[-1])
                    if p in "dz" and not np.isnan(w).any():
                        # Compare the eigenvectors themselves.
                        q = np.eye(n) if z == "I" else np.linalg.inv(seeded(dt, 1000 + n, n, n).astype(np.complex128))
                        others = [q @ iterate(p, name, z, rounded(d), rounded(e))[1] for _ in range(40)]
                        rec2["last_stable"] = stable(q @ v, others)
                yield rec2


def secular(p):
    dt = REAL[p]
    tiny = float(np.finfo(dt).eps)
    for n in (1, 2, 3, 4, 7, 30):
        for kind in ("random", "close", "dominant", "small rho", "large rho"):
            d = np.cumsum(rng.uniform(0.01, 1, n)) - 1
            z = rng.uniform(0.05, 1, n) * rng.choice([-1, 1], n)
            rho = rng.uniform(0.1, 1)
            if kind == "close" and n > 1:
                d[n // 2:] -= d[n // 2] - d[n // 2 - 1] - 64 * tiny
            elif kind == "dominant":
                z *= np.where(np.arange(n) % 3 == 0, 1, 100 * tiny)
            elif kind == "small rho":
                rho = 1000 * tiny
            elif kind == "large rho":
                rho = 1000.0
            d = d.astype(dt)
            assert (np.diff(d) > 0).all()
            z = (z / np.linalg.norm(z)).astype(dt)
            rho = np.array([rho], dt)
            roots, deltas = [], []
            for i in range(1, n + 1):
                delta, root, info = np.zeros(n, dt), np.zeros(1, dt), integers(1)
                call(p + "laed4", n, i, d, z, delta, rho, root, info)
                assert info[0] == 0
                roots.append(root[0])
                deltas.append(delta)
            yield {"op": "laed4", "type": p, "n": n, "kind": kind, "d": raw(d), "z": raw(z), "rho": raw(rho),
                   "lambda": raw(roots), "delta": raw(deltas)}
    for case in range(60):
        # `f(0)`, with poles on both sides of 0.
        right = case % 2
        d = np.sort(rng.uniform(0.01, 1, 3))
        d -= rng.uniform(d[right] + 1e-3 * (d[right + 1] - d[right]), d[right + 1])
        z = rng.uniform(0.01, 1, 3)
        scale = [1.0, 1.0, float(np.finfo(dt).tiny) ** (1 / 3) / 8, float(np.finfo(dt).tiny) ** (2 / 3) / 8][case // 2 % 4]
        d, z = (d * scale).astype(dt), (z * scale).astype(dt)
        rho = np.array([rng.uniform(0.1, 2)], dt)
        finit = np.array([rho[0] + (z / d).sum()], dt)
        for niter in (2, 3):
            tau, info = np.zeros(1, dt), integers(1)
            call(p + "laed6", niter, right, rho, d, z, finit, tau, info)
            yield {"op": "laed6", "type": p, "refine": niter == 2, "right": bool(right), "rho": raw(rho), "d": raw(d),
                   "z": raw(z), "finit": raw(finit), "tau": raw(tau), "info": int(info[0])}


def col(a):
    """Elements in the order of columns."""
    return raw(np.asarray(a).T)


def reduction(p):
    dt = TYPES[p]
    he, un = ("he", "un") if p in "cz" else ("sy", "or")
    for uplo, n in itertools.product("LU", (1, 2, 3, 6, 40)):
        a = seeded(dt, 2000 + n, n, n)
        # `numpy` never looks at the other triangle, and neither does LAPACK.
        rec = {"type": p, "uplo": uplo, "n": n}
        for name in ("td2", "trd"):
            r, d, e = a.copy("F"), np.zeros(n, REAL[p]), np.zeros(max(n - 1, 1), REAL[p])
            tau, info = np.zeros(max(n - 1, 1), dt), integers(1)
            work = () if name == "td2" else (np.zeros(64 * n, dt), 64 * n)
            call(p + he + name, uplo, n, r, n, d, e, tau, *work, info)
            assert info[0] == 0
            if n <= 6 or name == "trd":
                yield rec | {"op": "sy" + name, "d": raw(d), "e": raw(e[:n - 1]), "tau": raw(tau[:n - 1]),
                             "out": col(r) if n <= 6 else col(r[:, ::13])}
        if n == 40:
            continue
        for nb in {1, n // 2, n}:
            if not nb:
                continue
            r, e, tau, w = a.copy("F"), np.zeros(n, REAL[p]), np.zeros(n, dt), np.zeros((n, nb), dt, "F")
            call(p + "latrd", uplo, n, nb, r, n, e, tau, w, n)
            yield rec | {"op": "latrd", "nb": nb, "e": raw(e[:n - 1]), "tau": raw(tau[:n - 1]), "out": col(r),
                         "w": col(w)}
        r, d, e, tau, info = a.copy("F"), np.zeros(n, REAL[p]), np.zeros(n, REAL[p]), np.zeros(n, dt), integers(1)
        call(p + he + "td2", uplo, n, r, n, d, e, tau, info)
        for side, trans in itertools.product("LR", "NC" if p in "cz" else "NT"):
            m, k = (n, 4) if side == "L" else (4, n)
            c = seeded(dt, 3000 + n, m, k)
            call(p + un + "mtr", side, uplo, trans, m, k, r, n, tau, c, m, np.zeros(4096, dt), 4096, info)
            assert info[0] == 0
            yield rec | {"op": "ormtr", "side": side, "trans": trans, "a": col(r), "tau": raw(tau[:n - 1]),
                         "out": col(c)}


golden.write_records("linalg", "lapack_eigh", [rec for p in TYPES for rec in eigh(p)])
golden.write_records("linalg", "lapack_eig_symmetric", [*small_integers()] + [
    rec for p in TYPES for part in
    (not_finite, not_finite_sparse, iterations, infinite, *([secular] if p in "sd" else []), reduction) for rec in part(p)
])
