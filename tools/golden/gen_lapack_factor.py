"""Golden records of LAPACK's factorisations (LU, Cholesky, QR, LQ, QL), their solvers
and the reflectors behind them, computed by `numpy.linalg` or by the LAPACK library
that it calls.

    python tools/golden/gen_lapack_factor.py
"""

import golden  # noqa: I001  (must come before numpy)

import itertools

import numpy as np
from numpy.linalg import lapack_lite

from wheel_lapack import REAL, TYPES, call, integers

raw = golden.raw
rng = np.random.default_rng(20260203)

# (m, n) with m >= n, for the factors
TALL = [(1, 1), (2, 1), (2, 2), (5, 3), (4, 4), (7, 6)]


def numbers(dt, *shape):
    v = rng.uniform(-1, 1, shape)
    if np.dtype(dt).kind == "c":
        v = v + 1j * rng.uniform(-1, 1, shape)
    return np.asfortranarray(v.astype(dt))


def col(a):
    """Elements in the order of columns."""
    return raw(np.asarray(a).T)


def lapack(p, name):
    """The name for this type: orthogonal factors of complex matrices are unitary."""
    return p + (name.replace("or", "un", 1) if p in "cz" and name.startswith("or") else name)


def work_call(p, name, *args):
    """Call a routine whose last arguments are `work`, `lwork` and `info`."""
    work, info = np.zeros(4096, TYPES[p]), integers(1)
    call(lapack(p, name), *args, work, 4096, info)
    assert info[0] == 0


def reflectors(p, m, n, name):
    """A matrix and its factorisation."""
    a = numbers(TYPES[p], m, n)
    r, tau = a.copy("F"), np.zeros(min(m, n), TYPES[p])
    work_call(p, name, m, n, r, m, tau)
    return a, r, tau


def orthogonal(p):
    dt = TYPES[p]
    trans = "NC" if p in "cz" else "NT"
    # From NumPy itself.
    for m, n in [*TALL, (1, 3), (3, 5), (6, 7), (0, 2), (2, 0)]:
        a = numbers(dt, m, n)
        h, tau = np.linalg.qr(a, mode="raw")
        yield {"op": "geqrf", "type": p, "m": m, "n": n, "a": col(a), "out": raw(h), "tau": raw(tau)}
    if p in "dz":
        # The module that exposes LAPACK to Python has these two.
        qrf = lapack_lite.dgeqrf if p == "d" else lapack_lite.zgeqrf
        gqr = lapack_lite.dorgqr if p == "d" else lapack_lite.zungqr
        for m, n in TALL:
            a = numbers(dt, m, n)
            h, tau, work = a.T.copy(), np.zeros(n, dt), np.zeros(1024, dt)
            assert qrf(m, n, h, m, tau, work, 1024, 0)["info"] == 0
            q = h.copy()
            assert gqr(m, n, n, q, m, tau, work, 1024, 0)["info"] == 0
            yield {"op": "lapack_lite", "type": p, "m": m, "n": n, "a": col(a), "h": raw(h),
                   "tau": raw(tau), "q": raw(q)}
    for m, n in [*TALL, (1, 3), (3, 5)]:
        a, r, tau = reflectors(p, m, n, "gelqf")
        yield {"op": "gelqf", "type": p, "m": m, "n": n, "a": col(a), "out": col(r), "tau": raw(tau)}

    # The factors themselves, also with fewer reflectors than columns.
    for m, n in TALL:
        for k in {n, n // 2, 0}:
            _, r, tau = reflectors(p, m, max(k, 1), "geqrf")
            a = numbers(dt, m, n)
            a[:, :k] = r[:, :k]
            q = a.copy("F")
            work_call(p, "orgqr", m, n, k, q, m, tau)
            yield {"op": "orgqr", "type": p, "m": m, "n": n, "a": col(a), "tau": raw(tau[:k]), "out": col(q)}
            _, r, tau = reflectors(p, max(k, 1), m, "gelqf")
            a = numbers(dt, n, m)
            a[:k] = r[:k]
            q = a.copy("F")
            work_call(p, "orglq", n, m, k, q, n, tau)
            yield {"op": "orglq", "type": p, "m": n, "n": m, "a": col(a), "tau": raw(tau[:k]), "out": col(q)}
            _, r, tau = reflectors(p, m, max(k, 1), "geqlf")
            a = numbers(dt, m, n)
            a[:, n - k:] = r[:, :k]
            q = a.copy("F")
            work_call(p, "orgql", m, n, k, q, m, tau)
            yield {"op": "orgql", "type": p, "m": m, "n": n, "a": col(a), "tau": raw(tau[:k]), "out": col(q)}
    for name, other in (("geqrf", "ormqr"), ("gelqf", "ormlq"), ("geqlf", "ormql")):
        for q, k in ((5, 3), (4, 4), (2, 1)):
            shape = (k, q) if name == "gelqf" else (q, k)
            _, r, tau = reflectors(p, *shape, name)
            for side, t in itertools.product("LR", trans):
                m, n = (q, 3) if side == "L" else (3, q)
                c = numbers(dt, m, n)
                x = c.copy("F")
                work_call(p, other, side, t, m, n, k, r, shape[0], tau, x, m)
                yield {"op": other, "type": p, "m": m, "n": n, "side": side, "trans": t, "a": col(r),
                       "tau": raw(tau), "c": col(c), "out": col(x)}

    # Single reflectors.
    info = np.finfo(REAL[p])
    for n, scale in itertools.product((1, 2, 3, 6), (1, info.tiny * 8, info.tiny / 1024, info.max / 16)):
        for zero in ("", "x", "alpha"):
            x = numbers(dt, n) * REAL[p](scale)
            if zero == "x":
                x[1:] = 0
            elif zero:
                x[0] = 0
            alpha, r, tau = x[:1].copy(), x[1:].copy(), np.zeros(1, dt)
            call(p + "larfg", n, alpha, r, 1, tau)
            yield {"op": "larfg", "type": p, "n": n, "x": raw(x), "beta": raw(alpha), "v": raw(r), "tau": raw(tau)}
    for q in range(1, 13):
        for side in "LR":
            m, n = (q, 3) if side == "L" else (3, q)
            c, v, tau = numbers(dt, m, n), numbers(dt, q), numbers(dt, 1)
            if q % 3 == 0:
                # Zeros at the end of the vector and the matrix.
                v[-1] = 0
                c[(slice(None), -1) if side == "L" else -1] = 0
            for name in ("larf", "larfx"):
                r = c.copy("F")
                work = np.zeros(64, dt)
                if name == "larf":
                    call(p + "larf", side, m, n, v, 1, tau, r, m, work)
                else:
                    call(p + "larfx", side, m, n, v, tau, r, m, work)
                yield {"op": name, "type": p, "m": m, "n": n, "side": side, "v": raw(v), "tau": raw(tau),
                       "c": col(c), "out": col(r)}
    # Block reflectors. Elements of `v` that are not to be read hold anything.
    for direct, storev in itertools.product("FB", "CR"):
        for q, k in ((3, 3), (6, 2), (5, 4)):
            v = numbers(dt, q, k) if storev == "C" else numbers(dt, k, q)
            tau = numbers(dt, k)
            if k > 2:
                tau[1] = 0
            t = np.zeros((k, k), dt, order="F")
            call(p + "larft", direct, storev, q, k, v, v.shape[0], tau, t, k)
            yield {"op": "larft", "type": p, "m": v.shape[0], "n": v.shape[1], "direct": direct,
                   "storev": storev, "v": col(v), "tau": raw(tau), "out": col(t)}
            for side, tr in itertools.product("LR", trans):
                m, n = (q, 2) if side == "L" else (4, q)
                c = numbers(dt, m, n)
                r = c.copy("F")
                work = np.zeros((8, 8), dt, order="F")
                call(p + "larfb", side, tr, direct, storev, m, n, k, v, v.shape[0], t, k, r, m, work, 8)
                yield {"op": "larfb", "type": p, "m": m, "n": n, "direct": direct, "storev": storev,
                       "side": side, "trans": tr, "v": col(v), "t": col(t), "c": col(c), "out": col(r)}


def linear(p):
    dt = TYPES[p]
    trans = "NTC"
    # LU, also of singular matrices. The integers make the pivots exact zeros, and ties.
    cases = [numbers(dt, m, n) for m, n in [*TALL, (1, 4), (3, 7)]]
    for m, n, rank in ((3, 3, 0), (3, 3, 1), (4, 4, 2), (5, 3, 2), (3, 5, 2), (9, 9, 5), (12, 12, 11)):
        a = np.zeros((m, n), dt, order="F")
        a[:rank, :rank] = np.eye(rank) * 2
        a[:rank, rank:] = 1
        a[rank:, : min(rank, 1)] = 2
        cases.append(a)
    if p in "cz":
        # The pivot is the largest |re| + |im|, here not the largest modulus.
        cases.append(np.asfortranarray(np.array([[5, 1, 0], [3 + 3j, 0, 1], [3 + 3j, 1, 1]], dt)))
    for a in cases:
        m, n = a.shape
        r, ipiv, info = a.copy("F"), integers(min(m, n)), integers(1)
        call(p + "getrf", m, n, r, m, ipiv, info)
        yield {"op": "getrf", "type": p, "m": m, "n": n, "a": col(a), "out": col(r),
               "ipiv": (ipiv - 1).tolist(), "info": int(info[0])}
    for n in (1, 2, 3, 6, 10):
        a = numbers(dt, n, n)
        # Not singular, and well conditioned.
        a[np.arange(n), rng.permutation(n)] += 3
        b = numbers(dt, n, 3)
        r, ipiv, info = a.copy("F"), integers(n), integers(1)
        call(p + "getrf", n, n, r, n, ipiv, info)
        yield {"op": "solve", "type": p, "n": n, "a": col(a), "b": col(b), "x": col(np.linalg.solve(a, b)),
               "x1": raw(np.linalg.solve(a, b[:, 0])), "inv": col(np.linalg.inv(a)),
               "sign": raw([np.linalg.slogdet(a)[0]], dt), "logdet": raw([np.linalg.slogdet(a)[1]], REAL[p])}
        for t in trans:
            x = b.copy("F")
            call(p + "getrs", t, n, 3, r, n, ipiv, x, n, info)
            yield {"op": "getrs", "type": p, "n": n, "trans": t, "lu": col(r), "ipiv": (ipiv - 1).tolist(),
                   "b": col(b), "out": col(x)}

        # Cholesky; the other triangle holds something else.
        spd = np.asfortranarray(a @ a.conj().T + np.eye(n, dtype=dt))
        for uplo in "UL":
            a = spd.copy("F")
            other = np.tril_indices(n, -1) if uplo == "U" else np.triu_indices(n, 1)
            a[other] = 77
            factor = np.linalg.cholesky(a, upper=uplo == "U")
            r = factor.copy("F")
            r[other] = 77
            inverse, product = r.copy("F"), r.copy("F")
            call(p + "potri", uplo, n, inverse, n, info)
            assert info[0] == 0
            call(p + "lauum", uplo, n, product, n, info)
            x = b.copy("F")
            call(p + "potrs", uplo, n, 3, r, n, x, n, info)
            yield {"op": "potrf", "type": p, "n": n, "uplo": uplo, "a": col(a), "out": col(r),
                   "potri": col(inverse), "lauum": col(product), "b": col(b), "potrs": col(x)}
            for diag in "NU":
                x = r.copy("F")
                call(p + "trtri", uplo, diag, n, x, n, info)
                yield {"op": "trtri", "type": p, "n": n, "uplo": uplo, "diag": diag, "a": col(r), "out": col(x)}
                for t in trans:
                    x = b.copy("F")
                    call(p + "trtrs", uplo, t, diag, n, 3, r, n, x, n, info)
                    yield {"op": "trtrs", "type": p, "n": n, "uplo": uplo, "diag": diag, "trans": t,
                           "a": col(r), "b": col(b), "out": col(x)}
    # Not positive definite from some row on.
    for n, row, value in ((1, 0, 0), (1, 0, -1), (3, 1, 0), (5, 4, -2), (20, 18, 0), (40, 0, -1), (40, 36, 0)):
        for uplo in "UL":
            a = np.asfortranarray(np.eye(n, dtype=dt))
            a[row, row] = value
            r, info = a.copy("F"), integers(1)
            call(p + "potrf", uplo, n, r, n, info)
            yield {"op": "not positive definite", "type": p, "n": n, "uplo": uplo, "row": row, "value": value,
                   "info": int(info[0])}
            call(p + "trtri", uplo, "N", n, a, n, info)
            yield {"op": "zero diagonal", "type": p, "n": n, "uplo": uplo, "row": row, "value": value,
                   "info": int(info[0])}


def split_mix(seed, n):
    """`n` numbers of the SplitMix64 generator, which the test has, too."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.uint64(0x9E37_79B9_7F4A_7C15) * np.arange(1, n + 1, dtype=np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58_476D_1CE4_E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D0_49BB_1331_11EB)
        return z ^ (z >> np.uint64(31))


def seeded(dt, seed, m, n):
    """A matrix that both sides can make."""
    cx = np.dtype(dt).kind == "c"
    v = (split_mix(seed, m * n * (1 + cx)) >> np.uint64(11)).astype(np.float64) / 2**52 - 1
    if cx:
        v = v[::2] + 1j * v[1::2]
    return np.asfortranarray(v.reshape(n, m).T.astype(dt))


def large(p):
    """Matrices around and above the block sizes. The records hold the seed and those results
    that show signs and pivots."""
    dt = TYPES[p]
    for m, n in ((70, 70), (128, 128), (129, 129), (161, 160), (140, 300), (300, 170)):
        a = seeded(dt, m + n, m, n)
        h, tau = np.linalg.qr(a, mode="raw")
        record = {"op": "large", "type": p, "seed": m + n, "m": m, "n": n, "qr": raw(np.diagonal(h)), "qr_tau": raw(tau)}
        r, tau = a.copy("F"), np.zeros(min(m, n), dt)
        work_call_large(p, "gelqf", m, n, r, m, tau)
        record.update(lq=raw(np.diagonal(r)), lq_tau=raw(tau))
        r, ipiv, info = a.copy("F"), integers(min(m, n)), integers(1)
        call(p + "getrf", m, n, r, m, ipiv, info)
        record.update(lu=raw(np.diagonal(r)), ipiv=(ipiv - 1).tolist())
        if m == n:
            spd = a @ a.conj().T + np.eye(n, dtype=dt)
            record.update(cholesky=raw(np.diagonal(np.linalg.cholesky(spd))))
        yield record


def work_call_large(p, name, m, n, *args):
    work, info = np.zeros(64 * (m + n), TYPES[p]), integers(1)
    call(p + name, m, n, *args, work, len(work), info)
    assert info[0] == 0


golden.write_records(
    "linalg", "lapack_factor", (r for part in (orthogonal, linear, large) for p in TYPES for r in part(p))
)
