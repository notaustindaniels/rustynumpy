"""Golden records of LAPACK's auxiliary routines (constants, rotations, norms, scaling,
copying, sorting), computed by the LAPACK inside of real NumPy.

    python tools/golden/gen_lapack_util.py
"""

import golden  # noqa: I001  (must come before numpy)

import ctypes
import itertools

import numpy as np

from wheel_lapack import REAL, TYPES, call, function, ilaenv, integers

raw = golden.raw
rng = np.random.default_rng(20260202)


def wide(dt, n):
    """Numbers of all magnitudes, and of order one."""
    info = np.finfo(dt)
    low, high = np.log2(info.tiny) - 5, np.log2(info.max) - 1
    exponent = np.where(rng.random(n) < 0.4, rng.uniform(low, high, n), rng.uniform(-3, 3, n))
    v = np.ldexp(rng.uniform(1, 2, n), exponent.astype(int)) * rng.choice([-1, 1], n)
    return np.where(rng.random(n) < 0.1, rng.choice([0.0, 1.0, -1.0], n), v).astype(dt)


def edges(dt):
    info = np.finfo(dt)
    return np.array(
        [0.0, 1.0, -1.0, 2.0, info.tiny, -info.tiny, info.smallest_subnormal, info.max, -info.max,
         info.max / 2, info.eps, 1 / info.tiny, np.sqrt(info.tiny), np.sqrt(info.max)],
        dt,
    )


def scalars():
    """Functions of a few numbers, on many arguments at once."""
    outputs = {"las2": 2, "lasv2": 6, "lae2": 2, "laev2": 4, "lartg": 3, "ladiv": 2}
    inputs = {"las2": 3, "lasv2": 3, "lae2": 3, "laev2": 3, "lartg": 2, "ladiv": 4}
    for p in "sd":
        dt = TYPES[p]
        few = edges(dt)[[0, 1, 2, 4, 5, 7, 10]]
        for op, count in inputs.items():
            if count < 4:
                special = np.array(list(itertools.product(edges(dt) if count == 2 else few, repeat=count)), dt)
            else:
                special = rng.choice(edges(dt), (150, count))
            args = np.concatenate([special, wide(dt, 200 * count).reshape(-1, count)])
            result = np.zeros((len(args), outputs[op]), dt)
            for a, r in zip(args, result):
                parts = [r[i : i + 1] for i in range(len(r))]
                call(p + op, *(a[i : i + 1].copy() for i in range(count)), *parts)
            yield {"op": op, "type": p, "x": raw(args), "out": raw(result)}
        for op, count in (("lapy2", 2), ("lapy3", 3)):
            special = [edges(dt)[:7], [np.inf, np.nan, -np.inf, 0.0, 1.0]]
            special = [v for s in special for v in itertools.product(s, repeat=count)]
            args = np.concatenate([np.array(special, dt), wide(dt, 150 * count).reshape(-1, count)])
            result = [function(p + op, *(a[i : i + 1].copy() for i in range(count))) for a in args]
            yield {"op": op, "type": p, "x": raw(args), "out": raw(result, dt)}
        names = "eps prec safmin base max digits min_exp max_exp".split()
        lamch = {name: raw([function(p + "lamch", c)], dt) for name, c in zip(names, "EPSBONML")}
        yield {"op": "lamch", "type": p, **lamch}
    for p in "cz":
        dt, real = TYPES[p], REAL[p]

        def pairs(n):
            return (wide(real, 2 * n) + 1j * wide(real, 2 * n)).astype(dt).reshape(-1, 2)

        few = edges(real)[[0, 1, 4, 7]]
        parts = np.array(list(itertools.product(few, repeat=4)), real)
        special = np.empty((len(parts), 2), dt)
        special.real, special.imag = parts[:, ::2], parts[:, 1::2]
        # Also pairs that differ a lot, and pairs that hardly do.
        close = pairs(100)
        close[:, 1] = close[:, 0] * rng.uniform(0.5, 2, 100)
        args = np.concatenate([special, pairs(250), close])
        args = args[np.isfinite(args).all(1)]
        c, s, r = np.zeros(len(args), real), np.zeros(len(args), dt), np.zeros(len(args), dt)
        for i, (f, g) in enumerate(args):
            ci, si, ri = np.zeros(1, real), np.zeros(1, dt), np.zeros(1, dt)
            call(p + "lartg", np.array([f]), np.array([g]), ci, si, ri)
            c[i], s[i], r[i] = ci[0], si[0], ri[0]
        yield {"op": "lartg", "type": p, "x": raw(args), "c": raw(c), "s": raw(s), "r": raw(r)}


def block_sizes():
    """What `ilaenv` answers."""
    names = {"QRF": "GEQRF", "ORG": "ORGQR", "ORM": "ORMQR", "HRD": "GEHRD", "BRD": "GEBRD", "TRD": "SYTRD"}
    answer = {}
    for ours, name in names.items():
        for spec, suffix in ((1, ""), (2, "_MIN"), (3, "_CROSSOVER")):
            answer[ours + suffix] = ilaenv(spec, "D" + name, 1000)
    yield {"op": "ilaenv", **answer, "SMALL_PROBLEM": ilaenv(9, "DBDSDC", 1000)}


def matrix(dt, m, n, special=()):
    v = rng.uniform(-1, 1, (m, n))
    if np.dtype(dt).kind == "c":
        v = v + 1j * rng.uniform(-1, 1, (m, n))
    v = v.astype(dt)
    for x in special:
        v[rng.integers(m), rng.integers(n)] = x
    return np.asfortranarray(v)


def out(op, p, a, result, **options):
    m, n = a.shape
    if isinstance(result, np.ndarray) and result.ndim == 2:
        result = result.T
    return {"op": op, "type": p, "m": m, "n": n, **options, "a": raw(a.T), "out": raw(result)}


def matrices():
    for p, dt in TYPES.items():
        cx = p in "cz"
        real = REAL[p]
        inf, nan = np.inf, np.nan
        tiny, huge = np.finfo(real).tiny, np.finfo(real).max / 8

        def norm(name, *args):
            return np.array([function(p + name, *args)], real)

        # Norms.
        cases = [(1, 1, (), 1), (5, 3, (), 1), (3, 6, (), 1), (4, 4, (inf,), 1), (4, 4, (nan,), 1),
                 (4, 4, (inf, nan), 1), (6, 5, (), huge), (6, 5, (), tiny), (17, 9, (0.0,), 1)]
        for m, n, special, scale in cases:
            a = matrix(dt, m, n, special)
            a *= real(scale)
            for kind in "MOIF":
                value = norm("lange", kind, m, n, a, m, np.zeros(m, real))
                yield out("lange", p, a, value, kind=kind)
            n = min(m, n)
            a = np.asfortranarray(a[:n, :n])
            for kind, uplo in itertools.product("MIF", "UL"):
                for name in ("lansy", "lanhe") if cx else ("lansy",):
                    value = norm(name, kind, uplo, n, a, n, np.zeros(n, real))
                    yield out(name, p, a, value, kind=kind, uplo=uplo)
        # Sums of squares, with a start value.
        for n in (0, 1, 2, 9):
            a = matrix(dt, n, 1)
            for scale, sumsq in ((0, 1), (0.5, 2), (3, 1.5)):
                scale, sumsq = np.array([scale], real), np.array([sumsq], real)
                start = np.concatenate([scale, sumsq])
                call(p + "lassq", n, a, 1, scale, sumsq)
                yield out("lassq", p, a, scale * np.sqrt(sumsq), start=raw(start))

        # Scaling, for all shapes of the stored part.
        for (m, n), kind in itertools.product(((5, 4), (3, 6)), "GLUH"):
            a = matrix(dt, m, n)
            for cfrom, cto in ((3.0, 2.0), (tiny, 1.0), (1.0, tiny), (huge, tiny), (tiny, huge), (2.0, 0.0),
                               (inf, 1.0), (1.0, inf)):
                r, info = a.copy("F"), integers(1)
                if cto == huge:
                    r *= real(tiny)
                if cfrom == huge:
                    r *= real(huge)
                start = r.copy("F")
                cfrom, cto = np.array([cfrom], real), np.array([cto], real)
                call(p + "lascl", kind, 0, 0, cfrom, cto, m, n, r, m, info)
                assert info[0] == 0
                yield out("lascl", p, start, r, kind=kind, cfrom=raw(cfrom), cto=raw(cto))
        # Filling and copying.
        for (m, n), uplo in itertools.product(((4, 4), (5, 3), (3, 5)), "ULA"):
            a, b = matrix(dt, m, n), matrix(dt, m, n)
            r = a.copy("F")
            off, diag = matrix(dt, 1, 1)[0], matrix(dt, 1, 1)[0]
            call(p + "laset", uplo, m, n, off, diag, r, m)
            yield out("laset", p, a, r, uplo=uplo, off=raw(off), diag=raw(diag))
            r = b.copy("F")
            call(p + "lacpy", uplo, m, n, a, m, r, m)
            yield out("lacpy", p, a, r, uplo=uplo, b=raw(b.T))
        # Row exchanges.
        for first, count in ((0, 4), (2, 3), (1, 0)):
            a = matrix(dt, 6, 5)
            ipiv = np.array([rng.integers(first + i, 6) for i in range(count)], np.int64)
            for direct in "FB":
                r = a.copy("F")
                padded = np.concatenate([np.zeros(first, np.int64), ipiv + 1])
                call(p + "laswp", 5, r, 6, first + 1, first + count, padded, 1 if direct == "F" else -1)
                yield out("laswp", p, a, r, first=first, ipiv=ipiv.tolist(), direct=direct)
        # The last row and column that are not zero.
        for _ in range(12):
            m, n = (int(v) for v in rng.integers(1, 7, 2))
            a = matrix(dt, m, n)
            a[rng.random((m, n)) < 0.9] = 0
            rows = call(f"ila{p}lr", m, n, a, m, result=ctypes.c_int64)
            cols = call(f"ila{p}lc", m, n, a, m, result=ctypes.c_int64)
            yield {**out("ila", p, a, np.zeros(0, dt)), "rows": rows, "cols": cols}

        # Sequences of rotations.
        for side, pivot, direct in itertools.product("LR", "VTB", "FB"):
            for m, n in ((5, 4), (4, 5)):
                a = matrix(dt, m, n)
                angle = rng.uniform(-3, 3, (m if side == "L" else n) - 1)
                angle[1] = 0
                c, s = np.cos(angle).astype(real), np.sin(angle).astype(real)
                r = a.copy("F")
                call(p + "lasr", side, pivot, direct, m, n, c, s, r, m)
                yield out("lasr", p, a, r, side=side, pivot=pivot, direct=direct, c=raw(c), s=raw(s))
        if cx:
            a = matrix(dt, 7, 2)
            for s in (0.6 + 0.0j, 0.36 - 0.48j):
                x, y = a[:, 0].copy(), a[:, 1].copy()
                c, s = np.array([0.8], real), np.array([s], dt)
                call(p + "rot", 7, x, 1, y, 1, c, s)
                yield out("rot", p, a, np.concatenate([x, y]), c=raw(c), s=raw(s))
            x = a[:, 0].copy()
            call(p + "lacgv", 7, x, 1)
            yield out("lacgv", p, a[:, :1], x)


def lists():
    for p in "sd":
        dt = TYPES[p]
        special = [[3.0, np.inf], [np.nan, -2.0], [np.inf, np.nan]]
        for n in (1, 2, 3, 10):
            for change in range(4 if n > 2 else 1):
                d, e = rng.uniform(-1, 1, n).astype(dt), rng.uniform(-1, 1, max(n - 1, 0)).astype(dt)
                if change:
                    d[n // 2], e[0] = special[change - 1]
                for kind in "MIF":
                    value = function(p + "lanst", kind, n, d, e)
                    yield {"op": "lanst", "type": p, "kind": kind, "d": raw(d), "e": raw(e), "out": raw([value], dt)}
        for n in (0, 1, 2, 19, 20, 21, 22, 60, 200):
            for order in "ID":
                d = rng.uniform(-1, 1, n).astype(dt)
                d[rng.random(n) < 0.3] = 0.25
                r, info = d.copy(), integers(1)
                call(p + "lasrt", order, n, r, info)
                yield {"op": "lasrt", "type": p, "order": order, "x": raw(d), "out": raw(r)}
        # NaN stops the exchanges, and equal numbers are exchanged: zeros show both.
        special = np.random.default_rng(20261227)
        for n, order in itertools.product((2, 3, 6, 20, 21, 22, 23, 45, 100), "ID"):
            for share in (0.1, 0.6):
                d = special.uniform(-1, 1, n).astype(dt)
                d = np.where(special.random(n) < share, special.choice([np.nan, 0.0, -0.0, np.inf], n), d).astype(dt)
                r, info = d.copy(), integers(1)
                call(p + "lasrt", order, n, r, info)
                yield {"op": "lasrt", "type": p, "order": order, "x": raw(d), "out": raw(r)}
        for n1, n2 in ((0, 3), (3, 0), (1, 1), (5, 8), (12, 7)):
            for s1, s2 in itertools.product((1, -1), repeat=2):
                # Few different values, so that there are ties.
                x = np.sort(rng.integers(0, 6, n1))[::s1], np.sort(rng.integers(0, 6, n2))[::s2]
                x = np.concatenate(x).astype(dt)
                index = integers(n1 + n2)
                call(p + "lamrg", n1, n2, x, s1, s2, index)
                yield {"op": "lamrg", "type": p, "n1": n1, "up1": s1 == 1, "up2": s2 == 1,
                       "x": raw(x), "index": (index - 1).tolist()}


golden.write_records(
    "linalg", "lapack_util", itertools.chain(scalars(), block_sizes(), matrices(), lists())
)
