"""Golden records of the steps of LAPACK's solver for nonsymmetric eigenvalue problems, from
the library that `numpy.linalg` calls: balancing, Hessenberg form, QR algorithm, reordering of
Schur forms, eigenvectors of triangular matrices and the solvers for tiny systems.

    python tools/golden/gen_lapack_eig_steps.py
"""

import golden  # noqa: I001  (must come before numpy)

import ctypes
import itertools

import numpy as np

from wheel_lapack import REAL, TYPES, call, integers

raw = golden.raw
rng = np.random.default_rng(20260417)


def col(a):
    """Elements in the order of columns."""
    return raw(np.asarray(a).T)


def lapack(p, name):
    """The name for this type: orthogonal factors of complex matrices are unitary."""
    return p + (name.replace("or", "un", 1) if p in "cz" else name)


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


def numbers(dt, *shape):
    v = rng.uniform(-1, 1, shape)
    if np.dtype(dt).kind == "c":
        v = v + 1j * rng.uniform(-1, 1, shape)
    return np.asfortranarray(v.astype(dt))


def grid(dt, count, width):
    """Rows of numbers that make special cases likely: equal, zero, tiny and large ones."""
    info = np.finfo(dt)
    values = np.array([0, 0, 1, 1, -1, 2, -2, 0.5, 3, 1 + info.eps, 1 - info.eps, info.eps, -info.eps,
                       info.tiny, -info.tiny * 4, info.tiny / 8, info.max / 16, -info.max / 32,
                       info.tiny**0.5, info.max**0.5], dt)
    small = values[:11]
    v = np.concatenate([
        rng.uniform(-1, 1, (count, width)).astype(dt),
        rng.integers(-3, 4, (count, width)).astype(dt),
        rng.choice(small, (count, width)),
        rng.choice(values, (count, width)),
        rng.uniform(-1, 1, (count, width)).astype(dt) * np.exp2(rng.integers(-60, 60, (count, width))).astype(dt),
    ])
    return v


def scalars(dt, n):
    return [np.zeros(1, dt) for _ in range(n)]


def tiny_systems(p):
    dt = TYPES[p]

    # Schur form of 2 by 2 matrices.
    v = np.concatenate([grid(dt, 80, 4), grid(dt, 20, 4)])
    # Almost equal eigenvalues, where rounding decides whether they are real.
    x = rng.uniform(-1, 1, (60, 4)).astype(dt)
    x[:, 3] = x[:, 0] + rng.integers(-4, 5, 60) * np.finfo(dt).eps * x[:, 0]
    x[:, 2] = x[:, 1] * rng.choice([1e-7, -1e-7, 1e-14, -1e-14, 1e-16], 60).astype(dt)
    v = np.concatenate([v, x])
    out = []
    for row in v:
        args = [np.array([a]) for a in row] + scalars(dt, 6)
        call(p + "lanv2", *args)
        out.append([a[0] for a in args])
    yield {"op": "lanv2", "type": p, "in": raw(v), "out": raw(np.array(out, dt))}

    # (op(a) - w) * x = scale * b
    v = grid(dt, 25, 11)
    for trans, na, nw in itertools.product((0, 1), (1, 2), (1, 2)):
        out, info = [], []
        for row in v:
            smin, a, b, wr, wi = row[:1], row[1:5].copy(), row[5:9].copy(), row[9:10], row[10:]
            smin = np.abs(smin) * np.finfo(dt).eps
            x = np.zeros(4, dt)
            scale, xnorm = scalars(dt, 2)
            code = integers(1)
            one = np.ones(1, dt)
            call(p + "laln2", trans, na, nw, smin, one, a, 2, one, one, b, 2, wr, wi, x, 2, scale, xnorm, code)
            out.append([*x, scale[0], xnorm[0]])
            info.append(code[0])
        yield {"op": "laln2", "type": p, "trans": bool(trans), "na": na, "complex": nw == 2, "in": raw(v),
               "out": raw(np.array(out, dt)), "info": raw(info, np.uint8)}

    # tl * x - x * tr = scale * b
    v = grid(dt, 25, 12)
    # Common eigenvalues.
    v[::7, 4:8] = v[::7, :4]
    for n1, n2 in itertools.product((1, 2), (1, 2)):
        out, info = [], []
        for row in v:
            tl, tr, b = row[:4].copy(), row[4:8].copy(), row[8:].copy()
            x = np.zeros(4, dt)
            scale, xnorm = scalars(dt, 2)
            code = integers(1)
            call(p + "lasy2", 0, 0, -1, n1, n2, tl, 2, tr, 2, b, 2, scale, x, 2, xnorm, code)
            out.append([*x, scale[0], xnorm[0]])
            info.append(code[0])
        yield {"op": "lasy2", "type": p, "n1": n1, "n2": n2, "in": raw(v), "out": raw(np.array(out, dt)),
               "info": raw(info, np.uint8)}


def first_columns(p):
    dt, cx = TYPES[p], p in "cz"
    for n in (2, 3):
        inputs, out = [], []
        for k in range(40):
            h = numbers(dt, n, n) * REAL[p](2.0 ** rng.choice([0, 0, 30, -30]))
            s = numbers(np.complex128, 2).astype(np.complex64 if p in "sc" else np.complex128)
            if not cx:
                s[1] = s[0].conj()
                if k % 2:
                    s = s.real.astype(s.dtype) + np.array([0, 0.5])
                    s = s.astype(np.complex64 if p in "sc" else np.complex128)
            if k == 7:
                h[:] = 0
                s[:] = 0
            v = np.zeros(3, dt)
            if cx:
                call(p + "laqr1", n, h, n, s[:1].copy(), s[1:].copy(), v)
            else:
                parts = [np.array([x], dt) for x in (s[0].real, s[0].imag, s[1].real, s[1].imag)]
                call(p + "laqr1", n, h, n, *parts, v)
            inputs.append((h.T.ravel().copy(), s))
            out.append(v[:n])
        yield {"op": "laqr1", "type": p, "n": n, "h": raw(np.array([h for h, _ in inputs])),
               "s": raw(np.array([s for _, s in inputs])), "v": raw(np.array(out))}


def balancing(p):
    dt = TYPES[p]

    def record(a, job):
        n = len(a)
        b, scale = a.copy("F"), np.zeros(n, REAL[p])
        ilo, ihi, info = integers(1), integers(1), integers(1)
        call(p + "gebal", job, n, b, max(n, 1), ilo, ihi, scale, info)
        assert info[0] == 0
        r = {"op": "gebal", "type": p, "n": n, "job": job, "a": col(a), "out": col(b), "ilo": int(ilo[0]),
             "ihi": int(ihi[0]), "scale": raw(scale)}
        # Transform a vector back.
        for side in "RL":
            v = numbers(dt, n, 1)
            x = v.copy("F")
            call(p + "gebak", job, side, n, int(ilo[0]), int(ihi[0]), scale, 1, x, max(n, 1), info)
            r[f"v{side}"], r[f"x{side}"] = col(v), col(x)
        return r

    for n in (1, 2, 3, 5, 8, 10):
        for density in (0.12, 0.3, 1) if n > 2 else (1,):
            for spread in (0, 9, 30) if n < 8 else (0, 30):
                a = numbers(dt, n, n) * (rng.uniform(size=(n, n)) < density)
                f = np.exp2(rng.integers(-spread, spread + 1, n)).astype(REAL[p])
                a = np.asfortranarray(a * f[:, None] / f)
                for job in "B" if spread else "BPSN" if n == 5 else "BS":
                    yield record(a, job)
    # Triangular up to a permutation.
    for n in (4, 7, 9):
        for _ in range(3):
            a, order = np.triu(numbers(dt, n, n)), rng.permutation(n)
            yield record(np.asfortranarray(a[np.ix_(order, order)]), "B")
    # Factors at the limits of the number range.
    limit = np.finfo(REAL[p])
    for f in ([limit.tiny * 4, 1, limit.max / 1024], [limit.tiny, limit.tiny, 1], [limit.max / 64, 1, 1]):
        a = np.asfortranarray(numbers(dt, 3, 3) * np.array(f, REAL[p]))
        yield record(a, "B")
        yield record(np.asfortranarray(a.T), "B")


def hessenberg(p):
    dt = TYPES[p]
    name = lapack(p, "orghr"), lapack(p, "ormhr")
    work = np.zeros(200 * 64, dt)

    def reduce(a, ilo, ihi, blocked=True):
        n = len(a)
        h, tau, info = a.copy("F"), np.zeros(max(n - 1, 1), dt), integers(1)
        if blocked:
            call(p + "gehrd", n, ilo, ihi, h, n, tau, work, len(work), info)
        else:
            call(p + "gehd2", n, ilo, ihi, h, n, tau, work, info)
        assert info[0] == 0
        return h, tau[: n - 1]

    for n, ilo, ihi in ((1, 1, 1), (2, 1, 2), (3, 1, 3), (5, 1, 5), (6, 2, 5), (7, 4, 4), (7, 3, 7), (7, 1, 4)):
        a = numbers(dt, n, n)
        for j in range(n):
            if j < ilo - 1 or j >= ihi:
                a[j + 1 :, j] = 0
        for i in range(ihi, n):
            a[i, :i] = 0
        h, tau = reduce(a, ilo, ihi)
        q, info = h.copy("F"), integers(1)
        call(name[0], n, ilo, ihi, q, n, tau.copy() if n > 1 else np.zeros(1, dt), work, len(work), info)
        r = {"op": "gehrd", "type": p, "n": n, "ilo": ilo, "ihi": ihi, "a": col(a), "h": col(h), "tau": raw(tau),
             "q": col(q), "products": []}
        for side, trans in itertools.product("LR", "NC" if p in "cz" else "NT"):
            m, k = (n, 2) if side == "L" else (2, n)
            c = numbers(dt, m, k)
            x = c.copy("F")
            padded = np.concatenate([tau, np.zeros(1, dt)])
            call(name[1], side, trans, m, k, ilo, ihi, h, n, padded, x, m, work, len(work), info)
            assert info[0] == 0
            r["products"].append({"side": side, "trans": trans, "c": col(c), "out": col(x)})
        yield r
    # Larger than the block size and the crossover point: the signs of the subdiagonal show
    # that the reflectors are the same.
    for n, ilo, ihi in ((40, 1, 40), (150, 1, 150), (190, 11, 180)):
        a = seeded(dt, n, n, n)
        for j in range(n):
            if j < ilo - 1 or j >= ihi:
                a[j + 1 :, j] = 0
        for i in range(ihi, n):
            a[i, :i] = 0
        h, tau = reduce(a, ilo, ihi)
        yield {"op": "gehrd large", "type": p, "n": n, "ilo": ilo, "ihi": ihi, "diagonal": raw(np.diagonal(h)),
               "sub": raw(np.diagonal(h, -1)), "tau": raw(tau)}
    # The panel.
    for n, k, nb in ((6, 1, 3), (8, 2, 4), (5, 3, 1), (12, 4, 8)):
        a = numbers(dt, n, n - k + 1)
        x, tau, t, y = a.copy("F"), np.zeros(nb, dt), np.zeros((nb, nb), dt, "F"), np.zeros((n, nb), dt, "F")
        call(p + "lahr2", n, k, nb, x, n, tau, t, nb, y, n)
        yield {"op": "lahr2", "type": p, "n": n, "k": k, "nb": nb, "a": col(a), "out": col(x), "tau": raw(tau),
               "t": col(np.triu(t)), "y": col(y)}


def quasi_triangular(p, blocks, spread=2.0, integer=False):
    """A Schur form with diagonal blocks of the orders given."""
    dt, n = TYPES[p], sum(blocks)
    t = np.triu(numbers(dt, n, n))
    if integer:
        t = np.triu(np.round(3 * t))
    j = 0
    for i, k in enumerate(blocks):
        value = (i - len(blocks) / 2) * spread + rng.uniform(-0.3, 0.3)
        if integer:
            value = i // 2
        for r in range(k):
            t[j + r, j + r] = value + (0 if p in "sd" or integer else 1j * rng.uniform(-1, 1))
        if k == 2:
            c = rng.uniform(0.3, 1.5)
            t[j + 1, j] = c * rng.choice([-1, 1])
            t[j, j + 1] = -np.sign(t[j + 1, j].real) * rng.uniform(0.3, 1.5)
        j += k
    return np.asfortranarray(t)


def eigenvalues(p, n):
    """Output arrays of the eigenvalues, and a function that makes complex numbers of them."""
    if p in "cz":
        w = np.zeros(n, TYPES[p])
        return [w], lambda: w
    wr, wi = np.zeros(n, TYPES[p]), np.zeros(n, TYPES[p])
    return [wr, wi], lambda: (wr + 1j * wi).astype(np.complex64 if p == "s" else np.complex128)


def reordering(p):
    dt = TYPES[p]
    shapes = [(1, 1, 1, 1, 1, 1)] if p in "cz" else [
        (1, 1, 1, 1, 1), (2, 1, 1, 2, 1), (1, 2, 2, 1, 2), (2, 2, 2), (1, 1, 2), (2, 1), (1, 2), (2, 2, 1, 1, 1)]
    for blocks in shapes:
        n = sum(blocks)
        for ifst, ilst in itertools.product(range(1, n + 1), repeat=2):
            if n > 3 and (ifst + 2 * ilst) % 3:
                continue
            t = quasi_triangular(p, blocks)
            q = np.eye(n, dtype=dt, order="F")
            x, first, last, info = t.copy("F"), integers(1), integers(1), integers(1)
            first[0], last[0] = ifst, ilst
            if p in "cz":
                call(p + "trexc", "V", n, x, n, q, n, ifst, ilst, info)
            else:
                call(p + "trexc", "V", n, x, n, q, n, first, last, np.zeros(n, dt), info)
            yield {"op": "trexc", "type": p, "n": n, "ifst": ifst, "ilst": ilst, "t": col(t), "out": col(x),
                   "q": col(q), "first": int(first[0]), "last": int(last[0]), "info": int(info[0])}
    if p in "cz":
        return
    # Single exchanges, also of blocks with (almost) the same eigenvalues, which LAPACK may refuse.
    for n1, n2, case in itertools.product((1, 2), (1, 2), range(6)):
        n = n1 + n2 + 2
        t = quasi_triangular(p, (1, n1, n2, 1), spread=0 if case > 2 else 1)
        if case > 2:
            a, b = 1, 1 + n1
            for i in range(n1):
                t[a + i, a + i] = 1
            for i in range(n2):
                t[b + i, b + i] = 1 + (case - 3) * np.finfo(dt).eps * 4
            if n1 == n2 == 2:
                t[b, b + 1], t[b + 1, b] = t[a, a + 1], t[a + 1, a]
        if case == 5:
            t[1 : 1 + n1, 1 + n1 : n - 1] *= np.exp2(12)
        q, x, info = np.eye(n, dtype=dt, order="F"), t.copy("F"), integers(1)
        call(p + "laexc", 1, n, x, n, q, n, 2, n1, n2, np.zeros(n, dt), info)
        yield {"op": "laexc", "type": p, "n": n, "n1": n1, "n2": n2, "t": col(t), "out": col(x), "q": col(q),
               "info": int(info[0])}


def qr_algorithm(p):
    dt = TYPES[p]
    work = np.zeros(4096, dt)

    def run(name, h, ilo, ihi, wantt=True):
        n = len(h)
        t, z, info = h.copy("F"), np.eye(n, dtype=dt, order="F"), integers(1)
        out, w = eigenvalues(p, n)
        if name == "hseqr":
            call(p + name, "S" if wantt else "E", "V" if wantt else "N", n, ilo, ihi, t, n, *out, z, n, work, len(work), info)
        else:
            call(p + name, int(wantt), int(wantt), n, ilo, ihi, t, n, *out, 1, n, z, n, info)
        assert info[0] == 0
        r = {"op": name, "type": p, "n": n, "ilo": ilo, "ihi": ihi, "schur": wantt, "w": raw(w())}
        if n <= 12:
            r.update(h=col(h))
            if wantt:
                r.update(t=col(t), z=col(z))
        return r

    for n in (1, 2, 3, 4, 6, 9, 12):
        h = np.triu(numbers(dt, n, n), -1)
        yield run("hseqr", h, 1, n)
        yield run("hseqr", h, 1, n, False)
        yield run("lahqr", h, 1, n)
        if n > 4:
            h[1, 0] = h[-1, -2] = 0
            yield run("hseqr", h, 2, n - 1)
            yield run("lahqr", h, 2, n - 1)
            # A splitting matrix, and rows where the iteration can start later.
            h[3, 2] = 0
            h[n // 2 + 1, n // 2] *= np.finfo(REAL[p]).eps * 8
            yield run("hseqr", h, 1, n)
    # Exceptional shifts are needed for cyclic permutations.
    for n in (3, 4, 7, 10):
        h = np.zeros((n, n), dt, "F")
        h[np.arange(1, n), np.arange(n - 1)] = 1
        h[0, -1] = 1
        yield run("hseqr", h, 1, n)
        yield run("lahqr", h, 1, n)
    if p in "cz":
        # Real matrices.
        for n in (4, 8):
            h = np.triu(numbers(dt, n, n), -1).real.astype(dt)
            yield run("hseqr", np.asfortranarray(h), 1, n)


def triangular_vectors(p):
    dt = TYPES[p]
    work = np.zeros(40 * 80, dt)

    def run(t, how, side):
        n = len(t)
        select = rng.integers(0, 2, n)
        vl, vr = np.zeros((n, n), dt, "F"), np.zeros((n, n), dt, "F")
        q = np.zeros((0, 0), dt)
        if how == "B":
            q = np.asfortranarray(np.linalg.qr(numbers(dt, n, n))[0])
            vl[:], vr[:] = q, q
        flags = np.array(select, np.int64)
        # Logical arrays have elements as large as integers.
        m, info = integers(1), integers(1)
        rwork = [np.zeros(n, REAL[p]), n] if p in "cz" else []
        call(p + "trevc3", side, how, flags, n, t.copy("F"), n, vl, n, vr, n, n, m, work, len(work), *rwork, info)
        assert info[0] == 0
        r = {"op": "trevc", "type": p, "n": n, "how": how, "side": side, "t": col(t), "m": int(m[0]),
             "select": raw(select, np.uint8), "q": col(q)}
        if side in "BL":
            r["vl"] = col(vl[:, : m[0]])
        if side in "BR":
            r["vr"] = col(vr[:, : m[0]])
        return r

    shapes = [(1,), (1, 1), (1,) * 5] if p in "cz" else [(1,), (2,), (1, 1, 1), (2, 1, 2), (1, 2, 1, 2), (2, 2, 2)]
    for blocks in shapes:
        for how, side in itertools.product("ABS", "LRB"):
            yield run(quasi_triangular(p, blocks), how, side)
    for blocks in ((1, 1, 1, 1), (1, 1, 2, 2) if p in "sd" else (1, 1, 1)):
        # Equal eigenvalues.
        yield run(quasi_triangular(p, blocks, integer=True), "B", "B")
        yield run(quasi_triangular(p, blocks, integer=True), "A", "B")
    # Overflow has to be avoided.
    big = REAL[p](np.finfo(REAL[p]).max) / 256
    for blocks in ((1, 1, 1, 1), (1, 2, 1, 2) if p in "sd" else (1, 1, 1)):
        t = quasi_triangular(p, blocks) * REAL[p](0.125)
        t[0, 1:] *= big
        yield run(t, "A", "B")
        t = quasi_triangular(p, blocks) * REAL[p](0.125)
        t[:-1, -1] *= big
        yield run(t, "A", "B")


def triangular_systems(p):
    dt = TYPES[p]
    limit = np.finfo(REAL[p])

    def matrices():
        yield "random", numbers(dt, 5, 5) + 2 * np.eye(5)
        yield "growing", 40 * numbers(dt, 12, 12) + np.diag(numbers(dt, 12))
        yield "singular", np.triu(numbers(dt, 4, 4)) * [1, 1, 0, 1]
        yield "nearly singular", numbers(dt, 4, 4) * np.array([1, limit.tiny * 2, 1, 1], REAL[p])
        yield "tiny pivots", numbers(dt, 4, 4) + np.diag(np.full(4, limit.tiny * 3) - np.diagonal(numbers(dt, 4, 4)))
        yield "large", numbers(dt, 4, 4) * REAL[p](limit.max / 8)
        yield "small", numbers(dt, 4, 4) * REAL[p](limit.tiny * 8)
        yield "steep", numbers(dt, 6, 6) * np.array([1, limit.max / 16, 1, limit.tiny**0.5, 1, 1], REAL[p])

    for uplo, trans, diag in itertools.product("UL", "NTC", "NU"):
        for name, a in matrices():
            n = len(a)
            a = np.asfortranarray(a.astype(dt))
            b = numbers(dt, n)
            if name == "growing":
                b *= REAL[p](limit.max / 1e6)
            x, scale, cnorm, info = b.copy(), np.zeros(1, REAL[p]), np.zeros(n, REAL[p]), integers(1)
            call(p + "latrs", uplo, trans, diag, "N", n, a, n, x, scale, cnorm, info)
            assert info[0] == 0
            yield {"op": "latrs", "type": p, "case": name, "n": n, "uplo": uplo, "trans": trans, "diag": diag,
                   "a": col(a), "b": raw(b), "x": raw(x), "scale": raw(scale), "cnorm": raw(cnorm)}


def parameters():
    sizes = [*range(1, 80), 100, 149, 150, 151, 200, 300, 500, 501, 589, 590, 591, 1000, 2999, 3000, 5999, 6000, 9000]
    for spec in range(12, 17):
        values = [call("iparmq", spec, "DLAQR0", "SV", n, 1, n, n, result=ctypes.c_int64) for n in sizes]
        yield {"op": "iparmq", "type": "", "spec": spec, "n": sizes, "values": values}


def main():
    records = list(parameters())
    for p in "sdcz":
        with np.errstate(all="ignore"):
            if p in "sd":
                records += tiny_systems(p)
            else:
                records += triangular_systems(p)
            for part in (first_columns, balancing, hessenberg, reordering, qr_algorithm, triangular_vectors):
                records += part(p)
    golden.write_records("linalg", "lapack_eig_steps", records)


if __name__ == "__main__":
    main()
