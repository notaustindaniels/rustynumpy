"""Golden records of the parts of LAPACK's QR algorithm for large matrices (sweeps with many
shifts, early deflation, the order in which eigenvalues come out), and of the signs of zeros
on which the result for sparse matrices depends. From the library that `numpy.linalg` calls.

    python tools/golden/gen_lapack_multishift.py
"""

import golden  # noqa: I001  (must come before numpy)

import itertools

import numpy as np

from wheel_lapack import REAL, TYPES, call, integers

raw = golden.raw
rng = np.random.default_rng(20261226)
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


def seeded(p, seed, n, kind):
    """A matrix that both sides can make."""
    cx = p in "cz"
    v = (split_mix(seed, n * n * (1 + cx)) >> np.uint64(11)).astype(np.float64) / 2**52 - 1
    if cx:
        v = v[::2] + 1j * v[1::2]
    a = v.reshape(n, n).T.astype(TYPES[p])
    k = np.arange(n)
    if kind == "diagonal":
        a = a + np.diag(k).astype(REAL[p])
    elif kind == "falling":
        a = a * np.exp2(-(k // 4)).astype(REAL[p])
    elif kind == "rising":
        a = a * np.exp2((k - n) // 4).astype(REAL[p])
    return np.asfortranarray(a.astype(TYPES[p]))


def hessenberg(a):
    return np.asfortranarray(np.triu(a, -1))


KINDS = "plain", "diagonal", "falling", "rising"


def eigenvalue_arrays(p, n):
    return [np.zeros(n, TYPES[p]) for _ in range(1 if p in "cz" else 2)]


def joined(p, parts):
    w = np.zeros(len(parts[0]), COMPLEX[p])
    if p in "cz":
        w[:] = parts[0]
    else:
        w.real, w.imag = parts
    return w


def sweeps(p):
    dt = TYPES[p]
    for (n, ktop, kbot, ns), wantt in itertools.product(((9, 1, 9, 4), (26, 3, 24, 8)), (True, False)):
        h = hessenberg(seeded(p, n, n, "plain"))
        # Outside of the active block the matrix is triangular.
        for i in (ktop - 1, kbot):
            if 0 < i < n:
                h[i, i - 1] = 0
        s = rng.uniform(-1, 1, (ns // 2, 2)) @ [1, 1j]
        s = np.stack([s, s.conj()], 1).ravel().astype(COMPLEX[p])
        shifts = [s.copy()] if p in "cz" else [s.real.copy(), s.imag.copy()]
        z = np.eye(n, dtype=dt, order="F")
        work = [np.zeros(k, dt) for k in (3 * ns, 4 * ns * ns, 2 * n * ns, 2 * n * ns)]
        v, u, wv, wh = work
        call(p + "laqr5", int(wantt), 1, 2, n, ktop, kbot, ns, *shifts, h, n, 1, n, z, n, v, 3, u, 2 * ns, n, wv, n,
             n, wh, 2 * ns)
        yield {"op": "laqr5", "type": p, "wantt": wantt, "n": n, "ktop": ktop - 1, "kbot": kbot, "s": raw(s),
               "h": col(h), "z": col(z)}


def deflations(p):
    dt = TYPES[p]
    for n, nw, kind in itertools.product((30, 60), (2, 9, 19), KINDS):
        h = hessenberg(seeded(p, n, n, kind))
        z = np.eye(n, dtype=dt, order="F")
        ns, nd, parts = integers(1), integers(1), eigenvalue_arrays(p, n)
        work = np.zeros(80 * n, dt)
        call(p + "laqr3", 1, 1, n, 1, n, nw, h, n, 1, n, z, n, ns, nd, *parts, np.zeros(nw * nw, dt), nw, n,
             np.zeros(nw * n, dt), nw, n, np.zeros(nw * n, dt), n, work, len(work))
        yield {"op": "laqr3", "type": p, "n": n, "kind": kind, "nw": nw, "shifts": int(ns[0]), "deflated": int(nd[0])}


def eigenvalues(p, routine, a):
    n, dt = len(a), TYPES[p]
    a, z, parts, info = a.copy("F"), np.eye(n, dtype=dt, order="F"), eigenvalue_arrays(p, n), integers(1)
    work = np.zeros(200 * n, dt)
    if routine == "laqr0":
        call(p + routine, 1, 1, n, 1, n, a, n, *parts, 1, n, z, n, work, len(work), info)
    elif routine == "hseqr":
        call(p + routine, "S", "V", n, 1, n, a, n, *parts, z, n, work, len(work), info)
    else:
        real = [np.zeros(2 * n, REAL[p])] if p in "cz" else []
        call(p + routine, "N", "N", n, a, n, *parts, z, n, z, n, work, len(work), *real, info)
    assert info[0] == 0
    return joined(p, parts)


def order(p):
    """The order of eigenvalues, for matrices where it does not depend on rounding."""
    eps = np.finfo(REAL[p]).eps
    for routine, n in (("laqr0", 64), ("hseqr", 80), ("hseqr", 150), ("geev", 80)):
        found = 0
        for seed, kind in itertools.product(range(40), KINDS):
            a = seeded(p, seed, n, kind)
            if routine != "geev":
                a = hessenberg(a)
            w = eigenvalues(p, routine, a)
            limit = float(eps) ** 0.4 * np.max(np.abs(w))
            # Far more than the rounding errors of any kernels, so that matrices for which the
            # order changes only now and then are found, too.
            others = (a * (1 + 64 * eps * rng.choice([-1, 0, 1], a.shape)).astype(REAL[p]) for _ in range(200))
            if all(np.max(np.abs(eigenvalues(p, routine, b.astype(a.dtype)) - w)) < limit for b in others):
                found += 1
                yield {"op": "order", "type": p, "routine": routine, "n": n, "seed": seed, "kind": kind, "w": raw(w)}
            if found == 4:
                break
        print(p, routine, n, found)


def sparse(p):
    """Matrices with zeros of both signs, which decide about the signs of reflectors."""
    dt = TYPES[p]
    values = np.array([0, 0, 0, 0, 0, 0, 0.5, -0.5, 1, -1, 0.75, -0.25])
    for n in (2, 3, 4, 5, 7):
        inputs, forms, vectors = [], [], []
        for _ in range(60):
            h = (rng.choice(values, (n, n)) + 1j * rng.choice(values, (n, n))) * (rng.uniform(size=(n, n)) < 0.6)
            h = hessenberg(h.astype(dt))
            inputs.append(h.T.copy())
            z, w, info = np.eye(n, dtype=dt, order="F"), np.zeros(n, dt), integers(1)
            call(p + "lahqr", 1, 1, n, 1, n, h, n, w, 1, n, z, n, info)
            assert info[0] == 0
            forms.append(np.triu(h).T)
            vectors.append(z.T.copy())
        yield {"op": "sparse", "type": p, "n": n, "h": raw(np.array(inputs)), "t": raw(np.array(forms)),
               "z": raw(np.array(vectors))}


def scaling(p):
    """`x *= alpha`, where the signs of zeros matter."""
    dt = TYPES[p]
    values = np.array([0.0, -0.0, 0.0, -0.0, 1, -1, 0.5, -0.75])
    for (n, inc), alpha in itertools.product(((1, 1), (7, 1), (21, 1), (9, 2)),
                                             (1, -1, 0.5, 1j, -2j, complex(-0.5, -0.0), complex(-0.0, 2), 0.5 - 1j)):
        x = np.zeros(n * inc, dt)
        x.real, x.imag = rng.choice(values, (2, n * inc))
        y = x.copy()
        call(p + "scal", n, np.array([alpha], dt), y, inc)
        yield {"op": "scal", "type": p, "n": n, "inc": inc, "alpha": raw(np.array([alpha], dt)), "x": raw(x), "y": raw(y)}


def main():
    records = []
    for p in "sdcz":
        for part in (sweeps, deflations, order, *((sparse, scaling) if p in "cz" else ())):
            records += part(p)
    golden.write_records("linalg", "lapack_multishift", records)


if __name__ == "__main__":
    main()
