#!/usr/bin/env python3
"""Compares the speed of rustynumpy with that of NumPy.

    python tools/dev.py build --profile release
    python tools/dev.py python tools/benchmark.py                   # everything, in two minutes
    python tools/dev.py python tools/benchmark.py ufuncs sorting    # some groups
    python tools/dev.py python tools/benchmark.py --code 'a + a' --setup 'a = np.arange(1e6)'

Both packages run the same code in this process, in turns, and the fastest run of each
counts. The last column is the time that rustynumpy takes in relation to NumPy: below 1
it is the faster one. Nothing else should run on the machine meanwhile.

Products of matrices use one thread, unless OPENBLAS_NUM_THREADS says something else. The
threads of NumPy's OpenBLAS go on running for a while after a product, and what is measured
next would have to share the processor with them.
"""

import argparse
import ast
import importlib
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# (setup, [statements]) by group. The setup runs once for each package.
GROUPS = {
    "overhead": [
        (
            "a = np.arange(3.0); b = a + 1; i = np.arange(3); x = np.float64(1.5); y = np.float64(2.5);"
            "n = np.int64(3); m = np.eye(3); d = np.dtype('f8'); l = [1.0, 2.0, 3.0]",
            [
                "a + b", "a + 1", "a * 2.5", "np.add(a, b)", "np.add(a, b, out=a)", "a == b", "-a", "np.sqrt(a)",
                "a.sum()", "a.max()", "m.sum(axis=0)", "a.mean()", "np.sqrt(2.0)", "np.add(1.0, 2.0)",
                "x + y", "x * 2.0", "x < y", "n + 1", "float(x)", "x.item()", "np.float64(3.0)",
                "np.array(l)", "np.array([[1, 2], [3, 4]])", "np.array(1.0)", "np.asarray(a)", "np.zeros(3)", "np.empty(3)", "np.ones(3)",
                "np.arange(3)", "np.zeros((2, 3), dtype='f4')", "np.dtype('f8')", "np.dtype(float)", "d == d",
                "a[0]", "a[1:]", "m[0, 1]", "m[0]", "m[:, 1]", "a[i]", "a[a > 1]", "a[...]", "m[None]",
                "a.reshape(3, 1)", "m.T", "a.copy()", "a.astype('f4')", "a.ravel()", "a.shape", "a.dtype", "a.tolist()",
                "np.concatenate([a, b])", "np.stack([a, b])", "np.dot(a, b)", "m @ m", "m @ a", "np.where(a > 1, a, b)",
                "np.isnan(a)", "np.clip(a, 0, 1)", "np.all(a > 0)", "np.linalg.norm(a)", "list(a)", "str(a)",
                "np.broadcast_to(a, (3, 3))", "np.expand_dims(a, 0)", "np.can_cast('i4', 'f4')", "np.result_type('i4', 'f4')",
            ],
        ),
        ("a = np.zeros(3)", ["a[0] = 1.0", "a[:] = 1.0", "a += 1", "a[1:] = a[:-1]"]),
    ],
    "ufuncs": [
        *[
            (
                f"rng = np.random.default_rng(1); a = (rng.random(10000) * 50 + 1).astype('{t}'); b = (rng.random(10000) * 50 + 1).astype('{t}'); out = np.empty(10000, '{t}')",
                [f"np.add(a, b, out)", "np.multiply(a, b, out)", "a < b", "np.maximum(a, b, out)", "np.abs(a, out)", "a * 3"],
            )
            for t in ("f4", "f8", "i4", "i8", "u1", "f2")
        ],
        *[
            (
                f"rng = np.random.default_rng(1); a = (rng.random(10000) * 5 + 0.1).astype('{t}'); b = (rng.random(10000) * 5 + 0.1).astype('{t}'); u = b / 6",
                [
                    "a / b", "np.sqrt(a)", "np.exp(a)", "np.log(a)", "np.sin(a)", "np.cos(a)", "np.tan(a)", "np.tanh(a)", "np.arcsin(u)", "np.arctan2(a, b)",
                    "np.power(a, b)", "a ** 2", "np.floor(a)", "np.isfinite(a)", "np.hypot(a, b)", "np.log1p(a)", "np.expm1(a)", "np.cbrt(a)",
                    "a % b", "a // b", "np.logaddexp(a, b)", "np.signbit(a)", "np.rint(a)",
                ],
            )
            for t in ("f4", "f8")
        ],
        (
            "rng = np.random.default_rng(1); a = rng.integers(1, 1000, 10000); b = rng.integers(1, 100, 10000); c = a.astype('i4'); f = a.astype('f8')",
            ["a // b", "a % b", "a // 7", "a ** 2", "a & b", "a << 2", "a + f", "c + a", "c * 1.5", "np.gcd(a, b)", "np.bitwise_count(a)", "a / b", "~a", "a == 3"],
        ),
        (
            "a = np.arange(10000) + 1j; b = a.astype('c8'); s = np.arange(20000.0)[::2]; m = np.arange(1e4).reshape(100, 100); v = np.arange(100.0)",
            ["a * a", "a + a", "a / (a + 1)", "np.abs(a)", "b * b", "np.exp(a * 1e-4)", "a.conj()", "s + s", "s * 2", "np.exp(s * 1e-5)", "m + v", "m + v[:, None]", "m * m.T"],
        ),
        ("a = np.arange(3e6); b = a + 1", ["a + b", "a * 2 + b", "a > b", "np.sqrt(a)"]),
        ("p = np.arange(10000) % 3 == 0; q = np.arange(10000) % 2 == 0", ["p & q", "~p", "p | q", "p ^ q", "np.logical_and(p, q)", "p == q"]),
    ],
    "reductions": [
        *[
            (
                f"a = (np.random.default_rng(1).random((100, 100)) * 100).astype('{t}'); v = a.ravel()",
                ["v.sum()", "a.sum(axis=0)", "a.sum(axis=1)", "v.max()", "a.min(axis=0)", "a.max(axis=1)", "v.argmax()", "a.argmin(axis=0)", "v.cumsum()", "v.prod()"],
            )
            for t in ("f4", "f8", "i4", "i8")
        ],
        (
            "a = np.random.default_rng(1).random((100, 100)); p = a > 2; w = a > 0.5; n = np.where(a > 0.9, np.nan, a)",
            [
                "a.mean()", "a.mean(axis=0)", "a.std()", "a.var(axis=1)", "np.median(a)", "np.median(a, axis=0)", "np.percentile(a, 90)", "np.quantile(a, [0.1, 0.5], axis=1)",
                "np.nansum(n)", "np.nanmean(n, axis=0)", "np.nanmax(n)", "p.any()", "p.all()", "w.any(axis=0)", "np.count_nonzero(w)", "np.count_nonzero(a)", "np.ptp(a)", "np.average(a, weights=a)",
                "np.add.reduceat(a.ravel(), np.arange(0, 10000, 7))", "np.diff(a)", "np.gradient(a[0])", "np.trapezoid(a)", "a.sum(where=w)", "np.cumsum(a, axis=0)", "a.sum(axis=(0, 1), keepdims=True)",
            ],
        ),
        ("a = np.zeros(1000); i = np.arange(10000) % 1000; x = np.ones(10000)", ["np.add.at(a, i, 1.0)", "np.add.at(a, i, x)", "np.bincount(i)", "np.bincount(i, x)", "np.histogram(x, 50)", "np.digitize(x, a[:10])"]),
    ],
    "indexing": [
        (
            "rng = np.random.default_rng(1); a = rng.random(100000); i = rng.integers(0, 100000, 10000); m = a > 0.5; r = m & (np.arange(100000) < 5000); v = rng.random(10000); b = a.reshape(100, 1000); j = rng.integers(0, 100, 10000); k = rng.integers(0, 1000, 10000)",
            [
                "a[i]", "a[m]", "a[r]", "a[::2].copy()", "a[i] = v", "a[m] = 0.5", "np.take(a, i)", "a.take(i)", "np.put(a, i, v)", "np.where(m, a, 0.0)", "np.where(m)", "np.nonzero(m)", "np.flatnonzero(m)",
                "b[j]", "b[j, k]", "b[:, k]", "b[j, k] = v", "b[j[:50], :] = 1", "b[:, ::2].copy()", "np.take(b, k, axis=1)", "np.compress(m, a)", "np.choose(j % 3, [v, v, v])", "np.putmask(a, m, 0.25)", "np.extract(m, a)",
                "np.take_along_axis(b, b.argsort(axis=1), axis=1)", "np.unravel_index(i, (100, 1000))", "np.ravel_multi_index((j, k), (100, 1000))", "np.diagonal(b).copy()", "np.tril(b)", "np.select([m], [a])",
            ],
        ),
        ("a = np.arange(1000.0); m = np.zeros((30, 30))", ["for x in a: pass", "for i in range(100): a[i]", "for i in range(100): a[i] = 0.5", "for i in range(30): m[i, i]", "for i in range(30): m[i, :]", "a.tolist()", "np.array(a.tolist())", "for x in a.flat: pass"]),
    ],
    "manipulation": [
        (
            "a = np.random.default_rng(1).random((300, 400)); f = a.astype('f4'); i = (a * 100).astype('i4'); b = a.astype('>f8'); s = [a[k] for k in range(300)]",
            [
                "a.copy()", "a.T.copy()", "np.ascontiguousarray(a.T)", "a.astype('f4')", "a.astype('i8')", "i.astype('f8')", "f.astype('f8')", "i.astype('i8')", "a.astype('?')", "b.astype('f8')", "b.byteswap()", "a.astype('c16')", "f.astype('f2')",
                "np.concatenate([a, a])", "np.concatenate([a, a], axis=1)", "np.stack(s)", "np.vstack(s)", "np.tile(a, (2, 2))", "np.repeat(a, 3, axis=0)", "np.repeat(a, 3, axis=1)", "np.roll(a, 7, axis=1)", "np.flip(a).copy()", "np.rot90(a).copy()",
                "a.ravel('F')", "a.reshape(400, 300, order='F')", "np.pad(a, 5)", "np.pad(a, 5, mode='reflect')", "np.split(a, 10)", "a.tobytes()", "np.zeros((300, 400))", "np.ones((300, 400))", "np.full((300, 400), 2.5)", "np.arange(120000)", "np.linspace(0, 1, 120000)", "np.meshgrid(a[0], a[1])", "np.eye(300)", "a.fill(0.5)", "np.insert(a, 5, 1.0, axis=0)", "np.delete(a, 5, axis=1)",
            ],
        ),
    ],
    "sorting": [
        *[
            (
                f"a = (np.random.default_rng(1).random(10000) * 30000).astype('{t}'); s = np.sort(a)",
                ["np.sort(a)", "np.argsort(a)", "np.partition(a, 5000)", "np.argpartition(a, 5000)", "np.sort(a, kind='stable')", "np.searchsorted(s, a)", "np.sort(s)"],
            )
            for t in ("f8", "f4", "i8", "i4", "i2")
        ],
        (
            "rng = np.random.default_rng(1); a = rng.integers(0, 1000, 10000); b = rng.integers(0, 1000, 10000); m = rng.random((100, 100)); w = np.array([f'word{i}' for i in a[:2000]])",
            ["np.unique(a)", "np.unique(a, return_inverse=True)", "np.unique(m)", "np.lexsort((a, b))", "np.sort(m, axis=0)", "np.argsort(m, axis=1)", "np.isin(a, b[:50])", "np.intersect1d(a, b)", "np.union1d(a, b)", "np.sort(w)", "np.argsort(w)", "np.unique(w)", "np.argsort(a, kind='stable')"],
        ),
    ],
    "linalg": [
        *[
            (f"rng = np.random.default_rng(1); a = rng.random(({n}, {n})); b = rng.random(({n}, {n})); v = rng.random({n}); f = a.astype('f4')", ["a @ b", "a @ v", "f @ f", "a.T @ a", "np.dot(v, v)"])
            for n in (4, 30, 100, 400)
        ],
        (
            "rng = np.random.default_rng(1); a = rng.random((100, 100)); v = rng.random(100); s = a @ a.T + np.eye(100); k = rng.random((1000, 3, 3)); c = a + 1j * a.T",
            [
                "np.linalg.solve(a, v)", "np.linalg.inv(a)", "np.linalg.det(a)", "np.linalg.svd(a)", "np.linalg.svd(a, compute_uv=False)", "np.linalg.qr(a)", "np.linalg.cholesky(s)", "np.linalg.eigh(s)", "np.linalg.eigvalsh(s)", "np.linalg.eig(a)", "np.linalg.lstsq(a, v)", "np.linalg.pinv(a)", "np.linalg.inv(k)", "np.linalg.det(k)", "k @ k", "c @ c", "np.linalg.solve(c, v)", "np.linalg.norm(a)", "np.linalg.matrix_rank(a)",
                "np.outer(v, v)", "np.inner(a, a)", "np.tensordot(a, a)", "np.kron(a[:10, :10], a[:10, :10])", "np.cross(k[:, 0], k[:, 1])", "np.einsum('ij,jk->ik', a, a)", "np.einsum('ij,ij->', a, a)", "np.einsum('ii->i', a)", "np.einsum('ij->ji', a)", "np.einsum('bij,bj->bi', k, k[:, 0])", "np.trace(a)",
            ],
        ),
        ("rng = np.random.default_rng(1); a = rng.random((500, 500)); s = a @ a.T + np.eye(500)", ["np.linalg.solve(a, a)", "np.linalg.inv(a)", "np.linalg.svd(a)", "np.linalg.eigh(s)", "np.linalg.cholesky(s)"]),
        ("i = np.arange(10000).reshape(100, 100)", ["i @ i", "np.dot(i, i)", "i @ i[0]"]),
    ],
    "fft": [
        ("rng = np.random.default_rng(1); a = rng.random(1024); c = a + 1j; p = rng.random(1009); b = rng.random(65536); m = rng.random((128, 128)); f = a.astype('f4'); s = rng.random((100, 64))", ["np.fft.fft(c)", "np.fft.fft(a)", "np.fft.rfft(a)", "np.fft.irfft(c)", "np.fft.fft(p)", "np.fft.fft(b)", "np.fft.rfft(b)", "np.fft.fft2(m)", "np.fft.rfft2(m)", "np.fft.fft(f)", "np.fft.fft(s, axis=0)", "np.fft.fft(s, axis=1)", "np.convolve(a, a[:50])", "np.correlate(a, a[:50])"]),
    ],
    "random": [
        ("g = np.random.default_rng(1); r = np.random.RandomState(1); a = np.arange(10000); l = np.full(10000, 3.0)", ["g.random(10000)", "g.random(10000, dtype='f4')", "g.normal(size=10000)", "g.standard_normal(10000)", "g.exponential(size=10000)", "g.integers(0, 100, 10000)", "g.integers(0, 2**40, 10000)", "g.integers(0, 100, 10000, dtype='u1')", "g.uniform(0, 5, 10000)", "g.gamma(2.0, size=10000)", "g.poisson(5.0, 10000)", "g.poisson(l)", "g.binomial(10, 0.3, 10000)", "g.beta(2, 3, 10000)", "g.choice(a, 100)", "g.choice(a, 100, replace=False)", "g.permutation(a)", "g.shuffle(a)", "g.multivariate_normal([0, 0], [[1, 0], [0, 1]], 1000)", "g.normal()", "g.random()", "g.integers(10)", "r.rand(10000)", "r.randn(10000)", "r.randint(0, 100, 10000)", "np.random.default_rng(5)"]),
    ],
    "others": [
        ("w = np.array(['Hello', 'World', 'numpy'] * 1000); t = w.astype('T'); u = w.astype('S'); o = np.array(list(range(3000)), dtype=object)", ["np.strings.upper(w)", "np.strings.find(w, 'o')", "np.strings.add(w, w)", "np.strings.str_len(w)", "w == 'World'", "np.strings.upper(t)", "np.strings.add(t, t)", "t == 'World'", "np.sort(t)", "w.astype('T')", "t.astype('U5')", "np.strings.replace(w, 'l', 'LL')", "np.char.join('-', w)", "u.astype('U')", "o + o", "o.sum()", "o * 2", "o == o", "o.astype('i8')"]),
        ("d = np.arange('2000-01-01', '2010-01-01', dtype='M8[D]'); s = d.astype(str); e = d.astype('M8[ns]')", ["d + 1", "d - d[0]", "d.astype('M8[M]')", "e.astype('M8[D]')", "d > d[5]", "d.astype(str)", "s.astype('M8[D]')", "np.busday_count(d, d[::-1])", "np.is_busday(d)", "np.isnat(d)"]),
        ("n = np.arange(3000) / 7; s = n.astype(str)", ["n.astype(str)", "s.astype(float)", "np.array2string(n)", "repr(n[:100])", "np.interp(n, n, n)", "np.polyfit(n, n, 3)", "np.polyval([1, 2, 3], n)", "np.unwrap(n)", "np.nan_to_num(n)", "np.round(n, 2)", "np.isclose(n, n)", "np.array_equal(n, n)", "np.cov(n, n)", "np.corrcoef(n, n)", "np.apply_along_axis(np.sum, 0, n.reshape(30, 100))", "np.vectorize(float)(n)"]),
        ("import io; t = '\\n'.join('1.5 2.5 3.5' for _ in range(1000)); a = np.ma.array(np.arange(1000.0), mask=np.arange(1000) % 7 == 0)", ["np.loadtxt(io.StringIO(t))", "np.genfromtxt(io.StringIO(t))", "np.fromstring(t, sep=' ')", "a + a", "a.mean()", "a.sum()", "np.ma.masked_greater(a, 500)"]),
        ("a = np.zeros((100, 100)); d = np.zeros(1000, 'i4,f8')", ["for x in np.nditer(a): pass", "for x in np.nditer(a, flags=['external_loop']): pass", "for i in np.ndindex(30, 30): pass", "for i, x in np.ndenumerate(a[:30]): pass", "d['f0']", "d['f1'] = 1", "d.copy()", "np.sort(d, order='f0')", "d == d", "np.lib.stride_tricks.sliding_window_view(a, (3, 3)).sum()"]),
    ],
}  # fmt: skip


def measure(functions, seconds):
    """Returns the time of a call of each function, in seconds. They take turns."""
    counts = []
    for function in functions:
        # How many calls take long enough for the clock?
        count = 1
        while (elapsed := function(count)) < 0.0005 and count < 1 << 20:
            count = max(2 * count, int(count * 0.0007 / max(elapsed, 1e-7)))
        counts.append(count)
    best = [math.inf] * len(functions)
    end = time.perf_counter() + seconds
    rounds = 0
    while rounds < 3 or time.perf_counter() < end:
        rounds += 1
        for i, (function, count) in enumerate(zip(functions, counts)):
            best[i] = min(best[i], function(count) / count)
    return best


def timer(np, setup, statement):
    """Returns a function that runs a statement some number of times and returns the seconds."""
    lines = [
        "def run(_count, _clock=_clock):",
        "    _start = _clock()",
        "    for _ in range(_count):",
        f"        {statement}",
        "    return _clock() - _start",
    ]
    namespace = {"np": np, "_clock": time.perf_counter}
    exec(setup, namespace)
    names = [node for node in ast.walk(ast.parse(statement)) if isinstance(node, ast.Name)]
    changed = {name.id for name in names if isinstance(name.ctx, ast.Store)} & namespace.keys()
    if changed:
        # `a += 1` would make `a` a local variable without a value.
        lines.insert(1, f"    global {', '.join(sorted(changed))}")
    exec("\n".join(lines), namespace)
    return namespace["run"]


def duration(seconds):
    for unit, size in (("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


def mean(ratios):
    return math.exp(sum(map(math.log, ratios)) / len(ratios))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("groups", nargs="*", help=f"some of {', '.join(GROUPS)} (default: all)")
    parser.add_argument("--code", help="measure this statement instead")
    parser.add_argument("--setup", default="", help="what to run once before --code")
    parser.add_argument("--seconds", type=float, default=0.15, help="for each statement")
    parser.add_argument("--slower-than", type=float, default=0, help="show only these ratios")
    parser.add_argument("--sort", action="store_true", help="show the worst ratios first")
    parser.add_argument("--json", metavar="FILE", help="also write the times to a file")
    options = parser.parse_args()
    unknown = set(options.groups) - set(GROUPS)
    if unknown:
        parser.error(f"there is no group {', '.join(unknown)}")

    packages = [importlib.import_module(name) for name in ("numpy", "rustynumpy")]
    groups = {name: GROUPS[name] for name in options.groups or GROUPS}
    if options.code:
        groups = {"code": [(options.setup, [options.code])]}
    results = []
    for group, entries in groups.items():
        rows = []
        for setup, statements in entries:
            for statement in statements:
                functions = [timer(np, setup, statement) for np in packages]
                times = measure(functions, options.seconds)
                dtype = setup.partition("astype('")[2].partition("'")[0] if len(entries) > 1 else ""
                rows.append((times[1] / times[0], statement, dtype, *times))
        results += [(group, *row) for row in rows]
        if options.sort:
            rows.sort(reverse=True)
        print(f"\n{group}: {mean([row[0] for row in rows]):.2f}")
        for ratio, statement, dtype, stock, port in rows:
            if ratio >= options.slower_than:
                note = f"  ({dtype})" if dtype else ""
                print(f"  {ratio:6.2f}  {duration(port):>8}  {duration(stock):>8}  {statement}{note}")
    print(f"\nall: {mean([row[1] for row in results]):.2f} (geometric mean of rustynumpy / NumPy)")
    if options.json:
        with open(options.json, "w") as file:
            json.dump(results, file)


if __name__ == "__main__":
    sys.exit(main())
