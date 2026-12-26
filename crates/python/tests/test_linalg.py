"""`numpy.linalg._umath_linalg` and `numpy.linalg.lapack_lite`, compared with the real NumPy.

What the ufuncs compute is tested in `crates/linalg/tests`. The matrices here are such that
every BLAS gives the same digits."""

import inspect
import itertools
import math
import random
import re
import textwrap

import pytest
from conftest import compiled, lines, np, real, same_line

UFUNCS = (
    "slogdet det eigh_lo eigh_up eigvalsh_lo eigvalsh_up solve solve1 inv cholesky_lo cholesky_up svd svd_s svd_f eig "
    "eigvals qr_r_raw qr_reduced qr_complete lstsq"
).split()


def ours(function, *args):
    """`real` with the package under test."""
    scope = {"np": np()}
    exec(textwrap.dedent(inspect.getsource(function)), scope)
    return scope[function.__name__](*args)


def describe(module, names):
    import importlib

    m = importlib.import_module(module)
    found = []
    for name in names:
        f = getattr(m, name)
        found.append((repr(f), f.__name__, f.__doc__, f.signature, f.nin, f.nout, f.nargs, f.ntypes, f.types, f.identity))
    return found, [n for n in vars(m) if not n.startswith("__")], getattr(m, "_ilp64", None), getattr(m, "__version__", None)


@pytest.mark.parametrize("module, names", [
    ("numpy.linalg._umath_linalg", UFUNCS),
    ("numpy.fft._pocketfft_umath", ["fft", "ifft", "rfft_n_even", "rfft_n_odd", "irfft"]),
    ("numpy.linalg.lapack_lite", []),
])
def test_modules(module, names):
    np()
    compiled(module)
    got, all_names, *rest = describe(module, names)
    want, want_names, *want_rest = real(describe, module, names)
    assert got == want
    assert rest == want_rest
    assert sorted(all_names) == sorted(want_names)


L = "import numpy.linalg._umath_linalg as u;;"
A = L + "a = np.array([[2., 0], [0, 4]]);;"


@lines(rf"""
{A}u.det(a)
{A}u.det(np.array([a, a * 2, a * 0]))
{A}u.slogdet(-a)
{A}u.slogdet(np.array([a, a * 0]))
{A}u.inv(a)
{A}u.inv(a.astype('f'))
{A}u.inv(a.astype('D'))
{A}u.inv(a.astype('i'))
{A}u.inv([[2, 0], [0, 4]])
{A}u.inv(a, out=np.zeros((2, 2), 'F'))
{A}u.inv(a, out=np.zeros((2, 2), 'f'))
{A}u.inv(a, out=np.zeros((2, 3)))
{A}u.inv(a, signature='d->d')
{A}u.inv(a, signature='D->D')
{A}u.inv(a, dtype='f')
{A}u.inv(a, axes=[(1, 0), (0, 1)])
{A}u.inv(a, axis=0)
{A}u.inv(a, where=True)
{A}u.inv(a[0])
{A}u.inv(a[:1])
{A}u.inv(np.zeros((0, 0)))
{A}u.inv(a, a, a)
{A}u.inv()
{A}u.inv(a, foo=1)
{A}u.inv(a.astype('e'))
{A}u.inv(a.astype('S'))
{A}u.inv(None)
{A}u.inv.reduce(a)
{A}u.inv.accumulate(a)
{A}u.inv.at(a, 0)
{A}u.inv.outer(a, a)
{A}u.solve(a, a)
{A}u.solve(a, np.ones((2, 0)))
{A}u.solve(a, a[0])
{A}u.solve1(a, a[0])
{A}u.solve1(a, np.ones(3))
{A}u.cholesky_lo(a * a)
{A}u.cholesky_up(a * a)
{A}u.svd(a)
{A}u.svd(np.zeros((3, 2)))
{A}u.svd(a, out=np.zeros(3))
{A}u.svd_s(np.zeros((3, 2)))[1]
{A}u.svd_f(np.zeros((3, 2)))[1]
{A}u.eigh_lo(np.eye(2))[0]
{A}u.eigvalsh_lo(a)
{A}u.eigvalsh_up(a)
{A}u.eigvals(a)
{A}u.eigvals(a.astype('f'))
{A}u.eigvals(a.astype('F'))
{A}u.eig(a)
{A}u.qr_r_raw(np.zeros((3, 2)))
{A}u.qr_r_raw(np.zeros((3, 2), 'f'))
{A}u.qr_reduced(np.zeros((3, 2)), np.zeros(2))
{A}u.qr_complete(np.zeros((3, 2)), np.zeros(2))
{A}u.lstsq(a, a, 0.5)
{A}u.lstsq(a, a, 1e-9)
{A}u.lstsq(a, a[:1], 1e-9)
{A}u.lstsq(a.astype('F'), a[:, :1], 1e-9)
{A}u.lstsq(a, a, -1, out=(np.zeros((2, 2)), None, None, None))
{A}u.lstsq(a, a, -1, out=(None, None, None, np.zeros(3)))
{A}u.inv.resolve_dtypes((np.dtype('f'), None))
{A}u.lstsq.resolve_dtypes((np.dtype('f'), np.dtype('D'), np.dtype('f'), None, None, None, None))
""")
def test_ufuncs(line, late):
    same_line(line, late)


# A failed matrix leaves INVALID behind. `numpy.linalg` turns it into an exception with a callback.
S = L + "s = np.zeros((2, 2));;"


@lines(rf"""
{S}u.inv(s)
{S}u.inv(np.array([s, np.eye(2), s]))
{S}u.solve(s, np.ones((2, 1)))
{S}u.solve1(s, np.ones(2))
{S}u.cholesky_lo(-np.eye(2))
{S}u.det(s)
{S}u.eigvals(np.full((2, 2), np.nan))
{S}u.svd(np.full((2, 2), np.nan))
{S}u.lstsq(np.full((2, 2), np.nan), np.ones((2, 1)), 1.)
""")
def test_failures(line, late):
    same_line(line, late)


def errors(ways):
    """What the error callback sees, and what becomes of its exceptions."""
    import numpy.linalg._umath_linalg as u

    class Failed(Exception):
        pass

    seen = []

    def note(*args):
        seen.append(args)

    def fail(*args):
        seen.append(args)
        raise Failed("no inverse")

    def wrong():
        pass

    singular = np.zeros((2, 2))
    for callback, way in ways:
        kwargs = dict(invalid=way, over="ignore", divide="ignore", under="ignore")
        call = {"note": note, "fail": fail, "wrong": wrong}[callback]
        with np.errstate(call=call, **kwargs):
            for f, args in [(u.inv, (singular,)), (u.inv, (np.eye(2),)), (u.inv, (np.array([np.eye(2), singular]),)),
                            (u.solve1, (singular, np.ones(2))), (u.cholesky_lo, (-np.eye(2),)),
                            (u.svd, (singular * np.nan,)), (u.eigvals, (singular * np.nan,)),
                            (u.lstsq, (singular * np.nan, singular, 1.0))]:
                try:
                    r = f(*args)
                    r = r if isinstance(r, tuple) else (r,)
                    seen.append([repr(np.asarray(x).tolist()) for x in r])
                except Exception as e:
                    seen.append((type(e).__name__, str(e)))
    return [repr(s) for s in seen]


def test_error_callback():
    ways = [("note", "call"), ("fail", "call"), ("wrong", "call"), ("fail", "ignore"), ("note", "raise")]
    assert ours(errors, ways) == real(errors, ways)


# ----------------------------------------------------------------------------------------
# lapack_lite


def lapack():
    np()
    return compiled("numpy.linalg.lapack_lite")


def lapack_calls(calls):
    """Results of `(function, m, n, k, lda, ldb, lwork, matrix, other, rcond)`: the dictionary without the
    value of the subroutine, and the arrays."""
    import numpy.linalg.lapack_lite as L

    results = []
    for name, m, n, k, lda, ldb, lwork, matrix, other, rcond in calls:
        function = getattr(L, name)
        dtype = "D" if name[0] == "z" else "d"
        small, large = min(m, n), max(m, n)
        a = np.array(matrix, dtype)
        b = np.array(other, dtype)
        s = np.full(max(small, 0) + 1, 7.0)
        work = np.full(max(lwork, 1), 5, dtype)
        # NumPy's LAPACK has 64 bit integers.
        iwork, rwork = np.zeros(20000, "i"), np.zeros(200000)
        try:
            if name.endswith("geqrf"):
                got = function(m, n, a, lda, b, work, lwork, 99)
            elif name.endswith("gqr"):
                got = function(m, n, k, a, lda, b, work, lwork, 99)
            elif name == "dgelsd":
                got = function(m, n, k, a, lda, b, ldb, s, rcond, 42, work, lwork, iwork, 99)
            else:
                got = function(m, n, k, a, lda, b, ldb, s, rcond, 42, work, lwork, rwork, iwork, 99)
        except Exception as e:
            results.append((type(e).__name__, str(e)))
            continue
        if name.endswith("lsd"):
            arrays = [b.tolist(), s.tolist(), float(rwork[0]), int(iwork[0])]
        else:
            arrays = [a.tolist(), b.tolist()]
        assert list(got)[0] == name + "_"
        results.append((list(got), {k: v for k, v in got.items() if k != name + "_"}, complex(work[0]), arrays))
    return results


def numbers(rng, complex_, count):
    values = [rng.uniform(-3, 3) for _ in range(count)]
    return [complex(x, rng.uniform(-3, 3)) for x in values] if complex_ else values


def valid_calls(rng):
    sizes = [0, 1, 2, 3, 5, 8, 24, 27, 33, 60]
    for name in ["dgeqrf", "zgeqrf", "dorgqr", "zungqr", "dgelsd", "zgelsd"]:
        for _ in range(60):
            m, n, k = rng.choice(sizes), rng.choice(sizes), rng.choice([1, 2, 3, 30])
            if name.endswith("gqr"):
                m, n = max(m, n), min(m, n)
                k = rng.randint(0, n)
            lda, ldb = max(m, 1) + rng.choice([0, 0, 3]), max(m, n, 1) + rng.choice([0, 0, 2])
            matrix = numbers(rng, name[0] == "z", lda * max(n, 1))
            if name.endswith("lsd") and rng.random() < 0.2:
                matrix = [x * rng.choice([0, 0, 1]) for x in matrix]  # not of full rank
            other = numbers(rng, name[0] == "z", ldb * k if name.endswith("lsd") else max(m, n, k, 1))
            yield (name, m, n, k, lda, ldb, 20000, matrix, other, rng.choice([-1.0, 1e-3, 0.4]))


def near(got, want, tol):
    if isinstance(want, list):
        assert len(got) == len(want)
        for g, w in zip(got, want):
            near(g, w, tol)
    else:
        assert abs(got - want) <= tol, (got, want)


def largest(x):
    return max((largest(y) for y in x), default=0) if isinstance(x, list) else abs(x)


def test_lapack_results():
    lapack()
    calls = list(valid_calls(random.Random(5)))
    for call, got, want in zip(calls, ours(lapack_calls, calls), real(lapack_calls, calls), strict=True):
        assert got[:3] == want[:3], (call[:7], got, want)
        for g, w in zip(got[3], want[3], strict=True):
            # The matrices are random, with condition numbers up to some thousands.
            near(g, w, 1e-10 * max(largest(w), 1))


def test_lapack_work_space():
    """What a question for the best size answers."""
    lapack()
    rng = random.Random(6)
    sizes = [0, 1, 2, 3, 5, 10, 24, 25, 26, 27, 40, 51, 52, 53, 100, 103, 104, 105, 207, 208, 209, 415, 416, 500, 1000, 70000]
    names = ["dgeqrf", "zgeqrf", "dorgqr", "zungqr", "dgelsd", "zgelsd"]
    calls = [(rng.choice(names), rng.choice(sizes), rng.choice(sizes), rng.choice([0, 1, 2, 3, 30, 400]), 70000, 70000, -1, [1.0], [1.0], 0.0)
             for _ in range(1500)]
    calls += [(name, m, m, 1, m, m, -1, [1.0], [1.0], 0.0) for name in names[:4] for m in [2**32 + 1, 2**40]]
    for call, got, want in zip(calls, ours(lapack_calls, calls), real(lapack_calls, calls), strict=True):
        if len(want) == 4 and want[1]["info"] < 0:
            check_illegal(got, call, want)
        else:
            assert got == want, call


def check_illegal(got, call, want):
    """The LAPACK of the real NumPy prints the text and returns the number of the argument. NumPy's
    own `xerbla` (`python_xerbla.c`) raises it."""
    name, number = call[0].upper(), -want[1]["info"]
    assert got == ("ValueError", f"On entry to {name} parameter number {number} had an illegal value"), call


def test_lapack_illegal_arguments():
    lapack()
    values = [-2, 0, 1, 2, 3]
    calls = [
        (name, m, n, k, lda, ldb, lwork, [1.0] * 9, [1.0] * 9, 0.0)
        for name in ["dgeqrf", "zgeqrf", "dorgqr", "zungqr", "dgelsd", "zgelsd"]
        for m, n, k, lda, lwork in itertools.product(values, values, [-1, 0, 2, 3], [0, 1, 2], [-1, 0, 2, 5000])
        for ldb in ([1, 3] if name.endswith("lsd") else [3])
    ]
    found = 0
    for call, got, want in zip(calls, ours(lapack_calls, calls), real(lapack_calls, calls), strict=True):
        name, m, n, k = call[:4]
        if name.endswith("lsd") and k == 0 and m > 0 and n > 0 and want[1]["info"] == -4:
            # The solver complains about the missing right-hand sides.
            assert got == ("ValueError", f"On entry to {name[0].upper()}LALSD parameter number 4 had an illegal value")
        elif want[1]["info"] < 0:
            found += 1
            check_illegal(got, call, want)
        else:
            assert got[:2] == want[:2], call
            assert got[2] == want[2], call
    assert found > 1000


def test_lapack_least_work():
    """One element less than the least size is an error, for all kinds of shapes."""
    lapack()

    def least(calls, sizes):
        import numpy.linalg.lapack_lite as L

        found = []
        for name, m, n, k in calls:
            dtype = "D" if name[0] == "z" else "d"
            ok = []
            for lwork in sizes:
                # Without elements in the matrix nothing is computed.
                a, b = np.zeros(m * n, dtype), np.zeros(max(m, n) * k, dtype)
                s, work, rwork, iwork = np.zeros(m + n), np.zeros(sizes[-1], dtype), np.zeros(200000), np.zeros(20000, "i")
                args = [m, n, k, a, m, b, max(m, n), s, 0.5, 1, work, lwork, rwork, iwork, 0]
                if name == "dgelsd":
                    del args[12]
                try:
                    ok.append(getattr(L, name)(*args)["info"] == 0)
                except ValueError:
                    ok.append(False)
            found.append(ok.index(True))
        return found

    calls = [(name, m, n, k) for name in ["dgelsd", "zgelsd"]
             for m, n, k in [(1, 1, 1), (3, 2, 1), (2, 3, 1), (30, 27, 2), (27, 30, 9), (2, 60, 1), (60, 2, 5), (30, 3, 700), (3, 30, 700)]]
    sizes = [*range(1, 5000, 7)]
    assert ours(least, calls, sizes) == real(least, calls, sizes)


def test_lapack_not_finite():
    """Scaling the matrix fails: `python_xerbla.c` raises what the routine reports."""
    L = lapack()
    for name, dtype in [("dgelsd", "d"), ("zgelsd", "D")]:
        for bad in [math.nan, math.inf]:
            for k in [0, 1]:
                a = np().array([1.0, bad, 3, 4], dtype)
                z = np().zeros
                args = [2, 2, k, a, 2, z(4, dtype), 2, z(2), 0.1, 0, z(5000, dtype), 5000, z(9999), z(9999, "i"), 0]
                if name == "dgelsd":
                    del args[12]
                with pytest.raises(ValueError) as e:
                    getattr(L, name)(*args)
                assert str(e.value) == f"On entry to {name[0].upper()}LASCL parameter number 4 had an illegal value"


W = "import numpy.linalg.lapack_lite as L;;a = np.eye(2);;z = np.eye(2) + 0j;;w = np.zeros(4096);;zw = w + 0j;;i = np.zeros(4096, 'i');;f = lambda d: {k: v for k, v in d.items() if k[-1] != '_'};;"


@lines(rf"""
{W}L.dgeqrf()
{W}L.dgeqrf(1, 2, 3)
{W}L.dgeqrf(m=1)
{W}L.zgeqrf(1)
{W}L.dorgqr(1)
{W}L.zungqr(1)
{W}L.dgelsd(1)
{W}L.zgelsd(1)
{W}L.xerbla(1, 2, 3)
{W}L.xerbla(a=1)
{W}L.xerbla()
{W}L.dgeqrf('2', 2, a, 2, w, w, 9, 0)
{W}L.dgeqrf(2.5, 2, a, 2, w, w, 9, 0)
{W}L.dgeqrf(2**64, 2, a, 2, w, w, 9, 0)
{W}L.dgelsd(2, 2, 1, a, 2, w, 2, w, 'x', 0, w, 4096, i, 0)
{W}L.dgeqrf(2, 2, [1, 2], 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, a.T[::2], 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, np.ones((3, 2), order='F'), 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, a.astype('f'), 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, a.astype('g'), 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, z, 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, a.astype('>d'), 2, w, w, 9, 0)
{W}L.dgeqrf(2, 2, a, 2, w[::2], w, 9, 0)
{W}L.dgeqrf(2, 2, a, 2, None, w, 9, 0)
{W}L.dgeqrf(2, 2, a, 2, w, 7, 9, 0)
{W}L.zgeqrf(2, 2, a, 2, w, w, 9, 0)
{W}L.zgeqrf(2, 2, z, 2, w, w, 9, 0)
{W}L.zgeqrf(2, 2, z, 2, zw, w, 9, 0)
{W}L.dorgqr(2, 2, 2, z, 2, w, w, 9, 0)
{W}L.dorgqr(2, 2, 2, a, 2, z, w, 9, 0)
{W}L.dorgqr(2, 2, 2, a, 2, w, z, 9, 0)
{W}L.zungqr(2, 2, 2, a, 2, w, w, 9, 0)
{W}L.zungqr(2, 2, 2, z, 2, w, w, 9, 0)
{W}L.zungqr(2, 2, 2, z, 2, zw, w, 9, 0)
{W}L.dgelsd(2, 2, 1, z, 2, w, 2, w, 0.1, 0, w, 4096, i, 0)
{W}L.dgelsd(2, 2, 1, a, 2, z, 2, w, 0.1, 0, w, 4096, i, 0)
{W}L.dgelsd(2, 2, 1, a, 2, w, 2, z, 0.1, 0, w, 4096, i, 0)
{W}L.dgelsd(2, 2, 1, a, 2, w, 2, w, 0.1, 0, z, 4096, i, 0)
{W}L.dgelsd(2, 2, 1, a, 2, w, 2, w, 0.1, 0, w, 4096, w, 0)
{W}L.dgelsd(2, 2, 1, a, 2, w, 2, w, 0.1, 0, w, 4096, i.astype('l'), 0)
{W}L.zgelsd(2, 2, 1, a, 2, zw, 2, w, 0.1, 0, zw, 4096, w, i, 0)
{W}L.zgelsd(2, 2, 1, z, 2, w, 2, w, 0.1, 0, zw, 4096, w, i, 0)
{W}L.zgelsd(2, 2, 1, z, 2, zw, 2, zw, 0.1, 0, zw, 4096, w, i, 0)
{W}L.zgelsd(2, 2, 1, z, 2, zw, 2, w, 0.1, 0, w, 4096, w, i, 0)
{W}L.zgelsd(2, 2, 1, z, 2, zw, 2, w, 0.1, 0, zw, 4096, zw, i, 0)
{W}L.zgelsd(2, 2, 1, z, 2, zw, 2, w, 0.1, 0, zw, 4096, w, w, 0)
{W}f(L.dgelsd(2, 2, 1, a, 2, w, 2, w.copy(), 0.1, 0, w.copy(), 4096, i, 0))
{W}f(L.zgelsd(2, 2, 1, z, 2, zw, 2, w, 0.1, 0, zw.copy(), 4096, w, i, 0))
{W}f(L.dorgqr(2, 2, 0, a, 2, w, w.copy(), 9, 0)), a
{W}f(L.zungqr(2, 1, 0, z, 2, zw, zw.copy(), 9, 0)), z
""")
def test_lapack_arguments(line, late):
    same_line(line, late)


def test_lapack_memory():
    """Arrays that LAPACK would leave are refused, operands may share memory or be unaligned."""
    L, n = lapack(), np()
    a, w, i = n.eye(3), n.zeros(4096), n.zeros(4096, "i")

    def refused(name, text, *args):
        with pytest.raises(L.LapackError, match="^" + re.escape(text) + "$"):
            getattr(L, name)(*args)

    small = "Parameter {} is too small in lapack_lite.{}"
    refused("dgeqrf", small.format("a", "dgeqrf"), 4, 3, a, 4, w, w, 9, 0)
    refused("dgeqrf", small.format("a", "dgeqrf"), 3, 3, a, 4, w, w, 9, 0)
    refused("dgeqrf", small.format("a", "dgeqrf"), 3, 3, a, 2**62, w, w, 9, 0)
    refused("dgeqrf", small.format("tau", "dgeqrf"), 3, 3, a, 3, n.zeros(2), w, 9, 0)
    refused("dgeqrf", small.format("work", "dgeqrf"), 3, 3, a, 3, w, n.zeros(0), -1, 0)
    refused("dorgqr", small.format("a", "dorgqr"), 4, 3, 1, a, 4, w, w, 9, 0)
    refused("dorgqr", small.format("tau", "dorgqr"), 3, 3, 2, a, 3, n.zeros(1), w, 9, 0)
    refused("dgelsd", small.format("a", "dgelsd"), 4, 3, 1, a, 4, w, 4, w, 0.1, 0, w, 4096, i, 0)
    refused("dgelsd", small.format("b", "dgelsd"), 3, 3, 1, a, 3, n.zeros(2), 3, w, 0.1, 0, w, 4096, i, 0)
    refused("dgelsd", small.format("s", "dgelsd"), 3, 3, 1, a, 3, w, 3, n.zeros(2), 0.1, 0, w, 4096, i, 0)
    refused("dgelsd", small.format("iwork", "dgelsd"), 3, 3, 1, a, 3, w, 3, w, 0.1, 0, w, 4096, i[:0], 0)
    fixed = a.copy()
    fixed.flags.writeable = False
    refused("dgeqrf", "Parameter a in lapack_lite.dgeqrf is read-only", 3, 3, fixed, 3, w, w, 9, 0)
    assert (fixed == a).all()

    want = n.array([[1.0, 2, 3], [4, 5, 6.5], [7, 8, 1]])
    tau = n.zeros(3)
    unaligned = n.frombuffer(bytearray(b"x" + want.tobytes()), dtype="d", offset=1).reshape(3, 3)
    assert not unaligned.flags.aligned
    L.dgeqrf(3, 3, unaligned, 3, w[:3], w[2:], 9, 0)
    L.dgeqrf(3, 3, want, 3, tau, w, 9, 0)
    assert (unaligned == want).all()
    x = n.eye(1)
    assert L.dorgqr(1, 1, 1, x, 1, x, x, 1, 0)["info"] == 0
