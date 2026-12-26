"""`numpy._core._umath_tests`, `_struct_ufunc_tests`, `_operand_flag_tests` and `_simd`."""

import json
import os
import random
import subprocess
import sys

import pytest
from conftest import compiled, lines, np, package, real, same_line

T = "import numpy._core._umath_tests as u;;"


def umath():
    return compiled("numpy._core._umath_tests")


# ----------------------------------------------------------------------------------------
# signatures


@lines(r"""
u.test_signature(2, 1, "(i),(i)->()")
u.test_signature(2, 1, b"(i),(i)->()")
u.test_signature(2, 1, "(i1, i2),(J_1)->(_kAB)")
u.test_signature(2, 1, " ( i ) ,\t(i , j ) -> ( )")
u.test_signature(2, 1, "(),()->()")
u.test_signature(2, 1, "(3),(3)->(3)")
u.test_signature(3, 1, "(3),(03,3),(n)->(9)")
u.test_signature(2, 1, "(m?,n),(n,p?)->(m?,p?)")
u.test_signature(3, 1, "(3?),(3?,3?),(n)->(9)")
u.test_signature(1, 2, "(m,m)->(m),(m,m)")
u.test_signature(0, 1, "->(n)")
u.test_signature(1, 0, "(n)->")
u.test_signature(1, 1, "(n,k)->(n,k)")
u.test_signature(2, 1, "((i)),(i)->()")
u.test_signature(2, 1, "(i),)i(->()")
u.test_signature(2, 1, "(i),(j))->()")
u.test_signature(2, 1, "(i),(i)->(")
u.test_signature(2, 1, "(i),(i)->()?")
u.test_signature(2, 1, "(i),i(->()")
u.test_signature(2, 1, "(i)(i)->()")
u.test_signature(2, 1, "(i),(i)>()")
u.test_signature(2, 1, "(i),(i)-()")
u.test_signature(2, 1, "(i),(i)")
u.test_signature(2, 1, "(i)->()")
u.test_signature(2, 1, "(i),(i),(i)->()")
u.test_signature(2, 1, "(i),(i)->(),()")
u.test_signature(2, 1, "(-1),()->()")
u.test_signature(2, 1, "(i,),()->()")
u.test_signature(2, 1, "(1a),()->()")
u.test_signature(2, 1, "(i?),(i)->()")
u.test_signature(2, 1, "(99999999999999999999),(i)->()")
u.test_signature(2, 1, "(0),(i)->()")
u.test_signature(2, 1, "(9223372036854775806),(i)->()")
u.test_signature(2, 1, "(9223372036854775807),(i)->()")
u.test_signature(2, 1, "(+3),(i)->()")
u.test_signature(2, 1, "")
u.test_signature(2, 1, "\xe9")
u.test_signature(0, 0, "->")
u.test_signature(60, 60, "()->()")
u.test_signature(2, 1, 3)
u.test_signature(2, 1, None)
u.test_signature(2, 1)
u.test_signature("a", 1, "()")
""")
def test_signature(line, late):
    same_line(T + line, late)


def test_signatures_random():
    """Texts of the right letters in any order: which are valid, what they mean and the errors."""
    r = random.Random(11)
    parts = ["(", ")", ",", "->", "i", "j", "k2", " ", "3", "12", "?", "()", "(i)", "(i,j)", "(3)", "(n?)"]
    cases = []
    for _ in range(3000):
        if r.random() < 0.6:
            names = ["i", "j", "3", "k", "n?", "2"]
            args = [f"({','.join(r.choice(names) for _ in range(r.randint(0, 3)))})" for _ in range(3)]
            text = f"{args[0]},{args[1]}->{args[2]}"
            if r.random() < 0.3:
                at = r.randrange(len(text))
                text = text[:at] + r.choice(parts) + text[at + r.randint(0, 1):]
        else:
            text = "".join(r.choice(parts) for _ in range(r.randint(1, 9)))
        cases.append((2, 1, text))

    def run(cases):
        import numpy._core._umath_tests as u

        result = []
        for args in cases:
            try:
                result.append(u.test_signature(*args))
            except Exception as e:
                result.append((type(e).__name__, str(e)))
        return result

    want = real(run, cases)
    umath()
    assert run(cases) == want
    assert 500 < sum(w[0] != "ValueError" for w in want) < 2500


# ----------------------------------------------------------------------------------------
# targets

PROGRAM = """
import json, sys
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    from conftest import compiled
    u, s = compiled("numpy._core._umath_tests"), compiled("numpy._core._simd")
else:
    import numpy._core._umath_tests as u, numpy._core._simd as s
targets = {k: v and v.__name__ for k, v in s.targets.items()}
assert all(getattr(s, k) is v for k, v in s.targets.items())
constants = {k: sorted(n for n in vars(v) if n.startswith("simd")) for k, v in s.targets.items() if v}
print(json.dumps([u.test_dispatch(), targets, constants]))
"""


@pytest.mark.parametrize("variables", [
    {}, {"NPY_DISABLE_CPU_FEATURES": "X86_V3"}, {"NPY_DISABLE_CPU_FEATURES": "X86_V4"},
    {"NPY_ENABLE_CPU_FEATURES": "X86_V3"},
], ids=str)
def test_targets(variables):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("NPY_")} | variables

    def run(*args, **more):
        return json.loads(subprocess.run([sys.executable, "-W", "ignore", "-c", PROGRAM, *args], env=env | more,
                                         capture_output=True, check=True).stdout)

    want = run()
    assert run(os.path.dirname(__file__), PYTHONPATH=str(package().parent)) == want
    assert want[0]["all"][-1] == "func"


def test_simd():
    s = compiled("numpy._core._simd")
    # What makes NumPy's tests skip a target.
    assert all(not m.simd for m in s.targets.values() if m)
    n = np()
    s.clear_floatstatus()
    assert s.get_floatstatus() == 0
    # The flags of each kind: NPY_FPE_DIVIDEBYZERO and so on.
    selftest_flags = {1: lambda: n.array([1.0]) / n.array([0.0]), 2: lambda: n.array([1e300]) * 1e300,
                      8: lambda: n.array([float("inf")]) * 0.0}
    for flag, work in selftest_flags.items():
        work()
        # A ufunc looks at the flags and clears them.
        assert s.get_floatstatus() in (0, flag)
        s.clear_floatstatus()
        assert s.get_floatstatus() == 0


# ----------------------------------------------------------------------------------------
# ufuncs

A = T + "u.a, u.b = np.arange(12.0).reshape(3, 4), np.arange(12).reshape(3, 4)[::-1] % 5;;a, b = u.a, u.b;;"


@lines(r"""
[(n, f.nin, f.nout, f.types, f.signature, f.identity) for n, f in sorted(vars(u).items()) if type(f).__name__ == "ufunc"]
[(n, f.__name__, repr(f), f.__doc__) for n, f in sorted(vars(u).items()) if type(f).__name__ == "ufunc"]
[(n, f.__doc__) for n, f in sorted(vars(u).items()) if type(f).__name__ == "builtin_function_or_method"]
u.always_error(a, a)
u.always_error_unary(a)
u.always_error_gufunc(a, a[:, 0])
u.always_error(a[:0], a[:0]).shape
u.always_error("a", 1)
u.inner1d(a, a), u.inner1d(b, b), u.inner1d(a, b)
u.inner1d(a, a[0]), u.inner1d(a[:, ::-1], a[::2][:1])
u.inner1d(a, a[:, :3])
u.inner1d(a.T, a.T, axis=0)
u.inner1d(a, a, axes=[(0,), (0,)]), u.inner1d(a, a, keepdims=True)
u.inner1d(a[:, :0], a[:, :0]), u.inner1d(b[:, :0], b[:, :0])
u.inner1d(np.array([2**62, 3]), np.array([4, 5]))
u.inner1d(a + 1j, a)
u.inner1d(a, a, out=np.zeros(3, "f4"))
u.inner1d(a, a, out=np.zeros(3, "f4"), casting="unsafe")
u.inner1d(1.0, 2.0)
u.inner1d_no_doc(a, a)
u.innerwt(a, a, a), u.innerwt(b, b, a), u.innerwt(b, b, b)
u.innerwt(a, a)
u.matrix_multiply(a, a.T), u.matrix_multiply(b, b.T), u.matrix_multiply(a.astype("f4"), a.T.astype("f4"))
u.matrix_multiply(a, a)
u.matrix_multiply(a[:0], a.T), u.matrix_multiply(a[:, :0], a.T[:0]), u.matrix_multiply(b[:, :0], b.T[:0])
u.matrix_multiply(np.arange(24.0).reshape(2, 3, 4), np.arange(8.0).reshape(4, 2))
u.matrix_multiply(a, a[0])
u.matrix_multiply(a.T, a.T, axes=[(1, 0), (0, 1), (0, 1)])
u.matmul(a, a.T), u.matmul(a, a[0]), u.matmul(a[:, 0], a), u.matmul(a[0], a[1])
u.matmul(a[0], a)
u.euclidean_pdist(a), u.euclidean_pdist(a.astype("f4") * 1.1), u.euclidean_pdist(b)
u.euclidean_pdist(a)
u.euclidean_pdist(a, out=np.zeros(3))
u.euclidean_pdist(a[:0], out=np.zeros(0)), u.euclidean_pdist(a[:1], out=np.zeros(0))
u.cumsum(a), u.cumsum(b), u.cumsum(a, axis=0), u.cumsum(a[:, :0]), u.cumsum(a.astype("i1"))
u.cumsum(a, out=a), a
a = np.array([1.0, 2, 3]);;u.cross1d(a, [4.0, 5, 7], out=a), u.cross1d([4.0, 5, 7], a, a)
a = np.arange(1.0, 7).reshape(2, 3);;u.cross1d(a, a[::-1], out=a), a
a = np.arange(1.0, 10).reshape(3, 3);;u.matrix_multiply(a, [[1.0, 2, 0], [0, 1, 1], [3, 0, 1]], out=a), a
a = np.arange(1.0, 10).reshape(3, 3);;u.matrix_multiply([[1.0, 2, 0], [0, 1, 1], [3, 0, 1]], a, out=a), a
a = np.arange(1, 10).reshape(3, 3);;u.matmul(a, a[::-1], out=a), u.matmul(a, a, out=a)
u.cross1d(a[:, :3], a[:, 1:]), u.cross1d(b[:, :3], b[:, 1:]), u.cross1d(a[0, :3], b[:, :3])
u.cross1d(a, a)
u.cross1d(a[:, :1], a[:, :1])
u.conv1d_full(a, a), u.conv1d_full(a[0], a[0, :2]), u.conv1d_full(a[0, :2], a[0]), u.conv1d_full(a[0, :0], a[0])
u.conv1d_full(a[0, :0], a[0, :0])
u.conv1d_full(a[0], a[0], out=np.zeros(3))
u.conv1d_full(a[0], a[0], out=np.zeros(7))
u.conv1d_full(b, a)
u.indexed_negative(np.arange(6, dtype="i4")), u.indexed_negative(np.array([2**31 - 1, -2**31], "i4"))
u.indexed_negative(np.arange(4))
u.indexed_negative.reduce(np.arange(4, dtype="i4"))
u.inner1d.reduce(a)
u.replace_loop(1)
u.replace_loop(np.umath.add)
u.replace_loop(u.indexed_negative)
u.replace_loop()
u.restore_loop(np.umath.sqrt, 1)
u.restore_loop(np.umath.sqrt)
u.restore_loop(1, 1)
a = u.replace_loop(np.umath.sqrt);;b = np.umath.sqrt(np.arange(3.0));;u.restore_loop(np.umath.sqrt, a);;[b, np.umath.sqrt(np.arange(3.0))]
a = u.replace_loop(np.umath.sqrt);;b = np.umath.sqrt(np.arange(3.0, dtype="f4"));;u.restore_loop(np.umath.sqrt, a);;[b, repr(a)[:24]]
a = u.replace_loop(np.umath.exp);;c = u.replace_loop(np.umath.exp);;u.restore_loop(np.umath.exp, c);;b = np.umath.exp(np.arange(3.0));;u.restore_loop(np.umath.exp, a);;[b, np.umath.exp(np.zeros(3))]

a = np.arange(6, dtype="i4");;u.indexed_negative.at(a, [1, 3, 3, 5]);;a
a = np.arange(6, dtype="i4");;u.indexed_negative.at(a, (slice(None),));;a
a = np.arange(6, dtype="i4").reshape(2, 3);;u.indexed_negative.at(a, ([0, 1], [1, 1]));;a
a = np.arange(12, dtype="i4");;u.indexed_negative.at(a[::2], [1, -1, 3]);;a
a = np.arange(6, dtype=">i4");;u.indexed_negative.at(a, [1, 3, 3, 5]);;a
a = np.arange(6, dtype="i4");;u.indexed_negative.at(a, [1, 6]);;a
""")
def test_ufuncs(line, late):
    same_line(A + line, late)


F = "import numpy._core._struct_ufunc_tests as s, numpy._core._operand_flag_tests as o;;"
F += "d = [(n, 'u8') for n in ('f0', 'f1', 'f2')];;a = np.array([(1, 2, 3), (4, 5, 2**64 - 1)], d);;"


@lines(r"""
s.add_triplet(a, a)
s.add_triplet(a[:0], a[:0])
s.add_triplet(a[::-1], a[0])
s.add_triplet(a, np.zeros(2, [(n, "u8") for n in "abc"]))
s.add_triplet(a, np.zeros(2, "u8,u8"))
s.add_triplet(a, 1)
s.add_triplet(a, a, out=np.zeros(2, "V24"))
s.add_triplet(a, a, out=np.zeros(2, "V24"), casting="unsafe")
s.add_triplet(a, a.astype([(n, ">u8") for n in ("f0", "f1", "f2")]))
s.add_triplet.nin, s.add_triplet.nout, s.add_triplet.types, s.add_triplet.__doc__, s.add_triplet.identity
s.add_triplet.reduce(a)
s.register_fail.__doc__
s.register_fail(1)
o.inplace_add.nin, o.inplace_add.nout, o.inplace_add.types, o.inplace_add.__doc__
a = np.arange(3);;b = o.inplace_add(a, 5);;(a, b)
a = np.array(3);;b = o.inplace_add(a, 5);;(a, b)
a = np.arange(3);;b = o.inplace_add(a, a);;(a, b)
a = np.zeros(1, "l");;b = o.inplace_add(a, np.arange(5));;(a, b)
a = np.zeros((2, 3), "l");;b = o.inplace_add(a, np.arange(3));;(a, b)
a = np.arange(3);;b = o.inplace_add(a[::-1], [1, 2, 3]);;(a, b)
a = np.arange(3);;a.flags.writeable = False;;o.inplace_add(a, 5)
o.inplace_add(np.arange(3.0), 5)
o.inplace_add(np.arange(3, dtype="i4"), 5)
a = [1, 2];;b = o.inplace_add(a, 5);;(a, b)
""")
def test_ufuncs_with_flags_and_structures(line, late):
    same_line(F + line, late)


def test_register_fail():
    s = compiled("numpy._core._struct_ufunc_tests")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="^loop already registered$"):
            s.register_fail()


def test_inner1d_random():
    """Shapes, strides and numbers at random."""
    rng = random.Random(5)
    cases = []
    for _ in range(300):
        n = rng.randint(0, 6)
        outer = tuple(rng.randint(1, 3) for _ in range(rng.randint(0, 2)))
        cases.append((n, outer, rng.choice("fdlih"), rng.choice([1, -1, 2]), rng.randint(0, 1 << 30)))

    source = """
def run(np, cases):
    import random
    import numpy._core._umath_tests as u
    out = []
    for n, outer, kind, step, seed in cases:
        rng = random.Random(seed)
        shape = outer + (2 * n,)
        size = 1
        for s in shape:
            size *= s
        a, b, w = (np.array([rng.randint(-99, 99) for _ in range(size)], kind).reshape(shape)[..., ::step] for _ in "abw")
        for r in (u.inner1d(a, b), u.innerwt(a, b, w), u.cumsum(a), u.matmul(a, b.swapaxes(-1, -2) if outer else b), u.conv1d_full(a, b) if n else a):
            r = np.array(r)
            out.append((r.dtype.char, r.shape, r.tobytes()))
    return out
"""
    scope = {}
    exec(source, scope)
    want = real(f"[exec({source!r}, scope := {{}}), scope['run'](np, {cases!r})][1]")
    assert scope["run"](np(), cases) == want
