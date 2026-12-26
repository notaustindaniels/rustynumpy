"""The dtypes of `numpy._core._rational_tests` and `_get_sfloat_dtype()`, which use the interfaces
for dtypes that do not belong to NumPy."""

import random
import subprocess
import sys

import pytest
from conftest import compiled, lines, np, real, same_line

R = """import numpy._core._rational_tests as m, operator, pickle, copy
R, R2 = m.rational, m.rational2;;D, D2 = np.dtype(R), np.dtype(R2);;M, L = 2**31 - 1, -2**31
a = np.array([R(1, 2), R(3), R(-5, 3)], R);;b = np.array([R2(1, 2), R2(3), R2(-5, 3)], R2)
class Seven:
    def __index__(self): return 7
class Same:
    def __eq__(self, other): return True;;"""


def setup_rational(line):
    """`R` with every statement on a line of its own."""
    return R.replace("\n", ";;", 4).replace(";;class", "\nclass") + line


# ----------------------------------------------------------------------------------------
# elements


@lines(r"""
repr([R(), R(1), R(1, 2), R(2, 4), R(-2, -4), R(1, -2), R(0, -5), R(True), R(True, False + 2)])
R(1, 0)
R(0, 0)
R(1, 2, 3)
R(a=1)
R(1, a=1)
R(1.0)
R(1.5)
R(np.nan)
R("1")
repr([R(b"1/2"), R(b" 3/ 4  "), R(b"+3"), R(b"-6/4"), R(b"3\0 7"), R(b"\t5")])
R(b"3/4x")
R(b"")
R(b"x")
R(b"3 /4")
R(b"3/-4")
R(b"3/0")
R(b"1/2", 3)
R(None)
R(1, None)
R(1, 2.0)
R(1, R(2))
repr([R(R(1, 2)), R2(R(1, 2)), R(R2(1, 2))])
type(R2(R(1, 2))), type(R(R2(1, 2))), type(R2(1) + R2(1)), type(-R2(1)), type(+R2(1)), type(abs(R2(1)))
R(2**40)
R(2**70)
repr(R(L, 1))
repr(R(1, L))
repr(R(L, L))
repr(R(-2**63, 2**62))
repr(R(2**40, 2**39))
repr(R(Seven()))
repr([R(1, 2) + 1, 1 + R(1, 2), 1 - R(1, 2), 2 * R(1, 2), 1 / R(1, 2), 1 // R(2, 3), 1 % R(2, 3)])
R(1, 2) + 1.5
1.5 + R(1, 2)
R(1, 2) + 2**70
R(1, 2) + 2**40
repr([R(1) == 2**70, R(1) == "a", R(1) != "a", R(1) == 1.0, R(1) == 1.5, R(1) == 1, R(1) < 2, R(1) >= 2, 1 < R(2)])
R(1) < "a"
R(1) < 1.5
repr([R(1, 2) - R(1, 3), R(1, 2) * R(2, 3), R(1, 2) / R(1, 3), R(7, 2) // R(2, 3), R(-7, 2) % R(2, 3), R(-7, 2) // 2])
R(1) / 0
R(1) % 0
R(1) // 0
-R(L)
repr(abs(R(L)))
repr(abs(R(L, 3)))
R(M) + 1
R(M) * R(M)
R(1, 65536) * R(1, 32768)
R(1, 65536) * R(1, 65536)
R(1, M) - R(1, M - 1)
int(R(-7, 2)), float(R(1, 3)), bool(R(0)), bool(R(1, 9)), int(R(7, 2))
operator.index(R(1))
[hash(R(1)), hash(R(1, 2)), hash(R(0)), hash(R(L, 3)), hash(R(M, M - 1))]
[hash(R(n, d)) for n in range(-9, 9) for d in range(1, 4)]
str(R(1, 2)), repr(R2(1, 2)), str(R(-3)), repr(R(-3)), format(R(1, 2))
R(1, 2).n, R(1, 2).d, type(R(1).n)
R.n.__doc__, R.d.__doc__, R.n.__name__
setattr(R(1), "n", 2)
R(1).x
setattr(R(1), "x", 2)
type("S", (R,), {})
type("S", (R2,), {})
setattr(R, "x", 1)
R.__itemsize__, R2.__itemsize__, R.__dictoffset__, R.__flags__ & 1 << 10, R2.__flags__ & 1 << 10
repr(sorted([R(3), R(1, 2), R(2)]))
repr([R(1) == Same(), Same() == R(1), R(1, 2) == R2(1, 2), R(1, 2) != R2(1, 3)])
round(R(1))
repr([R(7, 2).__rsub__(1), R(1).__add__(1.5), R(1).__add__("a")])
[c.__name__ for c in R.__mro__], [c.__name__ for c in R2.__mro__]
[n for n in sorted(vars(R)) if n not in ("__weakref__", "__module__")]
sorted(set(vars(R2)) - {"__module__"})
R.__module__, R.__name__, R.__qualname__, R2.__module__, R2.__name__, R.__doc__, R2.__doc__

repr(R(1) ** 2)
repr(divmod(R(1), 2))
""")
def test_scalars(line, late):
    same_line(setup_rational(line), late)


def test_scalars_of_ints_that_do_not_fit():
    """Three conversions return a value and an error in NumPy, which Python calls a SystemError."""
    m = compiled("numpy._core._rational_tests")
    for make in (
        lambda: m.rational(1) < 2**40,
        lambda: m.rational(b"99999999999"),
        lambda: np().array([2**40], m.rational),
    ):
        with pytest.raises(OverflowError):
            make()


def test_random_arithmetic():
    source = """
def arithmetic(cases):
    import numpy._core._rational_tests as m
    import operator as o

    def text(f):
        try:
            return repr(f())
        except Exception as e:
            return type(e).__name__, str(e)

    out = []
    for (n, d, k, l) in cases:
        x, y = m.rational(n, d), m.rational(k, l)
        for f in (o.add, o.sub, o.mul, o.truediv, o.floordiv, o.mod, o.lt, o.le, o.eq, o.ne, o.gt, o.ge):
            out.append(text(lambda: f(x, y)))
        for f in (o.neg, abs, int, float, hash):
            out.append(text(lambda: f(x)))
    return out
"""
    rng = random.Random(3)
    cases = []
    for i in range(1500):
        top = 9 if i % 2 else 2**31 - 1
        n, d, k, l = (rng.randint(-top, top) for _ in range(4))
        cases.append((n, d or 1, k, l or 1))
    scope = {}
    exec(source, scope)
    compiled("numpy._core._rational_tests")
    want = real(f"[exec({source!r}, scope := {{}}), scope['arithmetic']({cases!r})][1]")
    assert scope["arithmetic"](cases) == want


# ----------------------------------------------------------------------------------------
# the dtypes


@lines(r"""
str(D), repr(D), str(D2), repr(D2)
type(D).__name__, type(D2).__name__, type(D).__module__, type(D2).__module__
[(d.num >= 256, d.kind, d.char, d.str, d.name, d.itemsize, d.alignment, d.byteorder) for d in (D, D2)]
[(d.hasobject, d.flags, d.isbuiltin, d.isnative, d.fields, d.names, d.shape) for d in (D, D2)]
[(type(d)._legacy, type(d)._parametric, type(d)._is_numeric, type(d)._abstract) for d in (D, D2)]
type(D).type is R, type(D2).type is R2, m.Rational2DType is type(D2), R.dtype is D, R2.dtype is D2
type(D)(), type(D2)()
type(D2)(1)
D == D2, D == np.dtype(R), hash(D) == hash(np.dtype(R)), D == "i4"
[c.__name__ for c in type(D2).__mro__], type(D2).__doc__
D.newbyteorder() == D, D.newbyteorder("S").byteorder, D.newbyteorder("S").str
np.dtype((R, (2,))).shape, np.dtype([("a", R)]).itemsize
np.dtype("rational")
np.dtype("numpy._core._rational_tests.rational")
[np.can_cast(D, t, "unsafe") for t in "? b h i l B H I L e f d F D S U O M m".split()]
[np.can_cast(D, t, "safe") for t in "? b h i l B H I L e f d F D S U O M m".split()]
[np.can_cast(t, D, "unsafe") for t in "? b h i l B H I L e f d F D S U O M m".split()]
[np.can_cast(t, D, "safe") for t in "? b h i l B H I L e f d F D S U O M m".split()]
[np.can_cast(t, D2, "safe") for t in "? b h i l B H I L e f d F D S U O M m".split()]
np.can_cast(D, "V8"), np.can_cast(D, "V7"), np.can_cast("V8", D), np.can_cast(D, "V8", "no"), np.can_cast(D, D2, "unsafe")
[np.can_cast(D, "O"), np.can_cast("O", D), np.can_cast("O", D, "unsafe"), np.can_cast(D, "V")]
[np.can_cast(D, D.newbyteorder("S"), c) for c in ("no", "equiv", "safe", "same_kind", "unsafe")]
np.promote_types(R2, "u1") == D2, np.promote_types(R2, "?") == D2, np.promote_types("l", R2) == D2
np.promote_types(R2, "f8")
np.promote_types("f8", R2)
np.promote_types("f8", R)
np.promote_types("f4", R)
np.promote_types("u1", R)
np.promote_types("i1", R) == D, np.promote_types(R, "?") == D, np.promote_types(R, "l") == D
np.promote_types(R, "c16")
np.promote_types("O", R), np.promote_types(R2, "O")
np.promote_types("V8", R)
np.promote_types("m8", R2)
np.promote_types("S1", R2)
np.promote_types(R, R2)
np.promote_types(R2, R)
""")
def test_dtype(line, late):
    same_line(setup_rational(line), late)


@lines(r"""
a
b
repr(a.tolist()), repr(b.tolist())
np.zeros(2, R)
np.array([None], R)
np.array([True, 2, R(1, 2)], R)
np.array([(R(1, 2),)], [("a", R)])
np.array([1, 2], R).tobytes()
a.fill(3)
a.fill(1.5)
a[1] = 7
a[1] = "x"
a[1:] = R(1, 9)
a.view("i4")
a.byteswap()
a.astype(D.newbyteorder("S"))
a.astype(D.newbyteorder("S")).astype(R)
a.astype(D.newbyteorder("S")).astype("i2")
repr(a.astype(D.newbyteorder("S")).tolist())
np.arange(3).astype(D.newbyteorder("S"))
[a.astype(t).tolist() for t in "? b h i l f d".split()]
[b.astype(t).tolist() for t in "? b h i l f d".split()]
[np.array([0, 1, 3], t).astype(R) for t in "? b h i l".split()]
[np.array([0, 1, 3], t).astype(R2) for t in "? b h i l".split()]
[np.array([1, 2, 3, -4], ">" + t).astype(R) for t in ("i2", "i4", "i8")]
[a.astype(">" + t) for t in ("i2", "i4", "i8", "f4", "f8")]
np.array([R(300)], R).astype("i1")
np.array([R(40000)], R).astype("i2")
np.array([R(-128), R(127)], R).astype("i1"), np.array([R(-32768)], R).astype("i2")
np.array([2**40]).astype(R)
a.astype("f2")
a.astype("u1")
a.astype("c8")
a.astype("S5")
a.astype("U5")
repr(a.astype(object).tolist())
a.astype("V8")
a.astype("V4")
a.astype(R2)
b.astype(R)
np.array([1], "u1").astype(R)
np.array([1.0]).astype(R)
np.zeros(3, "V8").astype(R)
np.zeros(3, "V8").astype(R2)
a.astype("V")
np.zeros(3, [("a", R)]).byteswap()
a.astype([("a", "i4"), ("b", "i8")])
a.astype([("a", R)])
np.zeros(2, [("a", "i4")]).astype(R)
np.zeros(2, [("a", "f8")]).astype(R)
np.zeros(2, [("a", R, (2,))]).astype([("a", "i4", (2,))])
np.dtype([("a", "i1"), ("b", R)], align=True).itemsize
np.zeros(3, "V7").astype(R)
np.zeros(3, "S8").astype(R)
np.array([1, None], object).astype(R)
np.array([1, R(1, 2)], object).astype(R)
np.array([1.0, 2.0], object).astype(R)
np.array([1.5], object).astype(R)
a.astype("i4", casting="safe")
a.astype("f8", casting="safe")
a.copy(order="F"), a[::-1].copy(), a.reshape(3, 1).T
bool(a[:1]), bool(np.zeros(1, R))

a[1] = R2(1, 9)
np.array(["a"], R)
np.array([1.5], R)
np.array([1.0], R)
np.full(2, 5, R)
np.array(R(1, 2))
np.asarray([[R(1, 2)] * 2] * 2)
np.array([1, R(1, 2)])
np.array([1.5, R(1, 2)])
np.array([R(1), R2(1)])
np.array([R2(1), R(1)])
np.array([R2(1)])
np.array(a[0])
[np.can_cast(np.umath._get_sfloat_dtype()(), D), np.can_cast(D, np.umath._get_sfloat_dtype()())]
np.zeros(2, np.umath._get_sfloat_dtype()()).astype(D)
a.astype(np.umath._get_sfloat_dtype()())
a[:] = np.zeros(3, np.umath._get_sfloat_dtype()())
x = np.array([None, 1, 2.5], "O");;a[::-1] = x
x = np.array([None, 1, 2.5], "O");;a[:] = x[::-1]
x = np.array([None, 1, 2.5], "O");;a[::-1] = x[::-1]
np.umath.subtract(a, a, out=np.zeros(3), where=np.array([True, False, True]))
z = np.array([3, -1, -3, -1, 1, 1], "i4").view(D);;(z.astype("d"), z.astype("f"), z.astype("D"), z.astype("?"))
np.array([0, -1], "i4").view(D).astype("d")
a[0] + a
a * R(1, 2)
R(1, 2) + a

# late: needs F-object
np.umath.add.reduce(np.array([[1.5, 2], [3, 4]]), axis=0, dtype=object, out=np.zeros(2, D))
np.umath.add.reduce(np.array([1.5, 2]), axis=0, dtype=object, out=np.zeros((), D))

np.array([(R(1, 2), 3)], [("a", R), ("b", "i4")])[0].item()
[type(x).__name__ for x in (a[0], b[0], *a.tolist(), *b.tolist(), a.item(0))]

a[a == a] = 4
a[a[0] == a] = R(1, 3)
np.umath.add.at(np.zeros((), np.umath._get_sfloat_dtype()()), [0], 1.0)
np.umath.logical_or.at(np.zeros(2, np.umath._get_sfloat_dtype()()), [0], np.zeros(1, np.umath._get_sfloat_dtype()()))
np.umath.logical_or.at(np.zeros(2, np.umath._get_sfloat_dtype()()), [5], np.zeros(1, np.umath._get_sfloat_dtype()()))
np.umath.minimum.at(np.array([R2(1), R2(2)]), [0], 1.5)

# late: needs Y6
np.array([3, 1, 2, 3, 1], R).argmax(), np.array([3, 1, 2, 3, 1], R).argmin()
a.argmax(out=np.array(0))
a.argmax(), a.argmin(), b.argmax(), b.argmin(), a[:0].tobytes()
np.concatenate([a, np.arange(2.0)])
np.concatenate([a, b])
np.concatenate([a, a]), np.concatenate([a, np.arange(2)])
np.where([True, False, True], a, a)
np.putmask(a, a == a, b[:0])
a.choose([a, a, a])
a.take([0, 0, 2]), a.repeat(2), a.compress([1, 0, 1])
np.count_nonzero(a)
np.array([0, 1, 0, R(1, 2)], R).nonzero()
a.nonzero()
""")
def test_arrays(line, late):
    same_line(setup_rational(line), late)


@lines(r"""
(a.sort(), a)[1]
(b.sort(), b)[1]
(a.sort(kind="heapsort"), a)[1]
(a.sort(stable=True), a)[1]
(a.sort(descending=True), a)[1]
a.argsort(), b.argsort(), a.argsort(kind="heapsort"), a.argsort(stable=True)
(a.partition(1), a)[1]
a.argpartition(1)
np.array([-2, 1, 3], R).searchsorted(a)
np.arange(3, dtype=R), np.arange(3, dtype=R2)
np.arange(5000, dtype=R)
np.arange(0, dtype=R)
np.arange(1, dtype=R)
np.arange(2, dtype=R)
np.arange(0, 2**32, 2**30, dtype=R)

# late: needs Y6
np.lexsort((a, a))

np.arange(1.5, 4, dtype=R)
np.arange(1, 4, 1.5, dtype=R)
np.arange(np.float64(1.5), 4, dtype=R)
np.arange("a", 4, dtype=R)
np.arange(1, 2, R(1, 3))
np.arange(R(1, 2), R(3), R(1, 2))
np.arange(R(1, 2), R(3))
""")
def test_order_and_ranges(line, late):
    same_line(setup_rational(line), late)


@lines(r"""
a + a
b + b
a + b
b + a
a + 1
b + 1
a + 1.5
b + 1.5
a - a, a * a, a / a, a // a, a % a, b / b, b % b
-a, abs(a), -b, abs(b)
a < a[::-1], a <= a, a > a[::-1], a >= a, a == a, a != a[::-1]
b < b[::-1], b <= b, b > b[::-1], b >= b, b == b, b != b[::-1]
a == b
a == 1
a == 1.5
a == "x"
a / 0
a // np.zeros(3, R)
a % 0
np.array([R(M)], R) + 1
np.array([R(M)], R) * 2
np.array([1, 2, M, 3], R) + 1
np.array([R(L)], R) - 1
abs(np.array([L], R))
-np.array([L], R)
a & a
a << 1
np.arange(12, dtype=R).reshape(3, 4) + np.arange(4, dtype=R)
np.arange(12, dtype=R).reshape(3, 4)[::2, ::-1] * np.arange(8, dtype=R)[::2]
np.array([R(1, 2), R(1, 3)], D.newbyteorder("S")) + a[:2]
np.zeros(3, R).__iadd__(a)
np.zeros(3).__iadd__(a)
np.zeros(3, "i4").__iadd__(a)
""")
def test_operators(line, late):
    same_line(setup_rational(line), late)


@lines(r"""
[(n, f.nin, f.nout, f.types, f.signature, f.identity, f.__name__) for n, f in sorted(vars(m).items()) if type(f).__name__ == "ufunc"]
[(n, f.__doc__) for n, f in sorted(vars(m).items()) if type(f).__name__ == "ufunc"]
m.matrix_multiply(a.reshape(1, 3), a.reshape(3, 1)), m.matrix_multiply(a.reshape(3, 1), a.reshape(1, 3))
m.matrix_multiply(np.arange(6).reshape(2, 3).astype(R), np.arange(6)[::-1].reshape(3, 2).astype(R))
m.matrix_multiply(b.reshape(1, 3), b.reshape(3, 1))
m.matrix_multiply(a, a)
m.matrix_multiply(a.reshape(1, 3)[:, :0], a.reshape(3, 1)[:0])
m.test_add(np.arange(3), np.arange(3))
m.test_add(1, 2)
m.test_add(1.5, 2)
m.test_add(np.array([2**40]), 1)
i = np.array([1, 2]);;c = m.test_add(i, i.astype("u2"), out=np.zeros(2, R));;[c, m.test_add(i, i.astype("u2"))]
m.test_add_rationals(a, a)
m.test_add_rationals(b, b)
m.test_add_rationals(1, 2)
m.numerator(a), m.denominator(a)
m.numerator(b)
m.numerator(5)
m.gcd(12, [18, 5, 0]), m.lcm(4, [6, 0, -3])
m.gcd(12.0, 3)
m.gcd(-2**63, [2, 3, 0, -2**63, -1]), m.gcd(-1, -2**63)
m.lcm(-2**63, [-1, 3]), m.lcm(2**62, [3, 5]), m.lcm(3037000500, 3037000501), m.lcm(0, 0)
m.gcd.reduce([12, 18]), m.gcd.reduce([], dtype=int), m.lcm.accumulate([2, 3, 4])
m.gcd(np.array([12], "i4"), np.array([18], "u1")).dtype
np.umath.minimum(a, a[::-1]), np.umath.maximum(a, a[::-1])
np.umath.floor(a), np.umath.ceil(a), np.umath.trunc(a), np.umath.rint(a), np.umath.square(a), np.umath.reciprocal(a), np.umath.sign(a)
[getattr(np.umath, f)(b) for f in ("floor", "ceil", "trunc", "rint", "square", "reciprocal", "sign", "negative", "absolute")]
np.umath.rint(np.array([R(1, 2), R(3, 2), R(-1, 2), R(5, 2), R(-7, 3)], R))
np.umath.reciprocal(np.array([0], R))
np.umath.reciprocal(np.array([L], R))
np.umath.square(np.array([M], R))
np.umath.isnan(a)
np.umath.sqrt(a)
np.umath.power(a, 2)
np.umath.divmod(a, a)
np.umath.add.reduce(a), np.umath.multiply.accumulate(a), np.umath.maximum.reduce(a)
np.umath.add(a, a, out=np.zeros(3))
np.umath.add(a, a, out=np.zeros(3, "i4"))
np.umath.add(a, a, dtype=R), np.umath.add(np.arange(3), 1, dtype=R)
np.umath.add(a, b)
np.umath.logical_and(a, a)
a.conjugate() is a
b.conjugate() is b
np.zeros(1000, R).sum(), np.arange(5000, dtype=R).sum()
a.sum(), a.prod(), a.min(), a.max(), a.cumsum()
np.array([12, 18], ">i8").astype(R)

# late: needs Y6
a.dot(a), b.dot(b)
np.dot(a, a[::-1]), np.dot(a[::2], a[1:]), np.dot(a, np.arange(3)), np.dot(np.arange(3.0), a)
np.dot(np.arange(6).reshape(2, 3).astype(R), a), np.dot(a, np.arange(6).reshape(3, 2).astype(R))
np.dot(np.arange(6).reshape(2, 3).astype(R), np.arange(12).reshape(2, 3, 2).astype(R))
np.dot(a[:0], a[:0]), np.dot(np.zeros((2, 0), R), np.zeros((0, 3), R))
np.dot(np.zeros((0, 2), R), np.zeros((2, 3), R))
np.dot(a, a[:2])
np.dot(a, b)
np.dot(np.array(2, R), a), np.dot(a, 2)
np.dot(a, a, out=np.zeros((), R))
np.dot(a, a, out=np.zeros(()))
np.dot(np.array([1 << 20], R), np.array([1 << 20], R))
np.dot(np.array([[1 << 20], [1]], R), np.array([1 << 20], R))
np.inner(a, a), np.inner(np.arange(6).reshape(2, 3).astype(R), np.arange(12).reshape(4, 3).astype(R))
np.vdot(a, a), np.vdot(np.arange(6).reshape(2, 3).astype(R), np.arange(6).reshape(3, 2).astype(R))
np.vdot(np.array([1 << 20], R), np.array([1 << 20], R))
np.correlate(np.arange(7).astype(R), a), np.correlate(np.arange(7).astype(R), a, "full"), np.convolve(a, np.arange(7).astype(R), "same")
np.correlate(np.full(3, 1 << 20, R), np.full(2, 1 << 20, R))
a @ a
np.vecdot(a, a)

np.umath.add.reduce(b), np.umath.multiply.accumulate(b), np.umath.maximum.reduce(b)

# late: needs F-object
np.umath.less(a, a, dtype=object)

# late: needs Y6
a.mean()
""")
def test_rational_ufuncs(line, late):
    same_line(setup_rational(line), late)


# ----------------------------------------------------------------------------------------
# scaled floats

F = """nan = float("nan");;SF = np.umath._get_sfloat_dtype();;"""
F += "a = np.array([3.0, 1.0, nan, 2.0, 1.0]).view(SF(1.0));;b = a.view(SF(-2.0));;c = np.array([3.0, 1.0, 2.0]).view(SF(0.5));;"


@lines(r"""
repr(SF()), str(SF()), repr(SF(2)), str(SF(-0.5)), repr(SF(1e300)), repr(SF(nan)), repr(SF(scaling=3))
SF("a")
SF(1.0, 2.0)
SF(a=1)
SF() is SF(1.0), SF(2.0) is SF(2.0), SF(1.0) == SF(1.0), SF(2.0) == SF(1.0), SF(1.0) == "d"
[(d.kind, d.char, d.str, d.name, d.itemsize, d.alignment, d.byteorder, d.num, d.type) for d in (SF(), SF(2.0))]
[(d.hasobject, d.flags, d.isbuiltin, d.isnative, d.fields, d.names, d.shape) for d in (SF(), SF(2.0))]
SF._legacy, SF._parametric, SF._is_numeric, SF._abstract, SF.type
SF.__module__, SF.__name__, SF.__qualname__, SF.__doc__, [c.__name__ for c in SF.__mro__]
SF.scaled_by.__doc__, SF.get_scaling.__doc__, SF.__reduce__.__doc__
sorted(set(vars(SF)) - {"__module__"})
SF(1.0).scaled_by(2.0).get_scaling(), SF(3.0).scaled_by(2.0).get_scaling()
SF(1.0).scaled_by(2)
SF(1.0).scaled_by()
SF(1.0).get_scaling(1)
SF(3.0).__reduce__()[1], SF(3.0).__reduce__()[0] is SF
np.dtype(SF) == SF(), np.dtype(SF(3.0)).get_scaling()
np.umath._get_sfloat_dtype(1)
np.umath._get_sfloat_dtype.__doc__, np.umath._get_sfloat_dtype.__name__, np.umath._get_sfloat_dtype() is SF
np.array([1.0, 2.0], SF).view("d"), np.array([1.0, 2.0], SF(4.0)).view("d")
b.item(1)
np.zeros(3, SF).view("d"), np.zeros(3, SF).dtype.get_scaling()
a.fill(3.0)
[np.can_cast(SF(1.0), SF(s), l) for s in (1.0, -1.0, 2.0) for l in ("no", "equiv", "safe", "same_kind", "unsafe")]
[np.can_cast(SF(1.0), t, l) for t in ("d", "f", "?", "O", "l") for l in ("no", "safe", "same_kind", "unsafe")]
[np.can_cast(SF(2.0), t, l) for t in ("d", "f", "?", "O", "l") for l in ("no", "safe", "same_kind", "unsafe")]
[np.can_cast(t, SF(1.0), l) for t in ("d", "f", "?", "O", "l", "S") for l in ("no", "safe", "same_kind", "unsafe")]
[np.can_cast(t, SF(2.0), l) for t in ("d", "f", "?", "O", "l", "S") for l in ("no", "safe", "same_kind", "unsafe")]
np.promote_types(SF(1.0), SF(2.0)).get_scaling(), np.promote_types(SF(2.0), SF(-3.0)).get_scaling()
np.promote_types(SF(2.0), "d").get_scaling(), np.promote_types("d", SF(2.0)).get_scaling()
np.promote_types(SF(1.0), "f4")
np.promote_types("O", SF(1.0))
np.promote_types("?", SF(1.0))
a.astype(SF(2.0)).view("d"), b.astype(SF(1.0)).view("d")
a.astype("d"), b.astype("d"), b.astype("?"), a.astype(">f8"), b[::2].astype("d")
np.array([1.5, 2.0], ">f8").astype(SF(0.5)).view("d")
np.array([1.5, 2.0]).astype(SF(0.0))
np.array([1.5, 2.0]).astype(SF(nan))
a.astype("f4")
a.astype("S5")
a.astype("l")
a.astype("V8")
a.astype("V")
c.byteswap()
c.astype([("a", SF(1.0))]).view("d")
c.astype([("a", "i4"), ("b", "i8")])
np.zeros(2, [("a", SF(1.0))]).astype(SF(3.0)).view("d")
np.dtype([("a", "i1"), ("b", SF(1.0))], align=True).itemsize
SF(1.0) == "d", np.dtype("d") == SF(1.0), SF(2.0) == "d", SF(1.0) != "f", SF(1.0) == "l", SF(1.0) == ">f8", np.dtype(">f8") == SF(1.0)
[np.can_cast(">f8", SF(s), l) for s in (1.0, -1.0, 2.0) for l in ("no", "equiv", "safe", "same_kind")]
[np.can_cast(SF(s), ">f8", l) for s in (1.0, -1.0, 2.0) for l in ("no", "equiv", "safe", "same_kind")]
np.promote_types(SF(1.0), "V8")
np.arange(3, dtype=SF(1.0))
b.astype(object)
np.array([1.5, 2.0], object).astype(SF(2.0)).view("d")
np.array(["a"]).astype(SF)
np.array([1.0, 2.0], "f4").astype(SF)
a.astype(SF(2.0), casting="safe")
a.astype(SF(2.0), casting="same_kind").view("d")
np.arange(3.0, dtype=SF(1.0))

np.arange(3, dtype=SF)
np.array([1.5, 2], object).astype(SF(2.0)).view("d")
c.fill(3)
np.array([1.5, 2.0], SF(0.0)).view("d")
np.array([1.0, 2], SF)
np.array(["a"], SF)
np.array([1], SF)

a.tolist(), b.tolist(), b[0], type(b[0])

# late: needs F-object
np.can_cast("d", SF), np.can_cast(SF, "d"), np.can_cast(SF(2.0), SF)

# late: needs Y6
np.concatenate([a, a], dtype=SF(3.0)).view("d")
np.concatenate([a, b]).dtype.get_scaling(), np.concatenate([c, b]).view("d")
""")
def test_scaled_float(line, late):
    same_line(F + line, late)


@lines(r"""
(a.sort(), a.view("d"))[1], (b.sort(), b.view("d"))[1]
a.argsort(), a.argsort(stable=True), a.argsort(kind="heapsort")
(a.sort(stable=True), a.view("d"))[1], (b.sort(kind="heapsort"), b.view("d"))[1]
a.sort(descending=True)
a.argsort(descending=True)
a.sort(descending=True, stable=True)
a.partition(2)
a.argpartition(2)
a[:1].searchsorted(a)
np.zeros(3, dtype=[("a", SF(1.0)), ("b", "i4")]).sort()
np.zeros(3, dtype=[("a", SF(1.0)), ("b", "i4")]).argsort()
np.zeros(3, SF).sort()

# late: needs Y6
np.lexsort((a, a))
""")
def test_scaled_float_order(line, late):
    same_line(F + line, late)


@lines(r"""
(a * b).view("d"), (a * b).dtype.get_scaling()
(a * np.arange(5.0)).view("d"), (np.arange(5.0) * b).dtype.get_scaling()
a * 2.0
2.0 * b
(a + b).view("d"), (a + b).dtype.get_scaling(), (b + a).dtype.get_scaling()
(a[:3] + c).view("d"), (c + b[:3]).view("d")
c.__iadd__(b[:3]).view("d")
c.__imul__(c).view("d")
np.zeros(3, SF(0.0)).__iadd__(c)
c + 1.0
c - c
c / c
c == c, c != c, c == 1, c == "a"
c < 1.0
c.view(SF(nan)) == c
c < c
-c
(np.zeros((2, 3), SF(2.0)) + c).view("d")

(np.ones(40000).view(SF(2.0)) + np.ones(40000).view(SF(3.0))).view("d")
c * np.ones(3, "i4")
c + np.ones(3)
a * np.ones(5, "f4")
""")
def test_scaled_float_operators(line, late):
    same_line(F + line, late)


@lines(r"""
np.umath.multiply(a, b).view("d"), np.umath.multiply(a, np.arange(5.0)).dtype.get_scaling()
np.umath.multiply(a, b, dtype=SF).view("d")
np.umath.multiply(a, b, dtype=float)
np.umath.multiply(a, b, dtype=type(SF())).view("d")
np.umath.multiply(a, b, signature=(type(SF()), None, None)).view("d")
np.umath.multiply(a, b, dtype=type(np.dtype("f8")))
a.conjugate() is a
np.umath.multiply(a, np.arange(5.0), signature=(None, None, float))
np.umath.multiply(a, np.arange(5.0), out=np.zeros(5))
np.umath.multiply(a, a, out=np.zeros(5, SF(4.0))).view("d")
np.umath.multiply(a, a, out=np.zeros(5, SF(4.0)), casting="no")
np.umath.multiply(np.arange(3.0), np.arange(3.0), dtype=SF).view("d")
np.umath.multiply(1.0, 2.0, dtype=SF)
np.umath.add(a, b, out=np.zeros(5, SF(0.0)))
np.umath.add(a, b, out=np.zeros(5, SF(0.0)), casting="unsafe")
np.umath.add(a, b, out=np.zeros(5, SF(3.0))).view("d")
np.umath.add(a, b, casting="no")
np.umath.add(a, a.view(SF(-1.0)), casting="equiv").dtype.get_scaling()
np.umath.add(a, a.view(SF(-1.0)), casting="no")
np.umath.add(a, a, casting="no").view("d")
np.umath.add(a, 1.0)
np.umath.add(a, np.arange(5.0))
np.umath.hypot(a, b).view("d"), np.umath.hypot(b, a).dtype.get_scaling(), np.umath.hypot(c, c).dtype.get_scaling()
np.umath.hypot(a, b, out=np.zeros(5, SF(4.0))).view("d")
np.umath.hypot(a, np.arange(5.0))
np.umath.subtract(a, a)
np.umath.logical_and(a, b), np.umath.logical_or(c, c), np.umath.logical_xor(c, c), np.umath.logical_not(c)
np.umath.logical_and.reduce(c), np.umath.logical_or.reduce(np.zeros(3, SF))
np.umath.multiply.reduce(c)
np.umath.multiply.types == np.umath.multiply.types, len(np.umath.multiply.types), len(np.umath.hypot.types)
np.umath.maximum(a, a)
c.clip(1.0, 2.0)

np.umath.hypot.reduce(c[:0], keepdims=True).view("d"), np.umath.hypot.reduce(b[1:2], keepdims=True).view("d")
np.umath.hypot.reduce(c, keepdims=True, where=np.array([False] * 3)).view("d")
np.umath.hypot.reduce(c.reshape(1, 3), axis=(0, 1), keepdims=True).view("d")
np.umath.add.reduce(c.reshape(1, 3), axis=(0, 1), keepdims=True)
np.umath.add(c, c, out=np.zeros(3, "O"))

a.any(), c.sum(), c.cumsum().view("d")
np.umath.hypot.reduce(a[:2])
np.umath.multiply.reduce(a)
np.umath.add.reduce(c), np.umath.add.accumulate(c).view("d"), np.umath.add.reduceat(c, [0, 2]).view("d")

np.umath.multiply.at(a, [0, 0], a[:2])

# late: needs Y6
np.place(a, [1, 0, 1, 0, 0], a[1:3]);;a.view("d")
s = c.view([("v", SF(0.5))]);;np.umath._place(s, np.array([True, False, True]), s[:1]);;s.view("d")
s = c.view([("v", SF(0.5), (1,))]);;np.umath._place(s, np.array([True, False, True]), s[:1]);;s.view("d")
s = c.view([("v", SF(0.5))]);;np.umath._place(s, np.array([False] * 3), s[:1]);;s.view("d")

s = c.view([("v", SF(0.5))]);;s.flat = s[:1];;s.view("d")
s = c.view([("v", SF(0.5))]);;s.flat = s[:0];;s.view("d")
a.flat = a[1:3];;a.view("d")
""")
def test_scaled_float_ufuncs(line, late):
    same_line(F + line, late)


# ----------------------------------------------------------------------------------------
# memory


def test_no_leaks():
    code = """
import gc, sys
sys.path.insert(0, {tests!r})
import conftest
np, m = conftest.np(), conftest.compiled("numpy._core._rational_tests")
sf = np.umath._get_sfloat_dtype()
def work():
    a = np.array([m.rational(1, 2), 3, 4], m.rational)
    a.astype(object).astype(m.rational)
    a.tolist(), a + a, a.copy().sort(), repr(a[0]), hash(a[0])
    b = np.array([1.0, 2.0], sf(3.0))
    b.astype(object).astype(sf(2.0)), b * b, b + b, b.dtype.scaled_by(2.0), repr(b.dtype)
    for bad in (lambda: a + "x", lambda: np.array([1.5], m.rational), lambda: np.array([1], sf)):
        try:
            bad()
        except Exception:
            pass
for _ in range(200):
    work()
gc.collect()
before = sys.getallocatedblocks()
for _ in range(3000):
    work()
gc.collect()
print(sys.getallocatedblocks() - before)
"""
    import pathlib

    code = code.format(tests=str(pathlib.Path(__file__).parent))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert int(run.stdout) < 500
