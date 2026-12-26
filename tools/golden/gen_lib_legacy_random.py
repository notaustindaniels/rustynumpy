"""Random calls of poly1d, matrix and container, drawn independently of the other generators."""

import operator
import sys

import golden
import numpy as np
import numpy.matlib as matlib
from legacy_cases import Cases
from numpy.lib.user_array import container

poly1d = np.poly1d
CODES = list("?bBhHiIlLefdFD") + [">i2", ">u4", ">i8", ">f4", ">f8", ">c8", ">c16"]
REAL = [c for c in CODES if np.dtype(c).kind != "c"]
SPECIAL = [0.0, -0.0, 1.0, -1.0, np.nan, np.inf, -np.inf, 5e-324, 1.7976931348623157e308, 1e-310, 0.5, 65504.0, 3.4e38, 1 / 3]


class Fuzz:
    def __init__(self, topic, seed, scale):
        self.g = Cases("lib", topic, duplicates="skip")
        self.r = np.random.default_rng(seed)
        self.scale = scale

    def pick(self, items):
        return items[int(self.r.integers(len(items)))]

    def chance(self, p):
        return self.r.random() < p

    def dtype(self, codes=CODES):
        return np.dtype(self.pick(codes))

    def elements(self, dtype, n, exact=False):
        """Numbers of one of several distributions. If `exact`, products and sums have no rounding."""
        r, dtype = self.r, np.dtype(dtype)
        if dtype.kind == "b":
            return r.random(n) < 0.6
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            if exact or self.chance(0.6):
                x = r.integers(0 if dtype.kind == "u" else -9, 10, n).astype(dtype)
            else:
                x = r.integers(info.min, info.max, n, info.dtype.newbyteorder("="), endpoint=True)
                x[r.random(n) < 0.3] = info.max
                x[r.random(n) < 0.2] = info.min
            x = x.astype(dtype)
        elif dtype.kind == "f":
            how = 0 if exact else r.integers(0, 4)
            if how == 0:
                x = r.integers(-12, 13, n) * 0.5
            elif how == 1:
                x = r.standard_normal(n)
            elif how == 2:
                x = r.standard_normal(n) * 10.0 ** r.integers(-12, 13, n)
            else:
                x = np.array([self.pick(SPECIAL) for _ in range(n)], "f8")
            with np.errstate(all="ignore"):
                x = np.asarray(x, "f8").astype(dtype)
        else:
            part = np.dtype("f4" if dtype.itemsize == 8 else "f8")
            x = np.empty(n, "c16")
            x.real, x.imag = self.elements(part, n, exact), self.elements(part, n, exact)
            with np.errstate(all="ignore"):
                x = x.astype(dtype)
        if self.chance(0.4):
            x[r.random(n) < 0.4] = 0
        return x

    def array(self, dtype, shape, exact=False):
        """An array with a random memory layout."""
        shape = tuple(int(n) for n in shape)
        size = int(np.prod(shape, dtype=int))
        a = self.elements(dtype, size, exact).reshape(shape)
        how = self.r.integers(0, 6)
        if how == 0 and a.ndim:
            wide = np.zeros((shape[0] * 2,) + shape[1:], a.dtype)
            wide[::2] = a
            a = wide[::2]
        elif how == 1 and a.ndim:
            a = a[::-1].copy()[::-1]
        elif how == 2:
            a = np.asfortranarray(a)
        elif how == 3 and a.ndim == 2:
            a = a.T.copy().T
        return a

    def number(self, exact=False):
        r = self.r
        n = int(r.integers(-5, 9))
        return self.pick([n, n, n * 0.5, complex(n, 1 if exact else 0.5), bool(n > 0), np.float32(n), np.int8(n), np.uint16(abs(n)), np.float64(n * 0.25), np.complex64(n)]
                         + ([] if exact else [10**12, -(2**63), 2**64 - 1, 1e300, float("nan"), float("inf")]))


def parts(r):
    if isinstance(r, poly1d):
        return r.coeffs
    if isinstance(r, tuple):
        return tuple(map(parts, r))
    return r


# --- polynomials --------------------------------------------------------------------------


def make(c, r=False, variable=None):
    p = poly1d(c, r, variable)
    return p.coeffs, p.variable, str(p), repr(p)


def setitem(c, key, val):
    p = poly1d(c)
    p[key] = val
    return p.coeffs


def polynomials(topic, seed, scale):
    f = Fuzz(topic, seed, scale)
    r, call = f.r, f.g.call

    def method(name, fn, *args, **kw):
        mutates = kw.pop("mutates", ())
        call(f"poly1d.{name}", lambda c, *a, **k: parts(fn(poly1d(c), *a, **k)), *args, mutates=mutates, **kw)

    def coeffs(exact=False, low=0, high=9):
        n = int(r.integers(low, high))
        if f.chance(0.2):
            return f.elements(f.pick(["i8", "f8", "c16", "?"]), n, exact).tolist()
        return f.array(f.dtype(), (n,), exact)

    def has_complex(p, *others):
        """Complex products and quotients are rounded once or twice, which depends on the CPU."""
        return any(np.asarray(x).dtype.kind == "c" for x in (p, *others))

    names = ["", "x", "z", "**2", "x**12**3", "theta", "a**", "**", "* *", "ü**4"]
    for _ in range(int(500 * scale)):
        n = int(r.integers(0, 30))
        c = f.elements(f.dtype(), n)
        if f.chance(0.5):
            c = (r.standard_normal(n) * 10.0 ** r.integers(-6, 7, n)).round(int(r.integers(0, 9)))
            if f.chance(0.4):
                c = c + 1j * (r.standard_normal(n) * (r.random(n) < 0.6)).round(3)
            c = c * (r.random(n) < 0.8)
        call("poly1d", make, c, False, f.pick(names))
    for _ in range(int(700 * scale)):
        a = coeffs()
        b = coeffs() if f.chance(0.7) else f.number()
        for name in ("polyadd", "polysub"):
            call(name, getattr(np, name), a, b)
        if has_complex(a, b) or f.chance(0.5):
            a = coeffs(True)
            b = coeffs(True) if f.chance(0.7) else f.number(True)
        # Sums in products of extreme numbers have to be exact.
        if np.asarray(a).dtype.kind in "fc" or np.asarray(b).dtype.kind in "fc":
            a, b = coeffs(True), coeffs(True) if f.chance(0.7) else f.number(True)
        if {"i8", "u8"} <= {np.asarray(x).dtype.str[1:] for x in (a, b)}:
            continue  # rounded products of float64
        call("polymul", np.polymul, a, b)
        method("mul", lambda p, q: p * q, a, b)
        method("rmul", lambda p, q: poly1d.__rmul__(p, q), a, b)
        method("add", lambda p, q: p + q, a, b)
        method("rsub", lambda p, q: poly1d.__rsub__(p, q), a, b)
        method("eq", lambda p, q: (p == poly1d(q), p != poly1d(q)), a, b)
        method("eq", lambda p, q: (p == poly1d(q), p != poly1d(q)), a, a)
        method("neg", lambda p: -p, a)
        method("compose", lambda p, q: p(poly1d(q)), a[:4], b)
    for _ in range(int(700 * scale)):
        a, b = coeffs(), coeffs(low=1)
        if has_complex(a, b):
            a, b = coeffs(True), coeffs(True, low=1)
            if has_complex(b) or has_complex(a):
                b = np.array(b)
                if b.dtype.kind != "c":
                    b = b.astype("c16")
                b[0] = f.pick([1, 2, -1j, 0.5, -4])
        call("polydiv", np.polydiv, a, b)
        # Multiplying by a power of two is exact, but the order of the sums matters.
        two = np.ldexp(f.pick([1.0, -1.0]), r.integers(-30, 30, int(r.integers(1, 6)))) * r.choice([1, -1], 1)
        for name, x, y in (("compose", r.standard_normal(5), two), ("mul", r.standard_normal(len(two)), two), ("rmul", two, r.standard_normal(len(two)))):
            fn = {"compose": lambda p, q: p(poly1d(q)), "mul": lambda p, q: p * q, "rmul": lambda p, q: poly1d.__rmul__(p, q)}[name]
            method(name, fn, x, y)
        method("divmod", lambda p, q: p / poly1d(q), a, b)
        k = f.number()
        if not has_complex(a, k):
            method("div", lambda p, q: p / q, a, k)
            method("rdiv", lambda p, q: poly1d.__rtruediv__(p, q), a, k)
    for _ in range(int(700 * scale)):
        a = coeffs()
        if has_complex(a) and not np.isfinite(a).all():
            continue  # the warnings of such products depend on the CPU
        m = int(r.integers(-1, 6))
        call("polyder", np.polyder, a, m)
        method("deriv", lambda p, **kw: p.deriv(**kw), a, m=m)
        k = f.pick([None, f.number(), coeffs(high=6), f.array("f8", r.integers(0, 4, 2))])
        if has_complex(a, 0 if k is None else k):
            a = coeffs(True)
        call("polyint", np.polyint, a, m, k)
        if k is not None:
            method("integ", lambda p, **kw: p.integ(**kw), a, m=m, k=k)
        i = int(r.integers(-3, 12))
        method("get", lambda p, i: p[i], a, i)
        call("poly1d.set", setitem, np.array(a), i, f.pick([f.number(), f.array(f.dtype(), (1,)), f.array(f.dtype(), (2,))]), mutates=0)
        x = f.pick([f.number(), f.array(f.dtype(), r.integers(0, 4, int(r.integers(1, 4))))])
        if has_complex(a, x):
            a, x = coeffs(True, high=4), f.array(f.dtype(), (3,), True)
        # NumPy scalars keep the first one of two integer types with the same size.
        call("polyval", np.polyval, a, x)
        method("call", lambda p, x: p(x), a, x)
        method("pow", lambda p, n: p**n, coeffs(True, high=5), int(r.integers(0, 6)))
    for i in range(int(300 * scale)):
        n = int(r.integers(1, 9))
        x = r.standard_normal(n) * 10.0 ** r.integers(-2, 3)
        if i % 3 == 1:
            x = x + 1j * r.standard_normal(n)
        if i % 4 == 0:
            x = x.astype("F" if x.dtype.kind == "c" else "f")
        x[r.random(n) < 0.2] = 0
        call("poly", np.poly, x)
        if n < 7:
            call("roots", np.roots, x)
    for i in range(int(300 * scale)):
        n = int(r.integers(1, 30))
        deg = int(r.integers(0, 5))
        x = r.standard_normal(n).astype(f.pick("fdd"))
        y = r.standard_normal((n,) if i % 2 else (n, int(r.integers(0, 4)))) * 10.0 ** r.integers(-3, 4)
        kw = f.pick([{}, {"full": True}, {"cov": True}, {"cov": "unscaled"}, {"w": r.random(n)}, {"w": r.random(n), "cov": True}])
        if n < deg + 2 and ("cov" in kw or "full" in kw):
            kw = {}
        lhs = np.vander(x, deg + 1) * (kw["w"][:, None] if "w" in kw else 1)
        if n >= deg + 1 and np.linalg.cond(lhs / np.linalg.norm(lhs, axis=0)) < 50:
            call("polyfit", np.polyfit, x, y, deg, **kw)
    f.g.save()


# --- matrices -----------------------------------------------------------------------------


def view(a):
    return a.view(np.matrix)


def wrapped(kind, a):
    return view(a) if kind == "m" else a


def mparts(r):
    if isinstance(r, np.matrix):
        return "matrix", np.asarray(r)
    if isinstance(r, np.ndarray):
        return "ndarray", r
    if isinstance(r, tuple):
        return tuple(map(mparts, r))
    return "scalar", r


def mmake(data, *args, **kwargs):
    m = np.matrix(data, *args, **kwargs)
    return np.asarray(m), str(m), repr(m)


ELEMENTWISE = {
    "add": operator.add, "sub": operator.sub, "truediv": operator.truediv, "mod": operator.mod, "floordiv": operator.floordiv,
    "and": operator.and_, "or": operator.or_, "xor": operator.xor, "lshift": operator.lshift, "rshift": operator.rshift, "divmod": divmod,
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge,
}
COMPARE = ("eq", "ne", "lt", "le", "gt", "ge")
IN_PLACE = {
    "add": operator.iadd, "sub": operator.isub, "mul": operator.imul, "truediv": operator.itruediv, "mod": operator.imod,
    "and": operator.iand, "or": operator.ior, "xor": operator.ixor, "lshift": operator.ilshift, "rshift": operator.irshift,
}


def in_place(name):
    def run(a, k, b):
        IN_PLACE[name](view(a), wrapped(k, b))

    return run


def ipow(a, n):
    m = view(a)
    m **= n


def msetitem(a, index, kind, value):
    view(a)[index] = wrapped(kind, value)


def matrices(topic, seed, scale):
    f = Fuzz(topic, seed, scale)
    r, call = f.r, f.g.call
    shape2 = lambda low=0, high=5: tuple(int(n) for n in r.integers(low, high, 2))
    tokens = ["1", "2", "-3", "4.5", ".5", "1e3", "2j", "1+2j", "-1-1j", "True", "None", "'a'", "0x1f", "1_0", "+7", "1e400", "x", "--1", "()", "(4)", "b'q'", "3.", "0o7", "00", "1e", "(1", "\"b\"", "'", "0.1", "123456789012", "\u0663"]
    blanks = [" ", " ", " ", ",", ", ", ";", "; ", "  ", "\t", " [", "] ", "\n", "\x1c", "\u3000", "\x85"]
    for _ in range(int(500 * scale)):
        few = tokens[:9] if f.chance(0.6) else tokens
        cols, rows = r.integers(1, 5, 2)
        if f.chance(0.6):
            text = f.pick([";", "; ", " ;"]).join(f.pick([" ", ",", ", "]).join(f.pick(few) for _ in range(cols)) for _ in range(rows))
        else:
            text = "".join(f.pick(few) + f.pick(blanks) for _ in range(cols * rows))
        call("matrix", mmake, text)
    for _ in range(int(400 * scale)):
        dtype = f.dtype()
        shape = tuple(int(n) for n in r.integers(0, 4, int(r.integers(0, 5))))
        a = f.array(dtype, shape)
        call("matrix", mmake, a, dtype=f.pick([None, None, f.dtype()]), copy=bool(r.integers(2)))
        if a.ndim:
            call("matrix", mmake, a.tolist(), dtype=f.pick([None, None, np.dtype("c16")]))
        call("view", lambda a: np.asarray(view(a)), a)

    def other(shape, exact=False):
        how = int(r.integers(0, 7))
        dtype = f.dtype()
        if how == 0:
            return "a", f.number(exact)
        if how == 1:
            return "a", f.array(dtype, (shape[1],), exact)
        if how == 2:
            return "a", f.array("f8", (int(r.integers(1, 3)), shape[1]), True).tolist()
        if how == 3:
            return "m", f.array(dtype, (1, shape[1]) if f.chance(0.5) else (shape[0], 1), exact)
        if how == 4:
            return "a", f.array(dtype, (int(r.integers(1, 3)),) + shape, exact)
        return f.pick("ma"), f.array(dtype, shape if f.chance(0.85) else shape2(), exact)

    for _ in range(int(1500 * scale)):
        shape = shape2()
        name = f.pick(list(ELEMENTWISE))
        a = f.array(f.dtype(), shape)
        kind, b = other(shape)
        op = ELEMENTWISE[name]
        if name in ("truediv", "divmod", "mod") and "c" in (a.dtype.kind, np.asarray(b).dtype.kind):
            continue
        call(f"op.{name}", lambda a, k, b: mparts(op(view(a), wrapped(k, b))), a, kind, b)
        if kind == "a" and name not in COMPARE:
            call(f"rop.{name}", lambda a, b: mparts(op(b, view(a))), a, b)
        if name in IN_PLACE:
            call(f"iop.{name}", in_place(name), a.copy(), kind, b, mutates=0)
    for _ in range(int(800 * scale)):
        # The signs of zeros in complex products depend on the CPU.
        shape = shape2()
        a = f.array(f.dtype(REAL), shape, True)
        n = int(r.integers(0, 4))
        kind, b = f.pick([("m", f.array(f.dtype(REAL), (shape[1], n), True)), ("a", f.array(f.dtype(REAL), (shape[1], n), True)), other(shape, True)])
        if np.asarray(b).dtype.kind == "c":
            continue
        for name, op in (("mul", operator.mul), ("matmul", operator.matmul)):
            call(f"op.{name}", lambda a, k, b: mparts(op(view(a), wrapped(k, b))), a, kind, b)
            if kind == "a" and np.size(b):  # empty lists have no dtype
                call(f"rop.{name}", lambda a, b: mparts(op(b, view(a))), a, b)
        call("iop.mul", in_place("mul"), a.copy(), kind, b, mutates=0)
        s = f.array(f.dtype(["i8", "i4", "u1", "?", "i2", "f8"]), (shape[0],) * 2, True)
        n = int(r.integers(0, 7))
        call("pow", lambda a, n: mparts(view(a) ** n), s, n)
        call("ipow", ipow, s.copy(), n, mutates=0)

    names = ("sum", "prod", "mean", "std", "var", "any", "all", "max", "min", "argmax", "argmin", "ptp")
    for _ in range(int(1500 * scale)):
        name = f.pick(names)
        # Products of complex numbers are rounded once or twice.
        a = f.array(f.dtype(), shape2(high=6), True)
        if name in ("prod", "std", "var") and a.dtype.kind == "c":
            a = np.array(a.real)
        axis = f.pick([None, 0, 1, -1, -2, (0, 1), (1,), 3])
        call(f"red.{name}", lambda a, *args, **kw: mparts(getattr(view(a), name)(*args, **kw)), a, axis)

    def entry(n):
        how = int(r.integers(0, 9))
        if how < 2:
            return int(r.integers(-n - 1, n + 1)) if n else 0
        if how < 5:
            part = lambda: None if f.chance(0.4) else int(r.integers(-n - 2, n + 3))
            return slice(part(), part(), f.pick([None, None, 1, 2, -1, -2]))
        if how == 5:
            return f.pick([None, Ellipsis, True, False])
        if how == 6:
            return r.integers(-n, n, int(r.integers(1, 4))).tolist() if n else []
        if how == 7:
            return r.random(n) < 0.5
        return r.integers(0, n, (2, 1)) if n else np.zeros((0, 1), int)

    for _ in range(int(2500 * scale)):
        shape = shape2(high=5)
        a = np.arange(shape[0] * shape[1]).reshape(shape)
        if f.chance(0.3):
            a = np.asfortranarray(a)
        k = int(r.integers(1, 4))
        index = tuple(entry(shape[min(i, 1)]) for i in range(k))
        if f.chance(0.1):
            index = r.random(shape) < 0.5
        elif k == 1 and f.chance(0.7):
            index = index[0]
        call("getitem", lambda a, i: mparts(view(a)[i]), a, index)
        kind, value = f.pick([("a", 5), ("a", np.int8(7)), ("a", f.array("i8", (shape[1],), True)), ("m", f.array("i8", (shape[0], 1), True)), ("a", f.array("f4", shape, True)),
                              ("a", f.array("i8", shape, True).tolist()), ("a", f.array("i8", (1, shape[1]), True).tolist()), ("a", f.array("i8", (shape[1],), True).tolist()),
                              ("m", f.array("i2", shape, True)), ("a", f.array("i8", (shape[0], 1), True).tolist()), ("a", f.array("i8", (1, 1, shape[1]), True))])
        call("setitem", msetitem, np.arange(100, 100 + a.size).reshape(shape), index, kind, value, mutates=0)

    def blocks():
        rows, cols = r.integers(1, 4, 2)
        heights, widths = r.integers(0, 3, rows), r.integers(0, 3, cols)
        obj = [[f.array(f.dtype(), (h, w), True) for w in widths] for h in heights]
        if f.chance(0.2):
            obj[0][0] = f.array("f4", shape2(), True)
        return obj[0] if f.chance(0.3) else obj

    def as_matrices(obj):
        return [as_matrices(x) for x in obj] if isinstance(obj, list) else view(obj)

    for _ in range(int(400 * scale)):
        obj = blocks()
        call("bmat", lambda obj: mparts(np.bmat(obj)), obj)
        call("bmat.m", lambda obj: mparts(np.bmat(as_matrices(obj))), obj)
        a = f.array(f.dtype(), tuple(r.integers(0, 4, int(r.integers(0, 4)))))
        call("repmat", matlib.repmat, a, int(r.integers(-1, 4)), int(r.integers(-1, 4)))
        n = int(r.integers(0, 6))
        call("identity", lambda *a: mparts(matlib.identity(*a)), n, f.dtype())
        call("eye", lambda *a: mparts(matlib.eye(*a)), n, f.pick([None, 0, 3, 5]), int(r.integers(-6, 7)), f.dtype(), f.pick("CF"))
        a = f.array(f.dtype(), shape2())
        for name in ("T", "H", "real", "imag", "A", "A1"):
            call(f"attr.{name}", lambda a: mparts(getattr(view(a), name)), a)
        if a.dtype != bool:  # bool has no rint
            # NumPy forgets the class when it scales the numbers.
            call("m.round", lambda a, n: ("matrix", np.asarray(view(a).round(n))), a, int(r.integers(-2, 5)))
        for name, args in (("cumsum", ()), ("cumprod", (1,)), ("squeeze", ()), ("diagonal", ()), ("trace", ()), ("reshape", ((a.shape[1], a.shape[0]),)), ("reshape", ((-1,),)), ("argsort", ()), ("ravel", ("K",)), ("ravel", ("A",)), ("flatten", ("K",))):
            # The strides of empty results are not worth a comparison.
            if (a.dtype.kind != "c" or name != "cumprod") and (a.size or name != "cumsum"):
                call(f"m.{name}", lambda a, *args: mparts(getattr(view(a), name)(*args)), a, *args)
    f.g.save()


# --- containers ---------------------------------------------------------------------------


def unwrap(x):
    if isinstance(x, container):
        return x.array
    if isinstance(x, tuple):
        return tuple(map(unwrap, x))
    return x


def containers(topic, seed, scale):
    f = Fuzz(topic, seed, scale)
    r, call = f.r, f.g.call
    binary = {k: v for k, v in ELEMENTWISE.items() if k not in ("truediv", "floordiv")}
    binary["mul"] = operator.mul
    for _ in range(int(2500 * scale)):
        name = f.pick(list(binary))
        ndim = int(r.integers(0, 4))
        # The strides of axes of length 1 are not worth a comparison.
        shape = tuple(int(n) for n in (r.choice([0, 2, 3, 4], ndim) if ndim > 2 else r.integers(0, 4, ndim)))
        a = f.array(f.dtype(), shape)
        b = f.pick([f.number(), f.array(f.dtype(), shape), f.array(f.dtype(), shape[1:]), f.array("i8", shape[-1:], True).tolist()])
        if "c" in (a.dtype.kind, np.asarray(b).dtype.kind) and name in ("mul", "divmod"):
            continue
        fn = binary[name]
        call(f"op.{name}", lambda a, b: unwrap(fn(container(a, copy=False), b)), a, b)
        if name not in COMPARE:
            if type(b) is not np.ndarray and not isinstance(b, np.generic):
                call(f"rop.{name}", lambda a, b: unwrap(getattr(container(a, copy=False), "__r" + name.strip("_") + "__")(b)), a, b)
        if name in IN_PLACE and a.ndim:
            def run(a, b):
                IN_PLACE[name](container(a, copy=False), b)
            call(f"iop.{name}", run, a.copy(), b, mutates=0)
        def text(a, **kw):
            c = container(a, **kw)
            return c.array, repr(c), str(c), c.shape, c.ndim
        if f.chance(0.2):
            call("container", text, a, dtype=f.pick([None, f.dtype()]))
    f.g.save()


if __name__ == "__main__":
    scale = float(sys.argv[1])
    golden.MAX_SIZE = 1 << 28
    polynomials("poly_random", 9001, scale)
    matrices("matrix_random", 9002, scale)
    containers("user_array_random", 9003, scale)
