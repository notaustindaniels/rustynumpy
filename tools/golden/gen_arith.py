"""Golden cases for the kernels of division, remainder, sign, absolute value and their like.

arith_kernels    results and floating point errors of single elements, of rows with one
                 constant operand, and of reductions; the test runs the kernels on them in
                 every length and memory layout
arith_blocks     check sums over many pseudorandom elements, which the test makes itself
arith_calls      whole calls: layouts, conversions, plain numbers, outputs, errors
"""

import itertools
import zlib

from golden import *  # must come before numpy
import numpy as np

BINARY = {"divide": np.divide, "floor_divide": np.floor_divide, "remainder": np.remainder,
          "divmod": np.divmod}
UNARY = {"absolute": np.absolute, "conjugate": np.conjugate, "negative": np.negative,
         "positive": np.positive, "reciprocal": np.reciprocal, "sign": np.sign,
         "square": np.square, "_ones_like": np._core.umath._ones_like}
INTS = "bBhHiIlLqQ"
FLOATS_ = "efd"
COMPLEXES = "FD"
FLAGS = {"divide by zero": 1, "overflow": 2, "underflow": 4, "invalid value": 8}


def loops(ufunc, t):
    """Does this ufunc have a loop for this type?"""
    row = t * ufunc.nin + "->"
    return any(x.startswith(row) for x in ufunc.types)


def flagged(fn, *args):
    """Results as a tuple, and the floating point errors."""
    raised = [0]

    def note(name, _):
        raised[0] |= FLAGS[name]

    old = np.seterrcall(note)
    try:
        with np.errstate(all="call"):
            out = fn(*args)
    finally:
        np.seterrcall(old)
    return (out if isinstance(out, tuple) else (out,)), raised[0]


def differs(ufunc, t):
    """Results that depend on the CPU and the layout are in gen_arith_levels.py."""
    return t in COMPLEXES and ufunc.__name__ in ("square", "absolute")


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=True) \
        and np.array_equal(np.signbit(x.real), np.signbit(y.real)) \
        and np.array_equal(np.signbit(x.imag), np.signbit(y.imag))


def fits(a):
    """Elements of a long double array that a double holds."""
    if a.dtype.char not in "gG":
        return np.ones(a.shape, bool)
    with np.errstate(all="ignore"):
        b = a.astype("D" if a.dtype.char == "G" else "d").astype(a.dtype)
    return (a == b) | (a != a)


def elements(ufunc, *args):
    """The errors of every element on its own, and the results."""
    n = len(args[0])
    singles = [flagged(ufunc, *(a[i : i + 1] for a in args)) for i in range(n)]
    flags = np.array([f for _, f in singles], "u1")
    out, all_flags = flagged(ufunc, *args)
    for k, x in enumerate(out):
        assert same(x, np.concatenate([s[0][k] for s in singles])), (ufunc, args)
    if ufunc is not np.divide or args[0].dtype.char not in COMPLEXES:
        assert all_flags == np.bitwise_or.reduce(flags), (ufunc, args[0].dtype, all_flags)
        for m in (3, 7, 17, 33):
            assert flagged(ufunc, *(a[:m] for a in args))[1] == np.bitwise_or.reduce(flags[:m])
    return (flags, *out)


def rows(ufunc, a, b):
    """`ufunc(a, d)` and `ufunc(d, a)` for every `d` in `b`."""
    results = [flagged(ufunc, a, d) for d in b] + [flagged(ufunc, d, a) for d in b]
    flags = np.array([f for _, f in results], "u1")
    return (flags, *(np.stack([r[0][k] for r in results]) for k in range(ufunc.nout)))


def folds(ufunc, a):
    """`reduce` and `accumulate`"""
    (r,), f = flagged(ufunc.reduce, a)
    (s,), g = flagged(ufunc.accumulate, a)
    return np.array([f, g], "u1"), np.asarray(r)[None], s


def random_bits(dtype, n, rng):
    """Every bit pattern is as likely as any other; NaNs are canonical."""
    a = np.frombuffer(rng.bytes(n * np.dtype(dtype).itemsize), dtype).copy()
    if a.dtype.kind == "c":
        a.real[np.isnan(a.real)] = np.nan
        a.imag[np.isnan(a.imag)] = np.nan
    elif a.dtype.kind == "f":
        a[np.isnan(a)] = np.nan
    return a


def small_values(dtype, n, rng):
    """Multiples of 1/4 up to 25, some of them zero."""
    dtype = np.dtype(dtype)
    if dtype.kind == "c":
        return (small_values("d", n, rng) + 1j * small_values("d", n, rng)).astype(dtype)
    if dtype.kind == "f":
        return (rng.integers(-100, 101, n) / 4).astype(dtype)
    return rng.integers(0 if dtype.kind == "u" else -25, 26, n).astype(dtype)


def inputs(dtype, count, n, rng):
    """`count` arrays with special, random and small values."""
    v = special(dtype)
    if count == 2 and len(v) > 40:
        # All pairs would be thousands of complex numbers.
        pairs = rng.integers(0, len(v), (2, 700))
        first = [v[pairs[0]], v[pairs[1]]]
    elif count == 2:
        first = [np.repeat(v, len(v)), np.tile(v, len(v))]
    else:
        first = [v]
    if np.dtype(dtype).char in "gG":
        limit = np.finfo("d")
        first = [x[(abs(x) <= limit.max) & ((abs(x) >= limit.tiny) | (x == 0))] for x in first]
        m = min(len(x) for x in first)
        return [np.concatenate([x[:m], small_values(dtype, n, rng)]) for x in first]
    parts = [[f, random_bits(dtype, n, rng), sample(dtype, n, rng), small_values(dtype, n, rng)]
             for f in first]
    if np.dtype(dtype).char in "efd":
        # Signalling NaNs, which raise INVALID.
        odd = np.array([np.inf, -np.inf, 1.0, 1.0, 2.5, 0.0], dtype)
        odd.view(f"i{odd.itemsize}")[:2] += 1
        for p, a in zip(parts, [odd, odd[::-1]]):
            p.append(a)
    return [np.concatenate(p) for p in parts]


# --- kernels --------------------------------------------------------------------------

g = Golden("core", "arith_kernels")
rng = g.rng
HALF_ONLY = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}
for name, ufunc in (UNARY | BINARY | HALF_ONLY).items():
    for t in "?" + INTS + FLOATS_ + COMPLEXES + "gG":
        if name in HALF_ONLY and t != "e":
            continue
        if not loops(ufunc, t) or differs(ufunc, t):
            continue
        args = inputs(t, ufunc.nin, 40, rng)
        if t in "gG":
            with np.errstate(all="ignore"):
                out = ufunc(*args)
            out = out if isinstance(out, tuple) else (out,)
            keep = np.logical_and.reduce([fits(x) for x in (*args, *out)])
            args = [a[keep] for a in args]
        g.case("elements " + name, lambda *a: elements(ufunc, *a), *args)
        if ufunc.nin == 2 and t not in "gG":
            if t in "bB":
                info = np.iinfo(t)
                a = b = np.arange(info.min, info.max + 1).astype(t)
            else:
                a = np.concatenate([special(t), sample(t, 25, rng), random_bits(t, 15, rng)])
                b = np.concatenate([special(t)[:20], sample(t, 12, rng), random_bits(t, 6, rng)])
                if t in INTS:
                    size = np.dtype(t).itemsize * 8
                    powers = 1 << np.arange(1, size - 1, dtype="u8")
                    b = np.concatenate([b, rng.choice(powers, 6).astype(t),
                                        np.array([3, 5, 6, 7, 9, 11, 13], t)])
                    if t in "hHiIlLqQ":
                        b = np.concatenate([b, -b[-13:]])
            if ufunc.nout == 2:  # it shares its code with the other two
                b = b[:: 1 + len(b) // 16]
            g.case("rows " + name, lambda a, b: rows(ufunc, a, b), a, b)
        if ufunc.nin == 2 and ufunc.nout == 1 and t not in "gG":
            for a in [sample(t, 1, rng), sample(t, 9, rng), small_values(t, 40, rng),
                      np.array([100, 7, 3, 2, 1, 1, 1], t), np.array([100, 0, 3], t),
                      np.array([100] + [1] * 30, t)]:
                g.case("folds " + name, lambda a: folds(ufunc, a), a)
        if ufunc.nin == 2 and ufunc.nout == 1 and np.dtype(t).kind == "i":
            low = np.iinfo(t).min
            g.case("folds " + name, lambda a: folds(ufunc, a), np.array([low, -1, 3], t))
g.save()

# --- check sums -----------------------------------------------------------------------

COUNT, BLOCK, FLAGGED = 1 << 16, 1 << 11, 1 << 13


def mix(seed):
    """`splitmix64` with this seed: the test has the same function."""
    x = (np.arange(1, COUNT + 1, dtype="u8") * np.uint64(0x9E3779B97F4A7C15)
         + np.uint64(seed))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def numbers(t, seed):
    """Pseudorandom elements: of all magnitudes in even places, small ones in odd places."""
    t = np.dtype(t)
    if t.kind == "c":
        out = np.empty(COUNT, t)
        out.real, out.imag = numbers(out.real.dtype, seed), numbers(out.imag.dtype, seed + 1)
        return out
    bits, bytes_ = mix(seed), t.itemsize
    odd = np.arange(COUNT) % 2 == 1
    if t.kind in "iu":
        shift = (bits >> np.uint64(8)) % np.uint64(bytes_ * 8)
        values = bits.view("i8") >> np.int64(64 - bytes_ * 8)
        small = (values.astype(t) >> shift.astype(t)).astype(t)
        return np.where(odd, small, values.astype(t))
    any_bits = (bits >> np.uint64(64 - bytes_ * 8)).astype(f"u{bytes_}").view(t)
    small = ((bits.view("i8") >> np.int64(51)) / 16).astype(t)
    return np.where(odd, small, any_bits)


def check_sum(a):
    if a.dtype.kind == "c":
        a = a.view(a.real.dtype)
    a = a.copy()
    if a.dtype.kind == "f":
        a.view(f"i{a.dtype.itemsize}")[np.isnan(a)] = 1  # a number that is no result
    return zlib.crc32(a.tobytes())


def blocks(ufunc, t):
    a = [numbers(t, 10 * k + 1) for k in range(ufunc.nin)]
    flags, sums = [], []
    for i in range(0, COUNT, BLOCK):
        out, f = flagged(ufunc, *(x[i : i + BLOCK] for x in a))
        flags.append(f)
        sums += [check_sum(x) for x in out]
    return np.array(flags, "u1"), np.array(sums, "u4")


g = Golden("core", "arith_blocks")
for name, ufunc in (UNARY | BINARY).items():
    for t in INTS + FLOATS_ + COMPLEXES:
        if loops(ufunc, t) and not differs(ufunc, t):
            g.case("blocks " + name, lambda t: blocks(ufunc, t.char), np.dtype(t))


def single_flags(ufunc, t):
    """The errors of every element on its own."""
    a = [numbers(t, 10 * k + 1)[:FLAGGED] for k in range(ufunc.nin)]
    return np.array([flagged(ufunc, *(x[i : i + 1] for x in a))[1] for i in range(FLAGGED)], "u1")


for name, ufunc in (UNARY | BINARY).items():
    for t in FLOATS_ + COMPLEXES:
        if loops(ufunc, t) and not differs(ufunc, t):
            g.case("flags " + name, lambda t: single_flags(ufunc, t.char), np.dtype(t))


def every_half(ufunc):
    a = np.arange(1 << 16, dtype="u2").view("f2")
    results = [flagged(ufunc, a[i : i + 256]) for i in range(0, len(a), 256)]
    return (np.array([f for _, f in results], "u1"),
            np.array([check_sum(r[0]) for r, _ in results], "u4"))


for name, ufunc in UNARY.items():
    g.case("halves " + name, lambda t: every_half(ufunc), np.dtype("e"))
g.save()

# --- calls ----------------------------------------------------------------------------

g = Golden("core", "arith_calls", duplicates="skip")
rng = g.rng
ALL = UNARY | BINARY


def call(name, *args, **kwargs):
    given = kwargs.get("out") is not None
    try:
        g.case(name, ALL[name], *args, mutates=("out",) if given else (), **kwargs)
    except Unencodable as e:
        if "longdouble" not in str(e):
            raise


def values(dtype, shape):
    a = small_values(dtype, int(np.prod(shape)), rng).reshape(shape)
    if a.dtype.kind == "c":
        # Their squares and products are exact, whatever the CPU.
        a = np.asarray(np.round(a.real) + 1j * np.round(a.imag)).astype(dtype)
    return a


TYPES = "?" + INTS + FLOATS_ + COMPLEXES + "g"
for name, ufunc in UNARY.items():
    for t in TYPES + "G":
        call(name, values(t, 5) if t != "?" else np.array([True, False]))
        call(name, values(t, ()) if t != "?" else np.array(True))
    for t in ["b", "H", "i", "l", "e", "f", "d", "D"]:
        if name == "absolute" and t == "D":
            v = np.array([[3 + 4j, -5 + 12j, 0], [8 - 15j, 1j, -2]])
        else:
            v = values(t, (2, 3))
        for x in layouts(v):
            call(name, x)
            call(name, x, out=np.full(x.shape, 7, "D"))
            call(name, x, out=np.full(x.shape, 7, "f"), casting="unsafe")
        call(name, v, dtype=np.dtype("d"))
        call(name, v, dtype=np.dtype("e"), casting="unsafe")
        call(name, v, where=np.array([[True], [False]]), out=np.full(v.shape, 7, "D"))
        call(name, values(t, (0, 2)))
    for weak in [0, 3, -4, 2**63, -(2**63), 2.5, -0.0, float("nan"), 3 + 4j, True, False]:
        call(name, weak)
    for t in ["U2", "S2", "V3", "i,f"]:
        call(name, np.zeros(2, t))

for name, ufunc in BINARY.items():
    for a, b in itertools.product(TYPES + "G", repeat=2):
        if a != b and {a, b} & set("gG"):
            continue  # loops for doubles come first where long doubles are doubles
        x, y = values(a, 6), values(b, 6)
        call(name, x, y)
    for t in "bBhHiIlLefdFD":
        x = values(t, 4)
        for weak in [0, 1, 3, -1, -7, 255, 300, 2**31, 2**63, -(2**70), 0.5, -2.0, 0.0, 1e39,
                     float("inf"), float("nan"), 1.5 - 2j, True]:
            call(name, x, weak)
            call(name, weak, x)
    for a, b in ["bb", "BB", "ii", "ll", "Li", "ee", "ff", "dd", "id", "DD"]:
        x, y = values(a, (3, 4)), values(b, (3, 4))
        for u in layouts(x):
            call(name, u, y)
            call(name, u, y[1:2])
            call(name, u, y[:, :1])
            call(name, y, u)
            call(name, y[0], u)
    for a, b, o in ["bbh", "iif", "iid", "iii", "llb", "ffd", "fdf", "ddd", "dde", "DDF", "DDd",
                    "LLl", "eee"]:
        for casting in ["same_kind", "unsafe"]:
            outs = [np.full(5, 7, o) for _ in range(ufunc.nout)]
            out = outs[0] if len(outs) == 1 else tuple(outs)
            call(name, values(a, 5), values(b, 5), out=out, casting=casting)
        for dt in "bidfeD":
            call(name, values(a, 5), values(b, 5), dtype=np.dtype(dt), casting="unsafe")
    mask = np.array([True, False, True, True, False])
    outs = [np.full((2, 5), 7, "d") for _ in range(ufunc.nout)]
    call(name, values("i", (2, 5)), values("i", 5), where=mask,
         out=outs[0] if len(outs) == 1 else tuple(outs), casting="unsafe")
    if ufunc.nout == 2:
        for t in "idf":
            call(name, values(t, 5), values(t, 5), out=(np.full(5, 7, t), None))
            call(name, values(t, 5), values(t, 5), out=(None, np.full(5, 7, t)))
            shared = np.zeros(6, t)
            call(name, values(t, 5), values(t, 5), out=(shared[:-1], shared[1:]))
    for shapes in [((3,), (4,)), ((2, 3), (2,)), ((0,), (1,)), ((0, 3), (3,)), ((2, 1), (1, 3))]:
        call(name, values("i", shapes[0]), values("d", shapes[1]))
        call(name, values("i", shapes[0]), values("i", shapes[1]))
    for t in ["U2", "V3", "i,f", "M8[s]"]:
        call(name, np.zeros(2, t), np.zeros(2, "d"))
    # In place, on either operand, and with operands that overlap.
    for t in "bBhHiIlLefdFD":
        for n in (3, 40):
            for k in (0, 1):
                ops = [values(t, n), values(t, n)]
                if ufunc.nout == 1:
                    try:
                        g.case(name, ufunc, *ops, out=ops[k], mutates=(k, "out"))
                    except np._core._exceptions._UFuncOutputCastingError:
                        pass
                else:
                    g.case(name, ufunc, *ops, out=(ops[k], ops[1 - k]), mutates=(0, 1, "out"))
            if ufunc.nout == 1:
                a = values(t, n + 1)
                g.case(name, ufunc, a[:-1], a[1:], out=a[1:], mutates=(0, 1, "out"))
                a = values(t, n + 1)
                g.case(name, ufunc, a[1:], a[:-1], out=a[1:], mutates=(0, 1, "out"))
                a = values(t, n)
                g.case(name, ufunc, a, a[::-1], out=a, mutates=(0, 1, "out"))
                a = values(t, n)
                g.case(name, ufunc, a, a[1], out=a, mutates=(0, "out"))

# What NumPy's own tests check, in test_umath.py and test_numeric.py.
info = {t: np.iinfo(t) for t in INTS}
for t in INTS:
    lo, hi = info[t].min, info[t].max
    edge = np.array([lo, lo + 1, -1 if lo else 0, 0, 1, hi - 1, hi], t)
    for name in BINARY:
        call(name, edge, edge[::-1].copy())
        call(name, edge, np.array(0, t))
        call(name, np.array(lo, t), np.array(-1 if lo else hi, t))
        call(name, np.array([lo] * 20, t), np.array([-1 if lo else hi] * 20, t))
        for d in [lo, hi, 100, 7, 1]:
            call(name, np.arange(lo, lo + 40, dtype=t), np.array(d, t))
            call(name, np.arange(hi - 40, hi, dtype=t), np.array(d, t))
            if lo:
                call(name, np.arange(-20, 20, dtype=t), np.array(-d if d != lo else d, t))
for t in "efd":
    tiny, big = np.finfo(t).tiny, np.finfo(t).max
    nan, inf = float("nan"), float("inf")
    pairs = [(0, 0), (1, 0), (inf, 0), (inf, inf), (nan, 0), (1, nan), (inf, 1), (1, inf),
             (-1, inf), (-0.0, 1), (0.0, -1), (4.4, 0.1), (big, tiny), (tiny, -big), (1.0, tiny)]
    for x, y in pairs:
        for name in BINARY:
            call(name, np.array(x, t), np.array(y, t))
            call(name, np.full(20, x, t), np.full(20, y, t))
for t in "FD":
    big = np.finfo(t).max
    for x in [1e-20 + 1e-20j, complex(big, big), complex(0, 0), complex(1, float("nan"))]:
        call("reciprocal", np.array([x], t))
        call("divide", np.array([x, x], t), np.array([x, 0], t))
        call("sign", np.array([x, -x], t))
g.save()
