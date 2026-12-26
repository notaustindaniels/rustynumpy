"""Golden cases for powers, shifts, bitwise operations, gcd and lcm.

`arith_ext` and `arith_ext_operators` hold calls on arrays, `arith_ext_kernels` plain numbers for
the loops themselves, which the test runs in many memory layouts and as reductions.
"""

import operator
import zlib

import golden
from golden import *  # must come before numpy
import numpy as np

INTEGERS = "bBhHiIlLqQ"
WIDTHS = "i1 u1 i2 u2 i4 u4 i8 u8".split()
BITWISE = ["bitwise_and", "bitwise_or", "bitwise_xor"]
BINARY = BITWISE + ["left_shift", "right_shift", "gcd", "lcm", "power"]
UFUNCS = {name: getattr(np, name) for name in BINARY + ["invert", "bitwise_count", "float_power"]}
FLAGS = {"divide by zero": 1, "overflow": 2, "underflow": 4, "invalid value": 8}


# --- loops ------------------------------------------------------------------------------


def flagged(fn, *args):
    """Result, and the floating point errors as bits."""
    bits = 0

    def note(kind, _):
        nonlocal bits
        bits |= FLAGS[kind]

    old = np.seterrcall(note)
    try:
        with np.errstate(all="call"):
            return fn(*args), bits
    finally:
        np.seterrcall(old)


def second_operands(op, dt, rng, n):
    """Shift counts, exponents, ... with a good share of the interesting ones."""
    y = sample(dt, n, rng)
    bits = dt.itemsize * 8
    if "shift" in op:
        near = rng.integers(0 if dt.kind == "u" else -3, bits + 3, n).astype(dt)
        y = np.where(rng.random(n) < 0.8, near, y)
    elif op == "power":
        # The magnitude of the smallest number is not positive.
        y = np.where(rng.random(n) < 0.7, rng.integers(0, 40, n).astype(dt), np.abs(y))
        y = np.where(y < 0, 5, y)
    return y.astype(dt)


def constants(op, dt):
    info = np.iinfo(dt)
    bits = dt.itemsize * 8
    if "shift" in op:
        values = [0, 1, 3, bits - 1, bits, info.max, -1, info.min]
    elif op == "power":
        return np.array([0, 1, 2, 3, 4, 7, 10, 64, info.max], dt)
    elif op in BITWISE:
        values = [0, 5, info.max, info.min, -1]
    else:
        values = [0, 1, 12, info.max, -6, info.min]
    return np.array(sorted({v for v in values if info.min <= v <= info.max}), dt)


def outcome(fn, *args):
    out, flags = flagged(fn, *args)
    return {"out": raw(out), "flags": flags}


def integer_records(rng):
    for code in WIDTHS:
        dt = np.dtype(code)
        v = special(dt)
        yield {"op": "invert", "x": raw(v), **outcome(np.invert, v)}
        x = sample(dt, 100, rng)
        for op in ["invert", "bitwise_count"]:
            yield {"op": op, "x": raw(x), **outcome(UFUNCS[op], x)}
            yield {"op": op, "x": raw(v), **outcome(UFUNCS[op], v)}
        for op in BINARY:
            fn = UFUNCS[op]
            pairs = np.repeat(v, len(v)), np.tile(v, len(v))
            if op == "power":
                pairs = [p[pairs[1] >= 0] for p in pairs]
            for a, b in [pairs, (x, second_operands(op, dt, rng, 100))]:
                yield {"op": op, "x": raw(a), "y": raw(b), **outcome(fn, a, b)}
            for c in constants(op, dt):
                yield {"op": op, "x": raw(x), "y": raw(c), **outcome(fn, x, c)}
            left = np.array([1, 0, 3, 100, np.iinfo(dt).min], dt) if op == "power" else v[-3:]
            b = second_operands(op, dt, rng, 100)
            for c in left:
                yield {"op": op, "x": raw(c), "y": raw(b), **outcome(fn, c, b)}
    # All pairs of bytes.
    for dt in [np.int8, np.uint8]:
        info = np.iinfo(dt)
        for op in BINARY:
            all_ = np.arange(info.min, info.max + 1).astype(dt)
            second = all_[all_ >= 0] if op == "power" else all_
            out = UFUNCS[op](np.repeat(all_, len(second)), np.tile(second, 256))
            yield {"op": op, "all_pairs_of": np.dtype(dt).str[1:], "crc": zlib.crc32(out.tobytes())}
    v = np.array([False, True] * 40 + [True] * 20)
    w = np.array([False, False, True, True] * 20 + [True] * 20)
    yield {"op": "invert", "x": raw(v), **outcome(np.invert, v)}
    for op in BITWISE:
        yield {"op": op, "x": raw(v), "y": raw(w), **outcome(UFUNCS[op], v, w)}
        for c in v[:2]:
            yield {"op": op, "x": raw(v), "y": raw(c), **outcome(UFUNCS[op], v, c)}
            yield {"op": op, "x": raw(c), "y": raw(v), **outcome(UFUNCS[op], c, v)}


def reduction_records(rng):
    for code in WIDTHS + ["b1", "f2", "f4", "f8", "c8", "c16"]:
        dt = np.dtype(code)
        ops = BINARY if dt.kind in "iu" else BITWISE if dt.kind == "b" else ["power"]
        for op in ops:
            for n in [1, 2, 3, 70, 150]:
                x = sample(dt, n, rng)
                if op == "power" and dt.kind in "iu":
                    x = rng.integers(0, 4, n).astype(dt)
                elif op == "power":
                    x = (rng.integers(1, 9, n) / 4).astype(dt)
                    if n > 3:
                        x[[7, 60]] = 0.5, -1
                elif "shift" in op:
                    x = rng.integers(0, 3, n).astype(dt)
                    x[0] = sample(dt, 1, rng)[0]
                elif op == "bitwise_and" and n < 100:
                    x |= dt.type(np.iinfo(dt).max // 3 * 2) if dt.kind != "b" else True
                elif op in ("gcd", "lcm"):
                    x = np.array([12, 24, 36, 60, 30, 0], dt)[rng.integers(0, 5 + (op == "gcd"), n)]
                fn = UFUNCS[op]
                record = {"op": op, "reduce": raw(x), **outcome(fn.reduce, x)}
                record["accumulate"] = raw(flagged(fn.accumulate, x)[0])
                yield record
        if dt.kind == "b":
            for op in BITWISE:
                for first in range(2):
                    x = np.full(130, first == 0)
                    x[0] = first
                    yield {"op": op, "reduce": raw(x), **outcome(UFUNCS[op].reduce, x),
                           "accumulate": raw(UFUNCS[op].accumulate(x))}
    for code in "i1 i2 i4 i8".split():
        for at in [1, 2, 5]:
            x = np.array([2, 1, 3, 1, 1, 1], code)
            x[at] = -1
            yield {"op": "power", "reduce": raw(x), "error": message(np.power.reduce, x)}


def message(fn, *args):
    try:
        fn(*args)
    except ValueError as e:
        return str(e)
    raise SystemExit("an error was expected")


# The exponents with short cuts, and neighbours.
EXPONENTS = [-1.0, -0.0, 0.0, 0.5, 1.0, 2.0, 3.0, -2.0, -0.5, 1.5, np.inf, -np.inf, np.nan]


def each_flags(fn, x, y):
    """One call for each pair, as arrays with one element: `y` stays a scalar if it is one."""
    outs, flags = [], []
    for i in range(len(x)):
        out, bits = flagged(fn, x[i:i + 1], y if y.ndim == 0 else y[i:i + 1])
        outs.append(out)
        flags.append(bits)
    return {"out": raw(np.concatenate(outs)), "each_flags": raw(np.array(flags, "u1"))}


def float_records(rng):
    for code in ["f2", "f4", "f8"]:
        dt = np.dtype(code)
        v = special(dt)
        a, b = np.repeat(v, len(v)), np.tile(v, len(v))
        ops = ["power"] + ["float_power"] * (code == "f8")
        big = np.abs(sample(dt, 100, rng))
        with np.errstate(all="ignore"):
            wide = (2.0 ** rng.uniform(-30, 30, 100)).astype(dt)
        exponents = rng.uniform(-6, 6, 100).astype(dt)
        for op in ops:
            fn = UFUNCS[op]
            yield {"op": op, "x": raw(a), "y": raw(b), **each_flags(fn, a, b)}
            for x, y in [(big, exponents), (wide, exponents), (big[:1], exponents[:1])]:
                yield {"op": op, "x": raw(x), "y": raw(y), **outcome(fn, x, y)}
            for c in np.array(EXPONENTS, dt):
                c = np.asarray(c)
                yield {"op": op, "x": raw(v), "y": raw(c), **each_flags(fn, v, c)}
                yield {"op": op, "x": raw(v), "y": raw(c), **outcome(fn, v, c)}
                for x in [wide, big]:
                    yield {"op": op, "x": raw(x), "y": raw(c), **outcome(fn, x, c)}
                yield {"op": op, "x": raw(c), "y": raw(exponents), **outcome(fn, c, exponents)}


def complex_records(rng):
    for code in ["c8", "c16"]:
        dt = np.dtype(code)
        v = special(dt)
        x = sample(dt, 100, rng)
        for op in ["power"] + ["float_power"] * (code == "c16"):
            fn = UFUNCS[op]
            y = (rng.normal(0, 2, 100) + 1j * rng.normal(0, 2, 100)).astype(dt)
            whole = rng.integers(-102, 103, 100).astype(dt)
            unit = (np.exp(1j * rng.uniform(0, 7, 100)) * rng.uniform(0.9, 1.1, 100)).astype(dt)
            for a, b in [(x, y), (unit, whole), (v, np.roll(v, 11)), (v, np.roll(v, 5))]:
                yield {"op": op, "x": raw(a), "y": raw(b), **each_flags(fn, a, b)}
            for c in [0, 1, 2, 3, 4, 5, 14, 99, 100, -1, -2, -3, -99, -100, 0.5, -0.5, 1j, -1j, 2 - 3j,
                      -1 + 1j, -7, 1 + 1j, np.nan, np.inf]:
                c = np.asarray(c, dt)
                yield {"op": op, "x": raw(v), "y": raw(c), **each_flags(fn, v, c)}
                yield {"op": op, "x": raw(unit), "y": raw(c), **outcome(fn, unit, c)}


def kernels():
    rng = np.random.default_rng(20260117)
    yield from integer_records(rng)
    yield from reduction_records(rng)
    yield from float_records(rng)
    yield from complex_records(rng)


golden.write_records("core", "arith_ext_kernels", kernels())


# --- calls ------------------------------------------------------------------------------

g = Golden("core", "arith_ext", duplicates="skip")
rng = g.rng
NUMBERS = "?" + INTEGERS + "efdgFDG"


def call(op, *args, **kwargs):
    chars = [getattr(a, "dtype", np.dtype(type(a))).char for a in args]
    if "g" in chars and ("F" in chars or "D" in chars):
        return  # `complex128` in the port, where long doubles are doubles
    if "power" in op and not {"g", "G"}.isdisjoint(chars) and len(set(chars)) > 1:
        return  # the loop for doubles in the port, because it comes first
    mutates = ("out",) if kwargs.get("out") is not None else ()
    try:
        g.case(op, UFUNCS[op], *args, mutates=mutates, **kwargs)
    except Unencodable as e:
        if "longdouble" not in str(e):
            raise


def small(dtype, shape):
    """Whole numbers whose powers are exact in every type but the narrow integers."""
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return rng.integers(0, 2, shape).astype(dt)
    a = np.asarray(rng.integers(0, 5, shape)).astype(dt)
    if dt.kind == "c":
        a = a + 1j * np.asarray(rng.integers(-2, 3, shape))
    return np.asarray(a).astype(dt)


def filled(dtype, shape):
    return np.full(shape, 77 if dtype != "?" else True, dtype)


# Special values, broadcast against each other.
for dtype in "?" + INTEGERS:
    v = special(dtype)
    for op in BINARY:
        w = v[v >= 0] if op == "power" and dtype != "?" else v
        call(op, v[:, None], w)
        call(op, v, w[:, None])
    call("invert", v)
    call("bitwise_count", v)
for dtype in "efd":
    v = special(dtype)
    for op in ["power", "float_power"]:
        call(op, v[:, None], v)
        call(op, v, v[:, None])
        call(op, v, v[::-1])
v = np.array([0, 1, 2, -2, 0.5, 4, 1024, np.inf, -np.inf, np.nan], "g")
for w in [0, 1, 2, -1, -2, np.inf]:
    call("power", v, np.longdouble(w))
    call("float_power", v, np.longdouble(w))
for dtype in "FD":
    v = special(dtype)[::3]
    for op in ["power", "float_power"]:
        call(op, v[:, None], v)
v = np.array([0, 1, 1j, 2 - 1j, -4], "G")
for w in [0, 1, 2, 3, 4]:
    call("power", v, np.clongdouble(w))
    call("float_power", v, np.clongdouble(w))

# Every pair of types.
for a in NUMBERS:
    for op in ["invert", "bitwise_count"]:
        call(op, small(a, 3))
        call(op, small(a, ()))
    for b in NUMBERS:
        for op in BINARY + ["float_power"]:
            if op in ["power", "bitwise_and", "left_shift", "gcd", "float_power"] or rng.random() < 0.2:
                call(op, small(a, 3), small(b, 3))
for a in ["U2", "S2", "M8[s]", "m8[s]", "i,i"]:
    for op in ["power", "gcd", "left_shift", "bitwise_and", "float_power"]:
        if (op, a) != ("gcd", "m8[s]"):
            call(op, np.zeros(2, a), 2)
    call("invert", np.zeros(2, a))
    call("bitwise_count", np.zeros(2, a))

# Plain numbers.
WEAK = [0, 1, 2, 3, 7, 8, 64, 255, -1, -3, 2**31, 2**63, 2**70, 0.5, 2.0, -1.0, 2.5, 1 + 1j, True]
for dtype in NUMBERS:
    x = small(dtype, 4)
    for op in BINARY + ["float_power"]:
        for w in WEAK:
            if op in ["power", "left_shift"] or rng.random() < 0.3:
                call(op, x, w)
            if op in ["power", "right_shift"] or rng.random() < 0.3:
                call(op, w, x)
for op in BINARY + ["float_power"]:
    for a, b in [(2, 3), (2, -1), (2.0, -1), (2, 0.5), (True, True), (1j, 2), (0, 0), (2**63, 1)]:
        call(op, a, b)
for w in [5, -7, 0, True, 2**63, 1.5]:
    call("invert", w)
    call("bitwise_count", w)

# Negative exponents: the error comes after the elements before it, and other rows are done.
for dtype in "bhilq":
    for at in [0, 1, 3]:
        x, y = np.arange(4, dtype=dtype), np.array([2, 0, 3, 1], dtype)
        y[at] = -1
        call("power", x, y)
        call("power", x, y, out=filled(dtype, 4))
        call("power", x, y, out=filled(dtype, 4), where=np.array([True, False, True, True]))
        call("power", x[::-1], y[::-1], out=filled(dtype, (4, 2))[:, 1])
    call("power", x, dt := np.dtype(dtype).type(-1), out=filled(dtype, 4))
    call("power", np.zeros(0, dtype), dt)
    call("power", np.zeros((0, 3), dtype), np.array([-1, 1, -2], dtype))
    call("power", dt, dt)
    call("power", np.ones(3, dtype), dt)
    y = np.ones((3, 40), dtype)
    y[1, 5] = -2
    mask = np.ones((3, 40), bool)
    mask[:, 30] = False
    call("power", np.full((3, 40), 3, dtype), y, out=filled(dtype, (3, 40)), where=mask)
    call("power", np.full((3, 40), 3, dtype), y.T.copy().T, out=filled(dtype, (3, 40)), where=mask)

# Layouts, `out=`, `where=`, `casting=`, `dtype=`, overlap.
for op, dtype in [("power", "i"), ("power", "d"), ("power", "e"), ("power", "F"), ("gcd", "h"),
                  ("lcm", "Q"), ("left_shift", "b"), ("right_shift", "l"), ("bitwise_xor", "B"),
                  ("bitwise_and", "?"), ("bitwise_or", "I"), ("float_power", "d")]:
    x, y = small(dtype, (3, 4)), small(dtype, (3, 4))
    for a in layouts(x):
        call(op, a, y)
        call(op, y, a)
        call(op, a, np.dtype(dtype).type(1))
        call(op, a, y, out=filled(dtype, (3, 4)))
    for out in layouts(filled(dtype, (3, 4)), skip=["broadcast"]):
        call(op, x, y, out=out)
        call(op, x, y, out=out, where=x > 1)
    call(op, x, y, out=filled("d", (3, 4)))
    call(op, x, y, out=filled("b", (3, 4)))
    call(op, x, y, out=filled("b", (3, 4)), casting="unsafe")
    call(op, x, y, out=filled(dtype, (4, 4)))
    call(op, x, y[:2])
    call(op, x.T, y)
    for order in "CFAK":
        call(op, x.T, y.T.copy(), order=order)
    for kind in "idlOF":
        if kind != "O":
            call(op, x, y, dtype=np.dtype(kind))
            call(op, x, y, dtype=np.dtype(kind), casting="unsafe")
    line = small(dtype, 12)
    call(op, line[:-1], line[1:], out=line[1:])
    line = small(dtype, 12)
    call(op, line[1:], line[:-1], out=line[1:])
    line = small(dtype, 12)
    call(op, line[:-1], line[:1], out=line[1:])
for op in ["invert", "bitwise_count"]:
    for dtype in "b?Hl":
        if (op, dtype) == ("bitwise_count", "?"):
            continue
        x = sample(dtype, (3, 4), rng)
        for a in layouts(x):
            call(op, a)
        call(op, x, out=filled("l", (3, 4)))
        call(op, x, out=filled("b", (3, 4)))
        call(op, x, out=filled("B", (3, 4)), where=x > 1)
        call(op, x, out=filled("d", (3, 4)))

# Errors of conversions in the buffers belong to the loop, and `left_shift` forgets some of them.
for op in ["left_shift", "right_shift", "bitwise_or", "gcd", "power"]:
    for dtype in INTEGERS:
        x = np.ones((5, 20))
        x[3, 3] = np.nan
        call(op, x, np.ones((5, 20)), dtype=np.dtype(dtype), casting="unsafe")

# Whether the exponent has step 0, and with it the sign of the roots here, depends on how NumPy
# divides a call into runs and what it copies to its buffer.


def small_buffer(*args, **kwargs):
    old = np.setbufsize(16)
    try:
        return np.power(*args, **kwargs)
    finally:
        np.setbufsize(old)


ROOTS = [((3, 40), (3, 1)), ((40, 3), (40, 1)), ((2, 3), (2, 1)), ((2, 3), (1, 3)), ((2, 3), (1, 1)),
         ((5, 7, 3), (5, 7, 1)), ((5, 7, 3), (5, 1, 1)), ((5, 7, 3), (7, 1)), ((5, 7, 3), (5, 1, 3)),
         ((1, 30), (4, 1)), ((30, 1), (1, 4)), ((3, 1), (3, 4)), ((1,), (3, 1)), ((), (3, 4))]
for shape, other in ROOTS:
    for dtype in "fd":
        x = np.where(rng.random(shape) < 0.5, -0.0, -np.inf).astype(dtype)
        y = np.full(other, 0.5, dtype)
        full = np.broadcast_shapes(shape, other)
        mask = rng.random(full) < 0.8
        views = [x, x.copy("F"), np.repeat(x, 2, 0)[::2] if shape else x, x.astype("e"),
                 x[..., ::-1] if shape else x]
        for v in views:
            for out in [None, filled(dtype, full), filled(dtype, full + (2,))[..., 0]]:
                call("power", v, y, out=out)
                g.case("power small buffer", small_buffer, v, y, out=out,
                       mutates=("out",) if out is not None else ())
        call("power", x, y, out=filled(dtype, full), where=mask)
        for order in "CF":
            call("power", x, y, order=order)

# The strides of new outputs with axes of length 1 or 0.
for shape, other in [((1,), (3, 1)), ((1,), (3, 1, 1)), ((2,), (3, 1, 2)), ((1,), (3, 1, 2, 1)),
                     ((1, 3), (1, 1)), ((0, 1), (1, 3)), ((2, 1, 4), (1, 1, 1))]:
    for order in "CFAK":
        for dtype in "id":
            call("power" if dtype == "d" else "bitwise_xor", np.ones(shape, "i"), np.ones(other, "i"),
                 dtype=np.dtype(dtype), order=order)

# From NumPy's tests.
call("power", np.array([15, 15], "i8"), np.array([15, 15], "i8"))
call("power", np.array([1, 2, 3], np.int16), 2.0)
call("power", np.array([1, 2, 3], np.int16), 2.00001)
call("power", np.array([1, 2, 3], np.int16), np.array([[[2]]]))
call("power", 1.5, 2.8, dtype=np.dtype(np.intp))
call("power", 1.5, 2.8, dtype=np.dtype(np.intp), casting="unsafe")
call("power", np.array([[1, 2], [3, 4]]), np.array([2, 3]), out=filled("l", (2, 2)),
     where=np.array([[False, True], [True, False]]))
for dt in "fd":
    call("power", np.array([1, 1, 2, 2, -2, -2, np.inf, -np.inf], dt),
         np.array([np.inf, -np.inf] * 4, dt))
    call("power", np.array([0, 1.1, 2, 12e12, -10.0, np.inf, -np.inf], dt), 2.0)
    call("power", np.array([0, 1.1, 2, 12e12], dt), 0.5)
    # The short cuts do not apply to an array with one element.
    call("power", np.array([-np.inf, -0.0], dt), 0.5)
    call("power", np.array([-np.inf], dt), np.array([0.5], dt))
    call("power", np.array([[-np.inf]], dt), np.array([[0.5]], dt))
    call("power", np.array([[-np.inf, 1.0]], dt), np.array([[0.5]], dt))
    call("float_power", np.array([-np.inf, -0.0], dt), 0.5)
for z in [complex(0, np.inf), complex(1, np.inf)]:
    for n in [1, 2, 3]:
        call("power", np.array([z]), n)
zero = np.array([0j])
for p in [0.33, 0.5, 1, 1.5, 2, 3, 6.6, 0, 1j, 1 + 4j, 2 - 3j, -1 + 1j, -2 - 3j, -7 + 0j, -1j]:
    call("power", zero, p)
    call("power", zero, -p)
z = np.array([1 + 2j, 2 + 3j, 3 + 4j])
for p in [0, 1, 2, 3, 4, -1, -2, -3, 0.5, 14]:
    call("power", z, p)
big = np.iinfo(np.int32).max // 11
call("lcm", np.int32(2 * big), np.int32(5 * big))
for dt in "bhilq":
    low = np.dtype(dt).type(np.iinfo(dt).min)
    q = np.dtype(dt).type(-(int(low) // 4))
    for a, b in [(low, q), (low, -q), (q, low), (-q, low), (low, low), (low, np.dtype(dt).type(0))]:
        call("gcd", a, b)
        call("lcm", a, b)
call("gcd", 0.3, 0.4)
call("lcm", 0.3, 0.4)
call("gcd", 2**100, 3**100)
call("gcd", 4, float("inf"))
x = np.arange(6)
call("gcd", x, 20)
call("lcm", x, 20)
for dt in INTEGERS:
    bits = np.iinfo(dt).bits
    counts = np.arange(0, min(bits + 3, 127), dtype=dt)
    for value in [1, 5, -1, np.iinfo(dt).min]:
        if value >= 0 or np.dtype(dt).kind == "i":
            call("left_shift", np.dtype(dt).type(value), counts)
            call("right_shift", np.dtype(dt).type(value), counts)
for value in [-(2**63), -1, 1, 2**62]:
    call("power", 1, np.array([value, 1]))
g.save()

# Dtypes of other packages.
g = Golden("core", "arith_ext_objects")
for w in [2**70, -(2**70)]:
    call("invert", w)
    call("bitwise_count", w)
v = np.array([2**100 * 3**5, 12, 0, -20], object)
w = np.array([2**100 * 5**7, 18, 7, 6], object)
for op in BINARY[:3] + ["gcd", "lcm"]:
    call(op, v, w)
    call(op, v, 6)
    call(op, 2**100, 3**100, dtype=np.dtype("O"))
for op in ["power", "left_shift", "right_shift"]:
    call(op, v, np.array([0, 1, 2, 3], object))
    call(op, v, np.arange(4))
call("power", np.array([2, 3], object), -1)
call("power", np.array([2.0, 3], object), 0.5)
call("gcd", np.array([np.inf], object), 1)
call("invert", v)
call("bitwise_count", v)
g.save()
g = Golden("core", "arith_ext_times")
v = np.array([12, 18, -5, "NaT"], "m8[s]")
for op in BINARY:
    for a, b in [(v, 2), (2, v), (v, v), (v, v.astype("m8[ms]")), (v, v.astype("M8[s]"))]:
        call(op, a, b)
call("invert", v)
call("bitwise_count", v)
g.save()

# --- operators ----------------------------------------------------------------------------

# The operator `**` calls `square`, `reciprocal` or `sqrt` for some exponents: these are in a file
# of their own.
g = Golden("core", "arith_ext_operators", duplicates="skip")
short = Golden("core", "arith_ext_short_cuts", duplicates="skip")
OPERATORS = {"<<": operator.lshift, ">>": operator.rshift, "&": operator.and_, "|": operator.or_,
             "^": operator.xor}
IN_PLACE = {"<<=": operator.ilshift, ">>=": operator.irshift, "&=": operator.iand,
            "|=": operator.ior, "^=": operator.ixor}


def in_place(fn):
    def run(a, b):
        fn(a, b)
    return run


for dtype in "?" + INTEGERS:
    x, y = sample(dtype, 5, g.rng), sample(dtype, 5, g.rng)
    g.case("!", operator.invert, x)
    for name, fn in OPERATORS.items():
        g.case(name, fn, x, y)
        g.case(name, fn, x, 3)
        g.case(name, fn, 5, x)
        g.case(name, fn, True, x)
    for name, fn in IN_PLACE.items():
        if dtype != "?" or name[0] in "&|^":
            g.case(name, in_place(fn), x.copy(), y, mutates=0)
            g.case(name, in_place(fn), x.copy(), True, mutates=0)
        if dtype != "?":
            g.case(name, in_place(fn), x.copy(), 1, mutates=0)

EXPONENTS = [0, 1, 2, 3, -1, -2, 0.5, 2.0, -1.0, 0.0, 1.0, -0.5, 1.5, 2 + 0j, 0.5 + 0j, True, 2**70,
             np.int64(2), np.float64(0.5), np.float32(-1), np.array([2, 2]), np.array(0.5),
             np.array([-1.0])]


SHORT_CUTS = {2: " square", -1: " reciprocal", 0.5: " sqrt"}


def replaced(x, e):
    num = x.dtype
    if type(e) is int:
        return e == 2 or e == -1 and num.kind in "fc"
    return type(e) is float and e == 0.5 and num.kind in "fc"


for dtype in NUMBERS + "m":
    dt = np.dtype("m8[s]" if dtype == "m" else dtype)
    values = {"f": [1.5, 0.0, -4.0, np.inf, np.nan, 65504.0], "c": [1.5 + 2j, 0j, -4.0, 1e30 - 1e30j]}
    x = np.array(values.get(dt.kind, [3, 0, 2, 100]))[:2 if dtype in "gG" else None].astype(dt)
    if dtype in "gG":
        x[0] = 2
    for e in EXPONENTS:
        if getattr(e, "ndim", 0) and e.size == 2:
            e = np.resize(e, x.shape)
        target, by = (short, SHORT_CUTS[e]) if replaced(x, e) else (g, "")
        base = x.copy()
        if by == " square" and dt.kind == "c":
            base[3:] = 1e30  # the square of 1e30-1e30j depends on the CPU
        for name, fn, kw in [("**" + by, operator.pow, {}),
                             ("**=" + by, in_place(operator.ipow), {"mutates": 0})]:
            if dtype in "gG" and target is g:
                continue  # as above
            try:
                target.case(name, fn, base.copy(), e, **kw)
            except Unencodable as error:
                if "longdouble" not in str(error):
                    raise
for x in [np.array(3.0), np.array(3), np.zeros((0, 2)), np.arange(6.0).reshape(2, 3).T]:
    short.case("** square", operator.pow, x, 2)
    g.case("**", operator.pow, x, 3)
short.case("** square", operator.pow, np.array(["a"]), 2)
g.case("**", operator.pow, np.array(["a"]), 3)
g.save()
short.save()
