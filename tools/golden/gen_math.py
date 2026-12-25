"""Golden records for the scalar mathematics of `crates/math` (package F-math).

Every ufunc is called once per element, on four copies of it, so that the floating point
errors can be attributed to the element and special paths for zero strides are avoided.
Bulk data is stored as one CRC-32 per block of 256 results; the inputs of those cases
are recomputed by the test.
"""

import ctypes
import zlib

import golden  # must come before numpy
import numpy as np

BLOCK = 256
_raised = 0


def _record_error(_kind, flags):
    global _raised
    _raised = flags


np.seterrcall(_record_error)


def quiet(a):
    """Canonical NaNs: which NaN a function returns is not specified."""
    a = np.array(a)
    if a.dtype.kind == "c":
        parts = a.view(a.real.dtype)
        parts[np.isnan(parts)] = np.nan
    elif a.dtype.kind == "f":
        a[np.isnan(a)] = np.nan
    return a


def call(f, *args):
    """Results of `f` for every element (a tuple if it has several) and the errors raised."""
    global _raised
    args = [np.repeat(np.asarray(a), 4).reshape(-1, 4) for a in args]
    n = len(args[0])
    with np.errstate(all="ignore"):
        probe = f(*[a[:1] for a in args])
    many = isinstance(probe, tuple)
    outs = [np.empty((n, 4), p.dtype) for p in (probe if many else (probe,))]
    flags = np.zeros(n, np.uint8)
    with np.errstate(all="call"):
        for i, row in enumerate(zip(*args)):
            _raised = 0
            f(*row, out=tuple(o[i] for o in outs))
            flags[i] = _raised
    outs = [quiet(o[:, 0]) for o in outs]
    return (tuple(outs) if many else outs[0]), flags


def cast(a, dtype):
    """`a.astype(dtype)` with the errors of every element; keeps NaN payloads."""
    global _raised
    flags = np.zeros(len(a), np.uint8)
    out = np.empty(len(a), dtype)
    with np.errstate(all="call"):
        for i in range(len(a)):
            _raised = 0
            out[i : i + 1] = a[i : i + 1].astype(dtype)
            flags[i] = _raised
    return out, flags


def digest(a):
    a = np.ascontiguousarray(a)
    blocks = [zlib.crc32(a[i : i + BLOCK].tobytes()) for i in range(0, len(a), BLOCK)]
    return golden.raw(np.array(blocks, np.uint32))


# --- inputs -------------------------------------------------------------------


def splitmix(seed, n):
    """The same generator as in the test."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


UINT = {"f2": np.uint16, "f4": np.uint32, "f8": np.uint64}


def bulk(t, kind, seed, n):
    """Reproducible inputs: `bits` any number, `near` exponents around that of 1,
    `coarse` multiples of 1/8 up to 128 in magnitude."""
    bits, mant, bias, spread = {
        "f2": (16, 10, 15, 6), "f4": (32, 23, 127, 12), "f8": (64, 52, 1023, 20)
    }[t]
    z = splitmix(seed, n)
    if kind == "coarse":
        return (((z >> np.uint64(20)) % np.uint64(2049)).astype(np.int64) - 1024).astype(t) / np.dtype(t).type(8)
    b = z >> np.uint64(64 - bits)
    if kind == "near":
        exp = (z & np.uint64(0xFFFF)) % np.uint64(2 * spread + 1) + np.uint64(bias - spread)
        b = b & np.uint64(1 << bits - 1 | (1 << mant) - 1) | exp << np.uint64(mant)
    return quiet(b.astype(UINT[t]).view(t))


def special(t):
    info = np.finfo(t)
    one = np.dtype(t).type(1)
    tiny, sub, eps, big = info.tiny, info.smallest_subnormal, info.eps, info.max
    with np.errstate(all="ignore"):
        positive = np.array(
            [0, sub, 3 * sub, tiny - sub, tiny, tiny * 1.5, eps, 1 - eps / 2, 1, 1 + eps, 0.5, 2,
             1.5, 2.5, 3, big / 4, big / 2, big, np.inf], dtype=t)
    return np.concatenate([positive, -positive, np.array([np.nan], t)])


def interesting(t, rng, n):
    """Arguments for functions of one variable."""
    values = [
        special(t),
        np.arange(-9.5, 10, 0.5),
        np.pi * np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 100, 1e5]),
        # Where exp, sinh, cosh, expm1 and exp2 overflow or underflow.
        [709.7, 709.79, 710.4, 710.48, -708.3, -708.5, -745.1, -745.2, 88.7, 88.73, 89.4, 89.42,
         -87.3, -87.4, -103.9, -104, 1023.9, 1024, 127.9, 128, -1022, -1022.5, -1074, -1075.5,
         -126, -126.5, -149, -150.5, 11.08, 11.1, -16.6, -17.4, 15.9, 16, -24, -25.5],
        2.0 ** np.array([22, 23, 24, 51, 52, 53]) + 0.5,
        2.0 ** np.array([22, 23, 24, 51, 52, 53]) + 1.5,
        bulk(t, "bits", 1, n // 4),
        rng.uniform(-1, 1, n // 4),
        rng.normal(0, 30, n // 4),
        1 + rng.normal(0, 0.01, n // 8),
        np.exp(rng.uniform(-60, 60, n // 8)) * rng.choice([-1, 1], n // 8),
    ]
    with np.errstate(all="ignore"):
        return np.concatenate([np.asarray(v).astype(t) for v in values])


def pairs(values):
    a, b = np.meshgrid(values, values, indexing="ij")
    return a.ravel(), b.ravel()


# --- half precision -----------------------------------------------------------


def half_boundaries(t):
    """For every half its value, the midpoint to the next one and the neighbours of that."""
    h = np.arange(0x7C00)
    exp, sig = h >> 10, h & 0x3FF
    value = np.where(exp == 0, sig * 2.0**-24, (1024 + sig) * 2.0 ** (exp - 25.0))
    mid = value + np.where(exp == 0, 2.0**-25, 2.0 ** (exp - 26.0))
    mid = mid.astype(t)
    x = np.stack([value.astype(t), np.nextafter(mid, t(0)), mid, np.nextafter(mid, t(np.inf))], 1)
    return np.stack([x, -x], 2).ravel()


def half_records():
    every = np.arange(65536, dtype=np.uint16).view(np.float16)
    for t in ("f4", "f8"):
        out, flags = cast(every, t)
        assert not flags.any()
        yield {"op": "from_half", "t": t, "crc": digest(out)}
        x = half_boundaries(np.dtype(t).type)
        out, flags = cast(x, "f2")
        yield {"op": "boundaries", "t": t, "crc": digest(out), "flags": digest(flags)}
        x = splitmix(7, 40000) >> np.uint64(64 - 8 * np.dtype(t).itemsize)
        out, flags = cast(x.astype(UINT[t]).view(t), "f2")
        yield {"op": "random_bits", "t": t, "crc": digest(out), "flags": digest(flags)}
        x = bulk(t, "near", 8, 40000)
        out, flags = cast(x, "f2")
        yield {"op": "near", "t": t, "crc": digest(out), "flags": digest(flags)}
    for t in ("i8", "u8"):
        z = splitmix(9, 4000)
        x = (z >> (z % np.uint64(64))).astype(t)
        edge = np.array([0, 1, 65504, 65519, 65520, 65535, 65536, 2**24 + 1, 2**63 - 1]).astype(t)
        x = np.concatenate([edge, x] if t == "u8" else [edge, -edge, x, -x, [-(2**63)]]).astype(t)
        out, flags = cast(x, "f2")
        yield {"op": "integer", "t": t, "x": golden.raw(x), "r": golden.raw(out), "flags": golden.raw(flags)}

    for name, f in UNARY.items():
        out, flags = call(f, every)
        yield {"op": name, "crc": digest(out), "flags": digest(flags)}
    for name, f in {"signbit": np.signbit, "isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite}.items():
        yield {"op": name, "crc": digest(f(every))}
    for name, f in TWO_RESULTS.items():
        (a, b), flags = call(f, every)
        yield {"op": name, "crc": digest(a), "crc2": digest(b), "flags": digest(flags)}
    yield from binary_records("f2")


# --- real functions -----------------------------------------------------------

UNARY = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh,
    "acosh": np.arccosh, "atanh": np.arctanh, "exp": np.exp, "exp2": np.exp2, "expm1": np.expm1,
    "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p, "cbrt": np.cbrt,
    "sqrt": np.sqrt, "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc, "rint": np.rint,
    "square": np.square, "reciprocal": np.reciprocal, "deg2rad": np.deg2rad,
    "rad2deg": np.rad2deg, "spacing": np.spacing, "sign": np.sign, "absolute": np.absolute,
    "negative": np.negative,
}  # fmt: skip
TWO_RESULTS = {"frexp": np.frexp, "modf": np.modf}

# Everything here is exact arithmetic on every platform.
EXACT_BINARY = {
    "add": np.add, "subtract": np.subtract, "multiply": np.multiply, "divide": np.divide,
    "fmod": np.fmod, "remainder": np.remainder, "floor_divide": np.floor_divide,
    "heaviside": np.heaviside, "copysign": np.copysign, "nextafter": np.nextafter,
    "maximum": np.maximum, "minimum": np.minimum, "fmax": np.fmax, "fmin": np.fmin,
}  # fmt: skip
LIBM_BINARY = {
    "atan2": np.arctan2, "hypot": np.hypot, "pow": np.power, "logaddexp": np.logaddexp,
    "logaddexp2": np.logaddexp2,
}  # fmt: skip
COMPARE = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}


def binary_records(t):
    """Two arguments: all pairs of special values, then bulk data."""
    x, y = pairs(special(t))
    ops = EXACT_BINARY | (LIBM_BINARY if t == "f2" else {})
    for kind in ("special", "bits", "near", "coarse"):
        if kind != "special":
            x, y = bulk(t, kind, 11, 8192), bulk(t, kind, 12, 8192)
        for name, f in ops.items():
            out, flags = call(f, x, y)
            yield {"op": name, "kind": kind, "crc": digest(out), "flags": digest(flags)}
        (q, r), flags = call(np.divmod, x, y)
        yield {"op": "divmod", "kind": kind, "crc": digest(q), "crc2": digest(r), "flags": digest(flags)}
        exps = (splitmix(13, len(x)) % np.uint64(4096)).astype(np.int64) - 2048
        for name, e in {"ldexp": exps.astype(np.int32) // 16, "ldexp_i64": exps * 2**24}.items():
            out, flags = call(np.ldexp, x, e)
            yield {"op": name, "kind": kind, "crc": digest(out), "flags": digest(flags)}
        if t == "f2":
            for name, f in COMPARE.items():
                yield {"op": name, "kind": kind, "crc": digest(f(x, y))}


def real_records(t, n):
    rng = np.random.default_rng(20250101)
    x = interesting(t, rng, n)
    yield {"op": "input", "x": golden.raw(x)}
    for name, f in UNARY.items():
        out, flags = call(f, x)
        yield {"op": name, "r": golden.raw(out), "flags": golden.raw(flags)}
    # These two are not ufuncs; the definitions are those of `npymath`.
    kind = np.dtype(t).type
    with np.errstate(all="ignore"):
        yield {"op": "exp2_1m", "r": golden.raw(quiet(np.expm1(kind(np.log(2)) * x)))}
        yield {"op": "log2_1p", "r": golden.raw(quiet(kind(np.log2(np.e)) * np.log1p(x)))}
    for name, f in TWO_RESULTS.items():
        (a, b), flags = call(f, x)
        yield {"op": name, "r": golden.raw(a), "r2": golden.raw(b), "flags": golden.raw(flags)}
    yield from binary_records(t)
    # The remaining functions depend on the C library.
    a, b = pairs(special(t))
    m = n // 2
    near = 2.0 ** rng.uniform(-6, 6, (2, m)) * rng.choice([-1, 1], (2, m))
    x = np.concatenate([a, bulk(t, "bits", 21, m), near[0].astype(t), bulk(t, "coarse", 22, m)])
    y = np.concatenate([b, bulk(t, "bits", 23, m), near[1].astype(t), bulk(t, "coarse", 24, m)])
    yield {"op": "input2", "x": golden.raw(x), "y": golden.raw(y)}
    for name, f in LIBM_BINARY.items():
        out, flags = call(f, x, y)
        yield {"op": name, "r": golden.raw(out), "flags": golden.raw(flags)}


def limit_records():
    for t in ("f2", "f4", "f8"):
        i = np.finfo(t)
        ints = ("bits", "nmant", "nexp", "iexp", "minexp", "maxexp", "machep", "negep", "precision")
        reals = ("resolution", "eps", "epsneg", "smallest_normal", "smallest_subnormal", "max", "min")
        yield {"op": "finfo", "t": t} | {k: int(getattr(i, k)) for k in ints} | {
            k: golden.raw([getattr(i, k)], t) for k in reals
        }


# --- integers -----------------------------------------------------------------


def integer_records():
    for t in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"):
        info = np.iinfo(t)
        bits = info.bits
        edges = [0, 1, 2, 3, 6, 12, bits - 1, bits, bits + 1, info.max, info.max - 1, info.max // 2,
                 info.min, info.min + 1, -1, -2, -bits]  # fmt: skip
        edges = np.array([e for e in edges if info.min <= e <= info.max], dtype=t)
        x, y = pairs(edges)
        a, b = splitmix(31, 1000), splitmix(32, 1000)
        x = np.concatenate([x, a.astype(t), (a >> np.uint64(58)).astype(t), a.astype(t)])
        y = np.concatenate([y, b.astype(t), (b >> np.uint64(58)).astype(t), (b >> np.uint64(58)).astype(t)])
        yield {
            "t": t,
            "x": golden.raw(x),
            "y": golden.raw(y),
            "gcd": golden.raw(np.gcd(x, y)),
            "lcm": golden.raw(np.lcm(x, y)),
            "lshift": golden.raw(np.left_shift(x, y)),
            "rshift": golden.raw(np.right_shift(x, y)),
            "popcount": golden.raw(np.bitwise_count(x)),
        }


# --- complex functions --------------------------------------------------------

COMPLEX_UNARY = {
    "exp": np.exp, "exp2": np.exp2, "expm1": np.expm1, "log": np.log, "log2": np.log2,
    "log10": np.log10, "log1p": np.log1p, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos,
    "tan": np.tan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asin": np.arcsin,
    "acos": np.arccos, "atan": np.arctan, "asinh": np.arcsinh, "acosh": np.arccosh,
    "atanh": np.arctanh, "sign": np.sign, "rint": np.rint,
}  # fmt: skip
COMPLEX_EXACT_UNARY = {"absolute": np.absolute, "square": np.square, "reciprocal": np.reciprocal,
                       "conjugate": np.conjugate, "negative": np.negative}  # fmt: skip
COMPLEX_EXACT_BINARY = {
    "add": np.add, "subtract": np.subtract, "multiply": np.multiply, "divide": np.divide,
    "maximum": np.maximum, "minimum": np.minimum, "fmax": np.fmax, "fmin": np.fmin,
} | COMPARE  # fmt: skip


def zip_complex(re, im):
    z = np.empty(len(re), np.result_type(re.dtype, np.complex64))
    z.real, z.imag = re, im
    return z


def divide_flags(x, y, out, flags):
    """Errors of `np.divide` without those of its compiler.

    GCC vectorises the loop in the x86-64 wheels: it computes both the sum and the difference
    of two products and drops one of each, which can report an overflow that is not part of
    the algorithm. Here the steps of the algorithm are evaluated one by one.
    """
    global _raised
    result = flags.copy()
    big = np.finfo(x.real.dtype).max / 4
    with np.errstate(all="ignore"):
        suspicious = (flags & 2 != 0) & (np.maximum(abs(x.real), abs(x.imag)) > big)
    for i in np.flatnonzero(suspicious & np.isfinite(out)):
        a, b, one = x[i], y[i], y.real.dtype.type(1)
        errors = 0

        def note(_kind, f):
            nonlocal errors
            errors |= f

        with np.errstate(all="call", call=note):
            if abs(b.real) >= abs(b.imag):
                ratio = b.imag / b.real
                scale = one / (b.real + b.imag * ratio)
                re, im = (a.real + a.imag * ratio) * scale, (a.imag - a.real * ratio) * scale
            else:
                ratio = b.real / b.imag
                scale = one / (b.imag + b.real * ratio)
                re, im = (a.real * ratio + a.imag) * scale, (a.imag * ratio - a.real) * scale
        assert (re, im) == (out[i].real, out[i].imag)
        assert errors | 2 == flags[i]
        result[i] = errors
    return result


def complex_special(t):
    """Signed zeros, one, infinities and NaN, plus values at the ends of the range."""
    base = np.array([0.0, -0.0, 1, -1, np.inf, -np.inf, np.nan], t)
    info = np.finfo(t)
    more = np.array([info.smallest_subnormal, -info.tiny, info.eps / 8, 0.75, -2, 20,
                     info.max / 3, -info.max], t)  # fmt: skip
    return np.concatenate([base, more])


def complex_records(t, n):
    rng = np.random.default_rng(20250102)
    real = t(0).real.dtype
    grid = pairs(complex_special(real))
    m = n // 6
    sign = lambda: rng.choice([-1, 1], m)  # noqa: E731
    limit = np.log(np.finfo(real).max)
    angle = rng.uniform(-np.pi, np.pi, m)
    parts = [
        grid,
        (bulk(real.str[1:], "bits", 41, m), bulk(real.str[1:], "bits", 42, m)),
        rng.normal(0, 2, (2, m)),
        2.0 ** rng.uniform(-30, 30, (2, m)) * np.stack([sign(), sign()]),
        # Around the unit circle and the branch points.
        ((1 + rng.normal(0, 1e-3, m)) * np.cos(angle), np.sin(angle)),
        (sign() + rng.normal(0, 1e-4, m), rng.normal(0, 1e-4, m)),
        (rng.uniform(-1.02, 1.02, m) * limit, rng.uniform(-10, 10, m)),
    ]
    with np.errstate(all="ignore"):
        z = zip_complex(*[np.concatenate([np.asarray(p[i]).astype(real) for p in parts]) for i in (0, 1)])
    yield {"op": "input", "x": golden.raw(z)}
    for name, f in COMPLEX_UNARY.items():
        out, flags = call(f, z)
        yield {"op": name, "r": golden.raw(out), "flags": golden.raw(flags)}
    for name, f in {"abs": np.hypot, "arg": lambda re, im, **kw: np.arctan2(im, re, **kw)}.items():
        out, flags = call(f, z.real, z.imag)
        yield {"op": name, "r": golden.raw(out), "flags": golden.raw(flags)}

    # Powers: small integers take another path than everything else.
    base = pairs(complex_special(real)[:7])
    a, b = pairs(zip_complex(*base))
    k = n // 2
    near = rng.normal(0, 2, (4, k))
    whole = rng.integers(-105, 106, k)
    wide = 2.0 ** rng.uniform(-3, 3, (2, k))
    huge = zip_complex(np.array([2.0**62, 2.0**63, -(2.0**63), -(2.0**70), 1e30, 101, 99.5], real), np.zeros(7, real))
    a, b = np.concatenate([a, z[:7], z[-7:]]), np.concatenate([b, huge, huge])
    x = [a, zip_complex(*near[:2].astype(real)), zip_complex(*wide.astype(real))]
    y = [b, zip_complex(*near[2:].astype(real)), zip_complex(whole.astype(real), 0 * whole.astype(real))]
    x, y = np.concatenate(x), np.concatenate(y)
    yield {"op": "input2", "x": golden.raw(x), "y": golden.raw(y)}
    out, flags = call(np.power, x, y)
    yield {"op": "pow", "r": golden.raw(out), "flags": golden.raw(flags)}

    r = real.str[1:]
    x, y = pairs(zip_complex(*grid))
    for kind in ("special", "bits", "near", "coarse"):
        if kind != "special":
            c = [bulk(r, kind, 51 + i, 8192) for i in range(4)]
            x, y = zip_complex(*c[:2]), zip_complex(*c[2:])
        for name, f in COMPLEX_EXACT_UNARY.items():
            out, flags = call(f, x[:8192])
            yield {"op": name, "kind": kind, "crc": digest(out), "flags": digest(flags)}
        for name, f in COMPLEX_EXACT_BINARY.items():
            out, flags = call(f, x, y)
            if f is np.divide:
                flags = divide_flags(x, y, out, flags)
            yield {"op": name, "kind": kind, "crc": digest(out), "flags": digest(flags)}


def complex_edge_records(t):
    """Errors that depend on how exactly a result is computed."""
    rng = np.random.default_rng(20250103)
    real = t(0).real.dtype
    # The logarithm is y*y/2: subnormal, but half of the time exact.
    y = np.sqrt(np.finfo(real).tiny) * rng.uniform(0.5, 2, 60).astype(real)
    one = np.repeat(np.array([1, -1], real), 30)
    z = np.concatenate([zip_complex(one, y), zip_complex(-y, one)])
    yield {"op": "input", "x": golden.raw(z)}
    for name in ("log", "log2", "log10"):
        out, flags = call(COMPLEX_UNARY[name], z)
        yield {"op": name, "r": golden.raw(out), "flags": golden.raw(flags)}

    # Few special numbers among ordinary ones, for loops over parts of the arrays.
    n = 1500
    parts = rng.integers(-40, 40, (4, n)).astype(real) / real.type(8)
    parts[rng.random((4, n)) < 0.02] = np.inf
    parts[rng.random((4, n)) < 0.02] = -np.finfo(real).max / 2
    parts[rng.random((4, n)) < 0.02] = 0
    x, y = zip_complex(*parts[:2]), zip_complex(*parts[2:])
    yield {"op": "loop input", "x": golden.raw(x), "y": golden.raw(y)}
    for name in ("add", "subtract", "multiply"):
        _, flags = call(COMPLEX_EXACT_BINARY[name], x, y)
        yield {"op": "loop", "name": name, "flags": golden.raw(flags)}


def libc_record():
    """Results of the C library are only comparable bit for bit to the same version."""
    version = ctypes.CDLL("libc.so.6").gnu_get_libc_version
    version.restype = ctypes.c_char_p
    return {"op": "libc", "version": version().decode()}


if __name__ == "__main__":
    golden.write_records("math", "math_half", half_records())
    golden.write_records("math", "math_limits", [libc_record(), *limit_records()])
    golden.write_records("math", "math_integer", integer_records())
    golden.write_records("math", "math_real_f4", real_records("f4", 1600))
    golden.write_records("math", "math_real_f8", real_records("f8", 1000))
    golden.write_records("math", "math_complex_c8", [*complex_records(np.complex64, 1500), *complex_edge_records(np.complex64)])
    golden.write_records("math", "math_complex_c16", [*complex_records(np.complex128, 900), *complex_edge_records(np.complex128)])
