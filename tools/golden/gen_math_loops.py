"""Elementary functions, rounding and floating point inspection as ufuncs (package W-math).

`math_values`: digests of results for reproducible inputs and the errors raised, per block.
`math_validation`: the arguments of NumPy's own accuracy tests, with digests.
`math_calls`: calls with special values, layouts, other dtypes, `out=`, `where=`, errors.
`math_objects`: the parts of objects.
"""

import ctypes
import itertools
import os
import platform
import zlib

from golden import *  # must come before numpy
import numpy as np
from numpy._core import _multiarray_umath as umath

NAMES = """arccos arccosh arcsin arcsinh arctan arctan2 arctanh cbrt ceil copysign cos cosh deg2rad
degrees exp exp2 expm1 fabs floor fmod frexp heaviside hypot isfinite isinf isnan ldexp log log10
log1p log2 logaddexp logaddexp2 modf nextafter rad2deg radians rint signbit sin sinh spacing sqrt
tan tanh trunc _arg real imag""".split()
UFUNCS = {name: getattr(umath, name) for name in NAMES}
PARTS = ["real", "imag"]
LONGDOUBLE_AS = {"g": "d", "G": "D"}
# Their NaNs are those of the argument, made quiet by some. Elsewhere it is not specified which
# NaN comes out.
KEEP_NANS = """ceil copysign deg2rad degrees fabs floor frexp ldexp modf rad2deg radians rint
spacing trunc real imag""".split()


def rows(name):
    """Rows for numbers as (inputs, outputs), without those for long doubles."""
    types = ["F->f", "D->d"] if name in PARTS else UFUNCS[name].types
    for row in types:
        ins, outs = row.split("->")
        if not set(ins + outs) & set("OmMgG"):
            yield ins, outs


# --- digests ------------------------------------------------------------------

BLOCK = 256


def splitmix(seed, n):
    """The same generator as in the test."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def inputs(char, kind, seed, n):
    """Reproducible numbers of any kind (`bits`, for floating point numbers signalling NaNs
    included), with exponents around that of 1 (`near`), or multiples of 1/8 or 1 up to 128 or
    1024 in magnitude (`coarse`, `wide`). `every` counts through all half precision numbers.
    """
    dt = np.dtype(char)
    if dt.kind == "c":
        out = np.empty(n, dt)
        for i, part in enumerate("fd"["FD".index(char)] * 2):
            out.view(part)[i::2] = inputs(part, kind, seed + 100 * i, n)
        return out
    size = dt.itemsize
    if kind == "every":
        z = np.arange(n, dtype=np.uint64) << np.uint64(48)
    else:
        z = splitmix(seed, n)
    if dt.kind in "biu":
        if kind != "bits":
            z = z >> np.uint64(58) << np.uint64(64 - 8 * size)
        return z.view("u1")[8 - size :: 8] & 1 == 1 if char == "?" else top(z, size).view(dt)
    if kind == "coarse":
        return (((z >> np.uint64(20)) % np.uint64(2049)).astype(np.int64) - 1024).astype(dt) / dt.type(8)
    if kind == "wide":
        return (((z >> np.uint64(20)) % np.uint64(2049)).astype(np.int64) - 1024).astype(dt)
    b = z >> np.uint64(64 - 8 * size)
    if kind == "near":
        mant, bias, spread = {2: (10, 15, 6), 4: (23, 127, 12), 8: (52, 1023, 20)}[size]
        exp = (z & np.uint64(0xFFFF)) % np.uint64(2 * spread + 1) + np.uint64(bias - spread)
        b = b & np.uint64(1 << 8 * size - 1 | (1 << mant) - 1) | exp << np.uint64(mant)
    return b.astype(f"u{size}").view(dt)


def top(z, size):
    return (z >> np.uint64(64 - 8 * size)).astype(f"u{size}")


def quiet(a):
    """Canonical NaNs."""
    a = np.ascontiguousarray(a).copy()
    if a.dtype.kind in "fc":
        parts = a.view(a.real.dtype)
        parts[np.isnan(parts)] = np.nan
    return a


raised = 0


def note(_kind, flags):
    global raised
    raised = flags


def flags_of(f, *args, **kwargs):
    global raised
    raised = 0
    with np.errstate(all="call", call=note):
        out = f(*args, **kwargs)
    return (out if isinstance(out, tuple) else (out,)), raised


def with_gaps(a, step):
    out = np.zeros(step * len(a) + 1, a.dtype)[1::step]
    out[...] = a
    return out


def digest_record(name, types, kind, args):
    f = UFUNCS[name]
    crc, flags = [], []
    clean = np.ascontiguousarray if name in KEEP_NANS else quiet
    for i in range(0, len(args[0]), BLOCK):
        block = [a[i : i + BLOCK] for a in args]
        out, raised = flags_of(f, *block)
        crc += [zlib.crc32(clean(o).tobytes()) for o in out]
        flags.append(raised)
        if i % (32 * BLOCK) == 0:  # the port has the same code for all layouts
            for step in (2, -1):
                views = [with_gaps(a[::-1], step)[::-1] if step == 2 else a[::-1].copy()[::-1] for a in block]
                views = [with_gaps(a, step) if step > 0 else v for a, v in zip(block, views)]
                again, also = flags_of(f, *views)
                same = all(clean(a).tobytes() == clean(b).tobytes() for a, b in zip(out, again))
                assert same and also == raised, (name, types, kind, i)
    return {
        "op": name, "types": types, "kind": kind, "n": len(args[0]),
        "nans": "kept" if name in KEEP_NANS else "any",
        "crc": raw(np.array(crc, np.uint32)), "flags": raw(np.array(flags, np.uint8)),
    }  # fmt: skip


def value_records():
    yield {"op": "libc", "version": libc_version()}
    for name in NAMES:
        for ins, outs in rows(name):
            types = f"{ins}->{outs}"
            if ins == "e":
                yield digest_record(name, types, "every", [inputs("e", "every", 0, 65536)])
                continue
            if set(ins) <= set("?bBhHiIlLqQ"):
                kinds = ["bits", "near"]
            else:
                kinds = ["bits", "near", "coarse", "wide"]
            for kind in kinds:
                n = 1024 if ins in list("?bBhHiIlLqQ") else 8192
                args = [inputs(c, kind, 50 + i, n) for i, c in enumerate(ins)]
                yield digest_record(name, types, kind, args)


def libc_version():
    f = ctypes.CDLL(None).gnu_get_libc_version
    f.restype = ctypes.c_char_p
    return f().decode()


write_records("core", "math_values", value_records())


# --- NumPy's accuracy tests ----------------------------------------------------


def validation_records():
    folder = os.path.join(os.path.dirname(np.__file__), "_core/tests/data")
    for name in NAMES:
        file = os.path.join(folder, f"umath-validation-set-{name}.csv")
        if not os.path.exists(file):
            continue
        lines = [x.split(",") for x in open(file).read().split("\n")[1:] if x and x[0] not in "#$"]
        for char, dtype in [("f", "np.float32"), ("d", "np.float64")]:
            bits = [int(x[1], 16) for x in lines if x[0] == dtype]
            if bits:
                x = np.array(bits, {"f": "u4", "d": "u8"}[char]).view(char)
                record = digest_record(name, f"{char}->{char}", "given", [x])
                yield record | {"x": raw(x)}


write_records("core", "math_validation", validation_records())


# --- calls --------------------------------------------------------------------

g = Golden("core", "math_calls", duplicates="skip")
rng = g.rng


def plain(f):
    """`f` as in the port, where long doubles are doubles."""

    def narrow(a):
        char = getattr(getattr(a, "dtype", None), "char", None)
        return a.astype(LONGDOUBLE_AS[char]) if char in LONGDOUBLE_AS else a

    def widen(a):
        return a.astype({"d": "g", "D": "G"}[a.dtype.char]) if a.dtype.char in "dD" else a

    def call(*args):
        out = f(*map(narrow, args))
        return tuple(map(widen, out)) if isinstance(out, tuple) else widen(out)

    return call


def call(name, *args, **kwargs):
    chars = {getattr(a, "dtype", np.dtype(type(a))).char for a in args}
    f = UFUNCS[name]
    if "g" in chars and name == "_arg":
        return  # the loop for complex128 in the port, where long doubles are doubles
    if chars & set("gG") and not ("g" in chars and name in PARTS):  # without a loop: an error
        if name == "ldexp" and chars & set("lLqQ"):
            f = plain(f)
        f = plain(f)
    mutates = ("out",) if kwargs.get("out") is not None else ()
    g.case(name, f, *args, mutates=mutates, **kwargs)


def strict(name, *args):
    """All errors are reported, also underflow."""

    def f(*args):
        with np.errstate(all="warn"):
            return UFUNCS[name](*args)

    g.case(f"strict {name}", f, *args)


def raising(name, *args):
    def f(*args):
        with np.errstate(all="raise"):
            return UFUNCS[name](*args)

    g.case(f"raising {name}", f, *args)


MADE = {}


def fractions(char, shape):
    """Numbers most functions are defined for, and results without large integers. The same few
    arrays come again and again to keep the file small."""
    dt = np.dtype(char)
    made, count = MADE.setdefault((char, shape), ([], itertools.count()))
    if len(made) < 3:
        a = rng.integers(4, 61, shape) / 64
        if dt.kind == "c":
            a = a + 1j * rng.integers(-60, 61, shape) / 64
        elif dt.kind in "iu":
            a = 1 + 9 * a
        elif dt.kind == "b":
            a = a > 0.5
        made.append(np.asarray(a).astype(dt))
        return made[-1].copy()
    return made[next(count) % 3].copy()


def edges(char):
    """`special`, for long doubles those of the port."""
    with np.errstate(all="ignore"):
        return special(LONGDOUBLE_AS.get(char, char)).astype(char)


NUMBERS = "?bBhHiIlLqQefdgFDG"
UNARY = [n for n in NAMES if UFUNCS[n].nin == 1]
BINARY = [n for n in NAMES if UFUNCS[n].nin == 2]

# dtype= and signature=. This comes first: NumPy finds the loop of an earlier call with the
# same dtypes in its cache and then raises another error for a wrong signature.
for name in NAMES:
    nin = UFUNCS[name].nin
    args = [fractions("d", 3)] + [fractions("i", 3)] * (nin - 1)
    for signature in ["f->f", "d->d", "ff->f", "dd->d", "di->d", "dl->d", "fi->f", "d->di", "f->ff",
                      "F->f", "d->?"]:
        call(name, *args, signature=signature)
        call(name, *args, signature=signature, casting="unsafe")
    for a, dtype in itertools.product("iefdF", "efdlF"):
        args = [fractions(a, 3)] * nin
        call(name, *args, dtype=np.dtype(dtype))
        call(name, *args, dtype=np.dtype(dtype), casting="unsafe")

# Special values of all dtypes: one array each, then alone where errors occur.
for name in UNARY:
    for char in NUMBERS:
        values = edges(char)
        if char in "FDG":
            values = values.reshape(-1, 4)
        call(name, values)
        if char in "efd" and name not in PARTS:
            strict(name, values)
            for v in values[:: 1 if char == "f" else 5]:
                strict(name, v)
            raising(name, values[1:2])
            raising(name, -values[1:2])
for name in BINARY:
    for a in "efdg":
        x = edges(a)
        for b in "il" if name == "ldexp" else a:
            y = edges(b)
            call(name, x[:, None], y[None, :])
            if a != "g":
                strict(name, x[:, None], y[None, ::3])
    for a, b in itertools.product("?bBhHiIlLqQefd", repeat=2):
        call(name, fractions(a, 3), fractions(b, 3 if a <= b else ()))
    for a in "bBhHiIlLqQ":
        call(name, special(a)[:, None], special(a)[None, :])
    for a, b in ["Ff", "dD", "gd", "fg", "FF"]:
        if "g" not in a + b:
            call(name, fractions(a, 3), fractions(b, 3))
    for weak in [0, 1, -3, 2.5, True, 2**40, 2**70, 1j, float("inf")]:
        for a in "bhilefd":
            call(name, fractions(a, 3), weak)
            if name != "ldexp":
                call(name, weak, fractions(a, 3))
    call(name, 3, 2)
    call(name, 3.5, 2)
    call(name, 3.5, 2.5)
for name in UNARY:
    for weak in [0, 1, -3, 0.5, -2.5, True, 2**40, 2**63, 1 + 1j, float("inf"), float("nan")]:
        call(name, weak)
    for char in ["U3", "S2", "V4"]:
        call(name, np.zeros(2, char))
    for char in "bBhHiIlLqQ":
        call(name, fractions(char, 4))

# Shapes and layouts of the operands.
for name in UNARY:
    chars = [c for c in "efdFD" if name not in PARTS + ["_arg"] or c in "FD"]
    chars += [c for c in "bil" if any(ins == c for ins, _ in rows(name))]
    for char in chars:
        for shape in [(7,), (2, 3)]:
            for x in layouts(fractions(char, shape), skip=("C", "readonly")):
                call(name, x)
    char = chars[1]
    for shape in [(), (0,), (1,), (3, 0), (1, 1, 2)]:
        call(name, fractions(char, shape))
for name in BINARY:
    second = "i" if name == "ldexp" else None
    for char in "efd" + ("hl" if name == "fmod" else ""):
        for x, y in itertools.product(
            layouts(fractions(char, 6), only=("C", "strided", "reversed", "unaligned", "byteswapped")),
            layouts(fractions(second or char, 6), only=("C", "strided", "unaligned", "byteswapped")),
        ):
            call(name, x, y)
        call(name, fractions(char, (3, 1)), fractions(second or char, 4))
        call(name, fractions(char, ()), fractions(second or char, 4))
        call(name, fractions(char, 5), fractions(second or char, ())[()])
        call(name, fractions(char, (2, 0)), fractions(second or char, 0))
        call(name, fractions(char, 3), fractions(second or char, 4))


def like(outs, shape, order="C"):
    out = []
    for char in outs:
        a = np.empty(shape, char, order=order)
        a[...] = 7
        out.append(a)
    return tuple(out) if len(out) > 1 else out[0]


# Outputs: in place, overlapping, of other dtypes, with gaps, with a mask.
for name in NAMES:
    for ins, outs in rows(name):
        if set(ins) & set("bBhHIqQ?") or (name == "ldexp" and "l" in ins):
            continue
        args = [fractions(c, 9) for c in ins]
        big = [a.repeat(2) for a in args]
        call(name, *args, out=like(outs, 9))
        gaps = like(outs, 18)
        halves = tuple(o[::2] for o in gaps) if isinstance(gaps, tuple) else gaps[::2]
        call(name, *args, out=halves)
        call(name, *[b[1::2] for b in big], out=halves)
        mask = rng.integers(0, 2, 9).astype(bool)
        call(name, *args, out=like(outs, 9), where=mask)
        call(name, *[b[::-2] for b in big], out=like(outs, 9), where=mask)
        call(name, *args, out=like(outs, 9), where=np.array(False))
        if len(outs) == 1 and outs in ins:
            i = ins.index(outs)
            rest = lambda x: [x if j == i else a for j, a in enumerate(args)]  # noqa: E731
            x = args[i].copy()
            call(name, *rest(x), out=x)
            for source, target in [
                (slice(0, 9), slice(1, 10)), (slice(1, 10), slice(0, 9)),
                (slice(8, None, -1), slice(0, 9)), (slice(0, 18, 2), slice(0, 9)),
                (slice(0, 9), slice(0, 18, 2)),
            ]:  # fmt: skip
                x = args[i].repeat(2)
                call(name, *rest(x[source]), out=x[target])
            if ins == outs * 2:
                x = args[0].copy()
                call(name, x, x, out=x)
        for other in "efdFDil?" if ins[0] in "fDi" else "f":
            if len(outs) == 1:
                call(name, *args, out=like(other, 9))
                call(name, *args, out=like(other, 9), casting="unsafe")
            elif other in "fdi":
                call(name, *args, out=like(outs[0] + other, 9))
                call(name, *args, out=like(other + outs[1], 9), casting="unsafe")
        call(name, *args, out=like(outs, 8))
        call(name, *args, out=like(outs, (2, 9)))
        if len(outs) == 2:
            call(name, *args, out=(None, like(outs[1], 9)))
            call(name, *args, out=(like(outs[0], 9), None))
            x = args[0].copy()
            call(name, x, out=(x, like(outs[1], 9)))

# Errors of the conversion of the operands. The questions discard them if it happens in a buffer.
for name in ["isnan", "isinf", "isfinite", "signbit", "fabs", "copysign", "floor", "rint"]:
    f = UFUNCS[name]
    for a, loop in [("d", "e"), ("d", "f"), ("f", "e"), ("l", "e"), ("D", "F"), ("d", "l"), ("F", "l")]:
        with np.errstate(all="ignore"):
            values = np.array([1e30, -1e300, np.nan, -np.inf, 2.5, 70000.0] * 2).astype(a)
        row = next((t for t in f.types if t.startswith(loop * f.nin + "->")), None)
        if row is None:
            continue
        for x in [values, values.reshape(3, 4), values.repeat(2).reshape(6, 4)[:, ::2]]:
            call(name, *[x] * f.nin, signature=row, casting="unsafe")
            mask = np.arange(x.size).reshape(x.shape) % 3 > 0
            out = np.zeros(x.shape, row[-1])
            call(name, *[x] * f.nin, signature=row, casting="unsafe", out=out, where=mask)

# Every number of elements around the widths of vectors, with an unusual number at each place.
for name in ["sqrt", "rint", "floor", "ceil", "trunc", "isnan", "signbit", "exp", "log"]:
    for char in "efd":
        for n in [*range(2, 20), 31, 32, 33, 63, 64, 65]:
            x = fractions(char, n)
            x[rng.integers(n)] = rng.choice([np.nan, -1.5, np.inf, -np.inf, 2.5, -0.0])
            if n < 20 or char != "d":
                call(name, x)

# --- from NumPy's tests ---------------------------------------------------------

nan, inf = np.nan, np.inf
FP = [n for n in UNARY if "f->f" in UFUNCS[n].types]
for name in FP:
    for char in "efd":
        for data in [
            [0.03], [-1.0], [1.0], [0.0], [-0.0], [0.5, 0.5, 0.5, nan], [nan, 1.0, 1.0, 1.0], [nan],
            [0.5, 0.5, 0.5, inf], [inf, 1.0, 1.0, 1.0], [inf], [0.5, 0.5, 0.5, -inf],
            [-inf, 1.0, 1.0, 1.0], [-inf],
        ]:  # fmt: skip
            call(name, np.array(data, char))
            call(name, np.array(data * 32, char)) if char == "f" else None

for name, values in {
    "exp": [11.0899, 100.0, 1e19, 800.0, -17.5, -1000.0, -1e19],
    "sinh": [12.0, 120.0, 1200.0],
    "cosh": [12.0, 120.0, 1200.0],
    "exp2": [2000.0, -2000.0, *range(11)],
    "expm1": [200.0, 2000.0, 1e-10, 1e-20],
    "arctanh": [1.01, 1.0, -1.0, 2.0],
    "arccosh": [0.0, 1.0, 1e300],
    "arcsin": [2.0, -2.0],
    "arccos": [2.0, -2.0],
    "log": [1e9, 0.0, -1.0, *2.0 ** np.arange(11)],
    "log2": 2.0 ** np.arange(65),
    "log10": 10.0 ** np.arange(20),
    "log1p": [-1.0, -2.0, 0.2, 1e-6],
    "sin": [float.fromhex("0x1.f37f47a03f82ap-511"), 120000.0, 117435.992, 1e11],
    "cos": [float.fromhex("0x1.f37f47a03f82ap-511"), 120000.0, 117435.992, 1e11],
    "rint": [4607998452777363968.0, 0.5, 1.5, 2.5, -0.5, 2**23 + 0.5, 2**52 + 0.5],
    "deg2rad": [120.0, -90.0],
    "rad2deg": [np.pi, -0.5 * np.pi],
    "radians": [120.0, -90.0],
    "degrees": [np.pi, -0.5 * np.pi],
    "spacing": [1.0, 1e30, -1e30, 1e-45, 0.0],
}.items():
    for char in "efd":
        with np.errstate(all="ignore"):
            values = np.array(values)
            cast = values.astype(char)
        for v in cast:
            call(name, v)
            strict(name, v)
            raising(name, v)

for name in ["logaddexp", "logaddexp2"]:
    for char in "efd":
        for a, b in [(1, 5), (2, 4), (3, 3), (4, 2), (5, 1), (1000000, 0), (-1000000, 0), (1000200, 1000201),
                     (-1000200, -1000201), (inf, inf), (-inf, inf), (inf, -inf), (-inf, -inf), (inf, 1),
                     (1, inf), (-inf, 1), (1, -inf), (nan, inf), (inf, nan), (nan, 0), (0, nan), (nan, nan)]:
            with np.errstate(all="ignore"):
                x, y = np.array([a], char), np.array([b], char)
            call(name, x, y)
            strict(name, x, y)
for name in ["hypot", "arctan2", "heaviside", "nextafter", "copysign", "fmod"]:
    values = [0.0, -0.0, 1.0, -1.0, inf, -inf, nan, 2.0, 1e-20, 23456.0]
    for char in "efd":
        x, y = np.meshgrid(np.array(values).astype(char), np.array(values).astype(char))
        call(name, x, y)
        strict(name, x, y)
for char in "bhil":
    for a in "fd":
        call("ldexp", np.array(2.0, a), np.array(3, char))
call("ldexp", 2.0, 3)
for char in "fd":
    for exponent in [2**63 - 1, -(2**63), 2**31, -(2**31) - 1, 2**31 - 1]:
        call("ldexp", np.array(2.0, char), exponent)
        strict("ldexp", np.array(2.0, char), exponent)
    x = np.array([0.125, 0.25, 0.5, 1.0, 1.0, 2.0, 4.0, 8.0], char)
    e = np.array([3, 2, 1, 0, 0, -1, -2, -3], "i")
    z = np.array([nan, nan, inf, -inf, 0.0, -0.0, 1.0, -1.0], char)
    for stride in [-4, -2, -1, 1, 2, 4]:
        call("ldexp", x[::stride], e[::stride], out=np.zeros(8, char)[::stride])
        call("frexp", z[::stride], out=(np.zeros(8, char)[::stride], np.zeros(8, "i")[::stride]))
        call("modf", z[::stride], out=(np.zeros(8, char)[::stride], np.zeros(8, char)[::stride]))
for name in ["isnan", "isinf", "signbit", "isfinite"]:
    for char in "fd":
        tiny = 1.4013e-045 if char == "f" else 2.2251e-308
        data = np.array([nan, -nan, inf, -inf, -1.0, 1.0, -0.0, 0.0, tiny, -tiny], char)
        for stride in [-5, -4, -3, -2, -1, 1, 2, 4, 5, 6, 7, 8, 9, 10]:
            call(name, data[::stride])
        out = np.zeros(10, bool)
        call(name, data[1::3], out=out[1::3])
        call(name, data[1::3].copy(), out=out[1::3])
        call(name, data.reshape(2, 5))
for name in ["floor", "ceil", "trunc"]:
    for dtype in "?dfil":
        call(name, np.array([-2, 0, 4, 8]).astype(dtype))
    call(name, np.array([-2, 0, 4, 8]).astype("I"))

# Complex functions: branch cuts from both sides, and arguments close to the changes of method.
COMPLEX = [n for n in UNARY if "D->D" in UFUNCS[n].types]
points = [p + 1e-6 * d * s for p in [-2, -1.5, -1, -0.5, 0, 0.5, 2, -2j, 2j, 1e-3 + 1e-3j, -1e-3, 1e-3j]
          for d in [1, 1j] for s in [-1, 0, 1]]
points += [complex(a, b) for a in [-2, -0.5, 0.0, -0.0, 0.5, 2] for b in [0.0, -0.0]]
points += [complex(b, a) for a in [-2, -0.5, 0.5, 2] for b in [0.0, -0.0]]
points += [-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j, 0.5, 1.5, 1e-5 * (1 + 1j), -1j]
points += [x * u for x in np.logspace(-20, 0, 41) for u in (1, 1j)]
for name in COMPLEX:
    for char in "FDG":
        call(name, np.array(points).astype(char))
    for char in "FD":
        for z in [1e30 + 1e30j, 1000 + 1j, -1000 + 1j, 0j, -1 + 0j, complex(nan, 0), complex(inf, nan)]:
            strict(name, np.array(z).astype(char))
        parts = special("fd"["FD".index(char)])[::3]
        z = np.empty((len(parts), len(parts)), char)
        z.real, z.imag = parts[:, None], parts[None, :]
        call(name, z)
g.save()

# --- objects --------------------------------------------------------------------

g = Golden("core", "math_objects")
values = np.array([1, True, 2.5, -0.0, 1 + 2j, None, "text", 2**70, complex(nan, -inf), -3], object)
for name in PARTS:
    for x in [values, values[::-2], values.reshape(2, 5), values.reshape(2, 5).T, values[:0]]:
        call(name, x)
    for i in range(len(values)):
        call(name, np.array(values[i], object))
    call(name, values, out=like("O", 10))
    call(name, values, out=like("O", 20)[::2], where=np.arange(10) % 3 > 0)
    x = values.copy()
    call(name, x, out=x)
    call(name, x[:-1], out=x[1:])
    numbers = values[[0, 1, 2, 3, 9]]
    for char in "dDfl":
        call(name, numbers, out=like(char, 5))
        call(name, numbers, out=like(char, 5), casting="unsafe")
    for char in "?ldFD":
        call(name, fractions(char, 3), dtype=np.dtype("O"))
        call(name, fractions(char, 3), signature="O->O", casting="safe")
g.save()
