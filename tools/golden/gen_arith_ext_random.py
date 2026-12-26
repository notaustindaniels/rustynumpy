"""Random calls of power, shifts, bitwise operations, gcd and lcm.

GOLDEN_SCALE=<n> records n times as many cases for a single thorough run, and GOLDEN_SEED=<n>
others (do not commit such files).
"""

import operator
import os
import warnings

import golden
from golden import *  # must come before numpy
import numpy as np

SCALE = int(os.environ.get("GOLDEN_SCALE", "1"))
if SCALE > 1:
    golden.MAX_SIZE = 1 << 30
g = Golden("core", "arith_ext_random", duplicates="skip")
rng = np.random.default_rng(int(os.environ.get("GOLDEN_SEED", "77")))

BITWISE = ["bitwise_and", "bitwise_or", "bitwise_xor"]
INTEGER = BITWISE + ["left_shift", "right_shift", "gcd", "lcm", "invert", "bitwise_count"]
# Numbers that do not fit into a swapped `u4` become what the compiler made of it.
INTEGERS = "b B h H i I l L q Q >i2 >u2 >i4 >i8 >u8".split()
INEXACT = "e f d F D >f2 >f4 >f8 >c8 >c16".split()
WEAK = [0, 1, 2, 3, 5, 8, 31, 63, 64, 100, 127, 128, 255, 256, 2**31, 2**63 - 1, 2**63, 2**64, -1, -2, -128]
WEAK_INEXACT = [-1.0, -0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 2.5, -0.5, 1e300, 1e-46, np.inf, -np.inf, np.nan,
                2j, 1 + 0j, 2 + 0j, -3 + 0j, 0.5 - 1j]
OPERATORS = {"**": operator.pow, "<<": operator.lshift, ">>": operator.rshift, "&": operator.and_,
             "|": operator.or_, "^": operator.xor}
IN_PLACE = {"**=": operator.ipow, "<<=": operator.ilshift, ">>=": operator.irshift,
            "&=": operator.iand, "|=": operator.ior, "^=": operator.ixor}


def chance(p):
    return rng.random() < p


def pick(items):
    return items[int(rng.integers(len(items)))]


def numbers(dt, n, exponent):
    """Elements for `power` (`exponent`: its second operand) or anything else."""
    dt = np.dtype(dt)
    native = dt.newbyteorder("=")
    kind = int(rng.integers(10))
    if dt.kind == "b":
        # Any byte but 0 is true.
        return np.frombuffer(rng.choice([0, 0, 0, 1, 1, 2, 128, 255], n).astype("u1").tobytes(), "?")
    with np.errstate(all="ignore"):
        if exponent and dt.kind in "iu":
            top = pick([4, 4, 12, 40, 127])
            a = rng.integers(0, top, n)
            if chance(0.04) and n and dt.kind == "i":
                a[int(rng.integers(n))] = pick([-1, -2, -128])
        elif exponent and kind < 5:
            a = rng.choice([-1, -0.0, 0, 0.5, 1, 2, 3, -2, -3, 1.5, 7, 99, 100, -99], n)
            if kind < 2:
                a = np.full(n, a[0] if n else 0)
        elif kind < 3:
            a = rng.choice(special(native), n)
        elif kind < 6 and dt.kind in "iu":
            a = np.frombuffer(rng.bytes(n * dt.itemsize), native)
        elif kind < 6 and dt.kind == "f":
            # Any exponent, and a few bits: powers that are exact, subnormal or too large.
            a = np.ldexp(rng.integers(-9, 10, n).astype(float), rng.integers(-60, 60, n))
        elif dt.kind in "iu":
            low = -9 if dt.kind == "i" else 0
            a = rng.integers(low, native.itemsize * 8 + 3, n) * pick([1, 1, 1, 6, 30])
        else:
            a = rng.standard_normal(n) * 10.0 ** int(rng.integers(-2, 3))
            if dt.kind == "c":
                a = a + 1j * rng.standard_normal(n)
        return np.asarray(a).astype(dt)


def arrange(dt, shape, exponent=False):
    """An array of this shape with any steps and order of axes, sometimes unaligned."""
    dt = np.dtype(dt)
    kind = int(rng.integers(10))
    if kind < 4 or not shape:
        return np.array(numbers(dt, int(np.prod(shape)), exponent).reshape(shape), order=pick("CCF"))
    perm = rng.permutation(len(shape))
    steps = [pick([1, 1, 1, -1, 2, -3]) for _ in shape]
    full = [n * abs(s) for n, s in zip(shape, steps)]
    block = numbers(dt, int(np.prod(full)), exponent).copy().reshape([full[i] for i in perm])
    a = block.transpose(np.argsort(perm))[tuple(slice(None, None, s) for s in steps)]
    if kind == 9 and dt.itemsize > 1 and a.size:
        moved = np.ndarray(a.shape, dt, np.zeros(a.nbytes + 1, "u1"), 1)
        moved[...] = a
        return moved
    if kind == 8:
        axis = int(rng.integers(len(shape)))
        if shape[axis]:
            one = np.array(np.take(a, [0], axis))
            return np.broadcast_to(one, shape)
    return a


def shapes():
    ndim = pick([0, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    while True:
        shape = tuple(int(n) for n in rng.choice([0, 1, 1, 2, 3, 4, 5, 8, 9, 17, 33, 65, 130, 200], ndim))
        if np.prod(shape) <= 600 and (0 not in shape or chance(0.1)):
            break
    other = shape
    if chance(0.5):
        other = tuple(1 if chance(0.5) else n for n in shape)[int(rng.integers(ndim + 1)) :]
    return (shape, other) if chance(0.6) else (other, shape)


def output(dt, shape, inputs):
    """Memory for the result, of one of the inputs or its own."""
    for a in inputs:
        if isinstance(a, np.ndarray) and a.dtype == dt and a.shape == shape and a.flags.writeable:
            if a.size and chance(0.5):
                flip = tuple(slice(None, None, pick([1, 1, 1, -1])) for _ in shape)
                return a[flip] if shape else a
    out = arrange(dt, shape)
    return out if out.flags.writeable else out.copy()


def configured(name, bufsize, mode):
    def call(*args, **kwargs):
        old = np.setbufsize(bufsize)
        try:
            with np.errstate(all=mode):
                out = getattr(np, name)(*args, **kwargs)
        except (SystemError, FloatingPointError) as e:
            # NumPy looks at the errors of conversions although a ValueError is on its way.
            if isinstance(e, SystemError) or fails_late(args, kwargs | {"out": None}):
                raise Skipped from None
            raise
        finally:
            np.setbufsize(old)
        if "where" in kwargs and "out" not in kwargs:  # elements that NumPy does not set
            out = np.asarray(out)
            out[~np.broadcast_to(kwargs["where"], out.shape)] = 0
        return out

    return call


class Skipped(Exception):
    """NumPy's answer is an accident."""


def is_accident(name, args):
    """Does NumPy compare a repeated truth value that is another byte than 1 with 1?

    It does so in what its vector instructions leave over, which depends on the CPU.
    """
    return ("xor" in name or "^" in name) and all(getattr(a, "dtype", None) == bool for a in args) and any(
        (0 in a.strides or a.shape != b.shape) and (a.view("u1") > 1).any() for a, b in [args, args[::-1]])


def fails_late(args, kwargs):
    """Is there a negative exponent? NumPy's buffer is copied to `out` although the loop failed."""
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            np.power(*args, **kwargs | {"out": None})
    except (ValueError, TypeError, OverflowError) as e:
        return "negative integer" in str(e)
    return False


def is_plain(operands, shape):
    """Does the loop run on the memory of the operands, without a buffer?"""
    arrays = [a for a in operands if isinstance(a, np.ndarray)]
    same = len({a.dtype for a in arrays}) == 1 and arrays[0].dtype.isnative
    return same and len(shape) < 2 and all(a.flags.aligned for a in arrays)


def random_call(name):
    unary = name in ("invert", "bitwise_count")
    powers = "power" in name
    dtypes = INTEGERS * 2 + ["?"] + INEXACT * (6 if powers else 0) + (["f", "D"] if chance(0.05) else [])
    first = pick(dtypes)
    args = []
    for i, shape in enumerate(shapes()[: 1 if unary else 2]):
        dt = first if chance(0.7) else pick(dtypes)
        if chance(0.15) and not unary:
            args.append(pick(WEAK + WEAK_INEXACT * 2 if powers else WEAK))
        else:
            args.append(arrange(dt, shape, powers and i == 1))
            if chance(0.03):
                args[-1] = args[-1].reshape(-1)[:1].reshape(()) if args[-1].size else args[-1]
    kwargs = {}
    arrays = [a for a in args if isinstance(a, np.ndarray)]
    full = np.broadcast_shapes(*(np.shape(a) for a in args))
    if chance(0.45):
        dt = pick([a.dtype for a in arrays] or ["l"]) if chance(0.8) else pick(INTEGERS + INEXACT)
        kwargs["out"] = output(dt, full, arrays)
    if chance(0.2):
        kwargs["where"] = arrange("?", tuple(1 if chance(0.2) else n for n in full))
    if chance(0.5):
        kwargs["casting"] = pick(["safe", "same_kind", "unsafe", "unsafe", "unsafe", "unsafe"])
    if chance(0.2):
        kwargs["order"] = pick("CFAK")
    if chance(0.12):
        kwargs["dtype"] = np.dtype(pick([d for d in dtypes if len(d) == 1]))
    if name == "power" and "out" in kwargs and fails_late(args, kwargs):
        if not arrays or "dtype" in kwargs or not is_plain(arrays + [kwargs["out"]], full):
            return
    if is_accident(name, args):
        return
    bufsize = pick([16, 16, 48, 112, 8192])
    mode = pick(["warn", "warn", "raise", "ignore"])
    g.case(f"{name} {bufsize} {mode}", configured(name, bufsize, mode), *args,
           mutates=("out",) if "out" in kwargs else (), **kwargs)


def replaced(a, e):
    """Does `**` call another function? Those are tested where they are defined."""
    return type(e) is int and (e == 2 or e == -1 and a.dtype.kind in "fc") or type(e) is float and e == 0.5


def in_place(name):
    def call(a, b):
        IN_PLACE[name](a, b)

    return call


def fails(fn, *args):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn(*args)
    except (TypeError, OverflowError):
        return True
    return False


def random_operator():
    name = pick(list(OPERATORS) + ["**", "**"])
    powers = name == "**"
    a_shape, b_shape = shapes()
    dtypes = INTEGERS + ["?"] + INEXACT * (2 if powers else 0)
    a = arrange(pick(dtypes), a_shape)
    b = arrange(a.dtype if chance(0.6) else pick(dtypes), b_shape, powers)
    if chance(0.3):
        b = pick([w for w in WEAK if w < 2**63 and w >= -(2**63)] + WEAK_INEXACT * (2 if powers else 0))
        if powers and replaced(a, b):
            return
    if not powers and fails(OPERATORS[name], a, b):
        return  # Rust's operators panic
    if is_accident(name, (a, b)):
        return
    if chance(0.4) and a.flags.writeable and np.broadcast_shapes(a.shape, np.shape(b)) == a.shape:
        if isinstance(b, np.ndarray) and chance(0.15) and b.shape == a.shape:
            b = a[::-1] if a.ndim else a
        if powers and fails_late((a, b), {}) and not is_plain([a, b], a.shape):
            return
        if powers or not fails(in_place(name + "="), a.copy(), b):
            g.case(name + "=", in_place(name + "="), a, b, mutates=0)
    else:
        g.case(name, OPERATORS[name], a, b)


NAMES = ["power"] * 8 + ["float_power"] * 2 + INTEGER
while len(g.lines) < 360 * SCALE:
    try:
        random_call(pick(NAMES)) if chance(0.85) else random_operator()
    except Skipped:
        pass
    except Unencodable as e:
        if "copy small views" not in str(e):
            raise
g.save()
