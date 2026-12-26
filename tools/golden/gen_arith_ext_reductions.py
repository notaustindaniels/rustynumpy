"""Reductions and accumulations by power, shifts, bitwise operations, gcd and lcm.

GOLDEN_SCALE=<n> records n times as many random cases (do not commit such a file).
"""

import os

import golden
from golden import *  # must come before numpy
import numpy as np

SCALE = int(os.environ.get("GOLDEN_SCALE", "1"))
if SCALE > 1:
    golden.MAX_SIZE = 1 << 30
g = Golden("core", "arith_ext_reductions", duplicates="skip")
rng = g.rng
BITWISE = ["bitwise_and", "bitwise_or", "bitwise_xor"]
NAMES = BITWISE + ["left_shift", "right_shift", "gcd", "lcm", "power", "power", "float_power"]
INTEGERS = "b B h H i I l L q Q >i2 >u8".split()


def chance(p):
    return rng.random() < p


def pick(items):
    return items[int(rng.integers(len(items)))]


def numbers(name, dtype, shape):
    """Elements whose reduction is not always the same."""
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return rng.random(shape) < pick([0.05, 0.5, 0.97])
    if dt.kind in "fc":
        a = rng.choice([0.5, 1.0, 2.0, 3.0, -1.0, 0.0, -0.0, 1.25, 1.5, np.inf], shape)
        return np.asarray(a).astype(dt)
    if "power" in name:
        a = np.asarray(rng.integers(0, 5, shape))
        if chance(0.1) and a.size and dt.kind == "i":
            a.flat[int(rng.integers(a.size))] = -1
        return a.astype(dt)
    if "shift" in name:
        a = np.asarray(rng.integers(0, 4, shape))
        first = np.asarray(sample(dt.newbyteorder("="), a[:1].shape, rng)) if a.ndim else a
        a = a.astype(dt)
        a[:1] = first
        return a
    if name in ("gcd", "lcm"):
        return np.asarray(rng.choice([12, 24, 36, 60, 30, 0 if name == "gcd" else 1], shape)).astype(dt)
    a = np.asarray(sample(dt.newbyteorder("="), shape, rng))
    if name == "bitwise_and":
        a = a | (np.iinfo(dt).max // 3 * 2)
    return a.astype(dt)


class Skipped(Exception):
    """NumPy warns about a conversion while a ValueError is on its way, which Python refuses."""


def checked(fn):
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except SystemError:
            raise Skipped from None

    return call


def small_buffer(fn):
    def call(*args, **kwargs):
        old = np.setbufsize(16)
        try:
            return fn(*args, **kwargs)
        finally:
            np.setbufsize(old)

    return call


def random_case():
    name = pick(NAMES)
    dtypes = INTEGERS + ["?"] * (3 if name in BITWISE else 1)
    dtypes += "e f d F D".split() * 3 if "power" in name else []
    shape = tuple(int(n) for n in rng.choice([0, 1, 2, 3, 5, 9, 17, 40, 130], pick([1, 1, 2, 2, 3]),
                                             p=[0.02, 0.1, 0.14, 0.14, 0.14, 0.12, 0.12, 0.12, 0.1]))
    if np.prod(shape) > 700:
        return
    a = pick(list(layouts(numbers(name, pick(dtypes), shape))))
    method = pick(["reduce", "reduce", "accumulate", "reduceat"])
    ndim = a.ndim
    axis = int(rng.integers(-ndim, ndim))
    kwargs = {"axis": axis}
    if method == "reduce":
        if name in BITWISE and chance(0.4):
            kwargs["axis"] = pick([None, tuple(range(ndim))[int(rng.integers(ndim)) :]])
        if chance(0.2):
            kwargs["keepdims"] = True
        if chance(0.25):
            kwargs["initial"] = pick([0, 1, 3, 2, None])
        if chance(0.2):
            kwargs["where"] = rng.random(a.shape) < 0.7
    if chance(0.15):
        kwargs["dtype"] = np.dtype(pick([d for d in dtypes if len(d) == 1]))
    args = [a]
    if method == "reduceat":
        n = a.shape[axis]
        args.append(rng.integers(0, max(n, 1), 4))
    fn = checked(getattr(getattr(np, name), method))
    op = f"{name}.{method}"
    if chance(0.3):
        fn, op = small_buffer(fn), op + " small buffer"
    g.case(op, fn, *args, **kwargs)


# From NumPy's tests: identities, and the types of the results.
for name in BITWISE + ["gcd"]:
    for dtype in "bBhHiIlL" + "?" * (name != "gcd"):
        fn = getattr(np, name).reduce
        g.case(f"{name}.reduce", fn, np.zeros(0, dtype))
        g.case(f"{name}.reduce", fn, np.ones(1, dtype))
        g.case(f"{name}.reduce", fn, np.full((3, 0), 1, dtype), axis=0)
        g.case(f"{name}.reduce", fn, np.full((3, 0), 1, dtype), axis=1)
for name in ["lcm", "power", "left_shift", "right_shift"]:
    g.case(f"{name}.reduce", getattr(np, name).reduce, np.zeros(0, "l"))
    g.case(f"{name}.reduce", getattr(np, name).reduce, np.ones((2, 3), "l"), axis=None)
g.case("lcm.reduce", np.lcm.reduce, np.array([3, 12, 20], "h"))
g.case("gcd.reduce", np.gcd.reduce, np.array([15, 25, 35], "H"))
while len(g.lines) < 500 * SCALE:
    try:
        random_case()
    except Skipped:
        pass
g.save()
