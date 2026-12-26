"""Random whole calls of division, remainder, products and other arithmetic.

Shapes, strides, overlapping operands, masks, plain numbers and errors are drawn at random,
and every floating point error is reported as a warning. As in gen_arith_levels.py there is a
file for every level of the CPU: arith_random_base has all types, arith_random_v3 and
arith_random_v4 have the complex numbers, for which the levels differ.
"""

import os
import subprocess
import sys

LEVELS = {
    "base": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
    "v3": "X86_V4 AVX512_ICL AVX512_SPR",
    "v4": "",
}
if "--level" not in sys.argv:
    for level, disabled in LEVELS.items():
        env = dict(os.environ, NPY_DISABLE_CPU_FEATURES=disabled)
        subprocess.run([sys.executable, *sys.argv, "--level", level], check=True, env=env)
    sys.exit()
level = sys.argv[sys.argv.index("--level") + 1]

from golden import *  # noqa: E402
import numpy as np  # noqa: E402
from numpy._core._multiarray_umath import __cpu_features__  # noqa: E402

assert (__cpu_features__["X86_V3"], __cpu_features__["X86_V4"]) == (level != "base", level == "v4")

g = Golden("core", "arith_random_" + level, duplicates="skip")
rng = g.rng

BY_LAYOUT = {"square": np.square, "absolute": np.absolute, "multiply": np.multiply}
UFUNCS = {"divide": np.divide, "floor_divide": np.floor_divide, "remainder": np.remainder,
          "divmod": np.divmod, "negative": np.negative, "conjugate": np.conjugate,
          "reciprocal": np.reciprocal, "sign": np.sign, **BY_LAYOUT}


def record(name, *args, **kw):
    def call(*args, **kw):
        with np.errstate(all="warn"):
            return UFUNCS[name](*args, **kw)
    arrays = [i for i, a in enumerate(args) if isinstance(a, np.ndarray)]
    g.case(name, call, *args, mutates=(*arrays, *(["out"] if "out" in kw else [])), **kw)


def reals(t, n):
    info = np.finfo(t)
    kind = rng.integers(5)
    if kind == 0:
        return np.frombuffer(rng.bytes(n * info.dtype.itemsize), t).copy()
    if kind == 1:
        return (rng.integers(-40, 41, n) / 4).astype(t)
    if kind == 2:
        values = [0, np.inf, np.nan, info.max, info.tiny, info.smallest_subnormal, 1, .5, 3]
        return rng.choice(np.array(values, t), n) * rng.choice(np.array([1, -1], t), n)
    low, high = (info.minexp - info.nmant, info.maxexp + 1) if kind == 3 else (-6, 7)
    return np.ldexp((rng.uniform(.5, 1, n) * rng.choice([-1, 1], n)).astype(t),
                    rng.integers(low, high, n))


def ints(t, n):
    info = np.iinfo(t)
    raw = np.frombuffer(rng.bytes(n * info.dtype.itemsize), t).copy()
    kind = rng.integers(4)
    if kind == 0:
        return raw
    if kind == 1:
        return (raw % 41).astype(t)
    if kind == 2:
        values = [info.min, info.min + 1, info.max, info.max - 1, info.max // 2 + 1, 0, 1, 2, 7]
        return rng.choice(np.array(values, t), n)
    return raw >> rng.integers(0, info.bits, n).astype(t)


def numbers(t, n):
    with np.errstate(all="ignore"):
        if t in "FD":
            a = np.empty(n, t)
            a.real, a.imag = reals(t.lower(), n), reals(t.lower(), n)
            return a
        return reals(t, n) if t in "efd" else ints(t, n)


def shape():
    ndim = rng.choice([0, 1, 2, 3], p=[.06, .5, .32, .12])
    return tuple(int(x) for x in rng.integers(1, {0: 1, 1: 45, 2: 9, 3: 5}[ndim], ndim))


def view(t, s, memory=None):
    """A view with this shape and random strides, of the memory or of its own."""
    size = np.dtype(t).itemsize
    axes = rng.permutation(len(s)) if rng.random() < .3 else range(len(s))[::-1]
    strides, step = [0] * len(s), size * (rng.integers(2, 4) if rng.random() < .3 else 1)
    for i in axes:
        strides[i] = int(step * rng.choice([1, -1], p=[.75, .25]))
        step *= s[i]
    low = sum(min(0, (n - 1) * st) for n, st in zip(s, strides))
    span = sum((n - 1) * abs(st) for n, st in zip(s, strides)) + size
    start = 0
    if memory is None or memory.nbytes < span:
        memory = numbers(t, span // size)
    elif rng.random() < .7:
        start = size * int(rng.integers((memory.nbytes - span) // size + 1))
    return np.ndarray(s, t, memory.view("u1"), start - low, strides)


def whole_call(name, t):
    ufunc, s = UFUNCS[name], shape()
    shared = numbers(t, 3 * int(np.prod(s)) + 4) if rng.random() < .35 else None
    args = []
    for i in range(ufunc.nin):
        if ufunc.nin == 2 and (rng.random() < .1 or t in "FD" and s == ()):
            args.append(numbers(t, 1)[0])
        elif s == () and t in "FD":
            # NumPy distinguishes these from arrays without axes.
            args.append(numbers(t, 1)[0])
        elif i == 1 and rng.random() < .15:
            args.append(view(t, tuple(1 if rng.random() < .5 else n for n in s), shared))
        else:
            args.append(view(t, s, shared))
    kw = {}
    if rng.random() < .6 or shared is not None:
        try:
            types = ufunc.resolve_dtypes((np.dtype(t),) * ufunc.nin + (None,) * ufunc.nout)
        except TypeError:
            return
        s = np.broadcast_shapes(*(np.shape(a) for a in args))
        outs = [view(x.char, s, shared if i == 0 else None)
                for i, x in enumerate(types[ufunc.nin:])]
        kw["out"] = outs[0] if len(outs) == 1 else tuple(outs)
        if rng.random() < .15:
            kw["where"] = rng.random(s) < .6 if s else np.array(True)
    record(name, *args, **kw)


if level == "base":
    # Quotients of 32 bits are calculated with floats, and must not raise errors for that.
    for t in "bBhHiIlL":
        info = np.iinfo(t)
        a = info.max - np.arange(40).astype(t) * np.dtype(t).type(info.max // 90)
        for name in ("floor_divide", "remainder", "divmod"):
            for d in (np.ones(40, t), np.full(40, 2, t), np.full(40, info.max, t)):
                record(name, a, d)
            record(name, a, np.dtype(t).type(1))
            record(name, np.dtype(t).type(info.max), np.arange(1, 41).astype(t))
    # Signalling NaNs of half precision become complex numbers without an error.
    a = np.array([0x7c01, 0xfd00, 0x7e00, 0x3c00] * 5, "u2").view("e")
    record("absolute", a, out=np.zeros(20, "D"))
    record("negative", a, out=np.zeros(20, "D"))
    record("multiply", a, np.ones(20, "D"))
    record("multiply", a[:1], np.ones(1, "D"))

# A single number in place.
for t in "FD":
    for ndim in range(3):
        for _ in range(4):
            a, b = (numbers(t, 1).reshape((1,) * ndim) for _ in range(2))
            record("square", a, out=a)
            a = numbers(t, 1).reshape(b.shape)
            record("multiply", a, b, out=a)
            record("multiply", b, a, out=a)
            record("multiply", a, a, out=a)

for _ in range(400 if level == "base" else 0):
    name = str(rng.choice(list(UFUNCS)))
    whole_call(name, str(rng.choice(list("bBhHiIlLqQefd"))))
for _ in range(120 if level == "base" else 0):
    whole_call(str(rng.choice(["divide", "negative", "conjugate", "reciprocal", "sign"])),
               str(rng.choice(["F", "D"])))
for _ in range(200 if level == "base" else 400):
    whole_call(str(rng.choice(list(BY_LAYOUT))), str(rng.choice(["F", "D"])))
g.save()
