"""What the cases made by run.py use besides Python itself.

To try a case by hand, start the interpreter in this directory, `from prelude import *`, and paste it.
"""

import datetime  # noqa: F401
import math
import operator  # noqa: F401
import pickle  # noqa: F401
import random
from decimal import Decimal  # noqa: F401
from fractions import Fraction

import numpy as np
from numpy.lib import recfunctions as rfn  # noqa: F401
from numpy.lib import scimath, stride_tricks  # noqa: F401

FLOATS = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.75, -2.5, 1e-3, 1e3, 7.0, 1e10, 1e-310, 1e300,
          float("inf"), -float("inf"), float("nan")]
WORDS = ["", "a", "B", "abc", "Abc", " a b ", "12", "-3", "1.5", "nan", "zz", "xyx", "a\tb", "True", "\u00e9", "x\nyz"]


class Sub(np.ndarray):
    """A subclass without any behaviour of its own."""


class Info(np.ndarray):
    """A subclass with an attribute that views inherit."""

    def __array_finalize__(self, obj):
        self.info = getattr(obj, "info", "new")


class Duck:
    """Something that only knows how to become an array."""

    def __init__(self, array):
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return np.array(self.array, dtype=dtype, copy=copy)

    def __hash__(self):
        return 1

    def __repr__(self):
        return "Duck()"


class Defers:
    """Takes over ufuncs and functions, and tells what it got."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return ufunc.__name__, method, len(inputs), sorted(kwargs)

    def __array_function__(self, func, types, args, kwargs):
        return func.__name__, len(types), len(args), sorted(kwargs)


def value(dtype, rnd):
    """A random Python object that an element of the dtype can hold."""
    kind = dtype.kind
    if kind == "b":
        return rnd.random() < 0.5
    if kind in "iu":
        bits = 8 * dtype.itemsize - (kind == "i")
        low, high = (-(1 << bits) if kind == "i" else 0), (1 << bits) - 1
        return rnd.choice([0, 1, 2, 3, 4, 5, 7, 10, 100, low, high, high - 1, max(low, -1), max(low, -3),
                           rnd.randint(low, high)])
    if kind == "f":
        return rnd.choice(FLOATS) if rnd.random() < 0.4 else round(rnd.uniform(-10, 10), 3)
    if kind == "c":
        half = np.dtype("f8")
        return complex(value(half, rnd), value(half, rnd))
    if kind in "SUT":
        text = rnd.choice(WORDS)
        return text.encode("ascii", "replace") if kind == "S" else text
    if kind in "mM":
        number = rnd.choice([0, 1, -1, 2, 7, 59, 365, 10000, -5000, None])
        make = np.timedelta64 if kind == "m" else np.datetime64
        return make("NaT" if number is None else number, np.datetime_data(dtype)[0])
    if kind == "O":
        return rnd.choice([0, 1, 2, -3, 7, 1.5, -0.5, 10**20, Fraction(1, 3), True, 2 + 1j]
                          if rnd.random() < 0.93 else [None, "ab", [1], Decimal(2)])
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        return [value(base, rnd) for _ in range(shape[0])] if len(shape) == 1 else value(base, rnd)
    if dtype.names:
        return tuple(value(dtype[i], rnd) for i in range(len(dtype.names)))
    return bytes(rnd.randrange(256) for _ in range(dtype.itemsize))


def tame(x):
    """Whether a number is finite and of ordinary size."""
    return not isinstance(x, (int, float, complex)) or abs(x) < 1e6


def mk(dtype, shape=(), seed=0, layout=""):
    """An array with random contents. The letters of `layout` choose how it lies in memory."""
    rnd, dtype = random.Random(seed), np.dtype(dtype)
    with np.errstate(all="ignore"):
        a = np.zeros(math.prod(shape), dtype)
        for i in range(len(a)):
            x = value(dtype, rnd)
            while "n" in layout and not tame(x):  # ordinary numbers only
                x = value(dtype, rnd)
            a[i] = x
    a = a.reshape(shape)
    back = (slice(None, None, -1),) * a.ndim
    for letter in layout:
        if letter == "F":  # Fortran order
            a = np.asfortranarray(a) if a.ndim else a
        elif letter == "r":  # negative strides
            a = a[back].copy()[back]
        elif letter == "s" and a.ndim:  # a gap after every element
            wide = np.zeros((*a.shape[:-1], 2 * a.shape[-1]), a.dtype)
            wide[..., ::2] = a
            a = wide[..., ::2]
        elif letter == "u" and not a.dtype.hasobject:  # unaligned
            raw = np.zeros(a.size * a.itemsize + 1, "u1")[1:]
            if a.size and a.itemsize:
                raw = raw.view(a.dtype).reshape(a.shape)
                raw[...] = a
                a = raw
        elif letter == "b":  # the other byte order
            a = a.astype(a.dtype.newbyteorder())
        elif letter == "c" and a.ndim and a.shape[0]:  # one row for all
            a = np.broadcast_to(a[:1], a.shape)
        elif letter == "w":
            a.flags.writeable = False
        elif letter == "x":
            a = a.view(Sub)
        elif letter == "i":
            a = a.view(Info)
        elif letter == "m" and a.ndim == 2:
            a = np.asmatrix(a)
        elif letter == "M":
            mask = [rnd.random() < 0.3 for _ in range(a.size)]
            a = np.ma.array(a, mask=np.array(mask, "?").reshape(a.shape))
    return a
