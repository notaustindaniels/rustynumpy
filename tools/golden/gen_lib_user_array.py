"""Golden cases for numpy.lib.user_array.container."""

import itertools
import operator

from golden import *  # must come before numpy
import numpy as np
from legacy_cases import NUMBERS, OTHERS, SWAPPED, Cases, values
from numpy.lib.user_array import container

g = Cases("lib", "user_array", duplicates="skip")
ALL = NUMBERS + SWAPPED + OTHERS


def parts(r):
    """Containers as arrays, scalars as they are."""
    if isinstance(r, tuple):
        return tuple(map(parts, r))
    return r.array if isinstance(r, container) else r


def make(data, *args, **kwargs):
    c = container(data, *args, **kwargs)
    return c.array, repr(c), str(c), c.shape, c.ndim


for dtype in ALL:
    for shape in ((2, 3), (4,), (), (0,)):
        g.call("container", make, values(dtype, shape))
    for x in layouts(values(dtype, (2, 3))):
        for copy in (True, False, None):
            g.call("container", make, x, copy=copy)
            g.call("container", make, x, np.dtype("f4"), copy)
for data in ([1, 2], 5, [[1.5, 2], [3, 4]], "ab", ["a", "bc"], None, [], np.float32(3), values("f8", (30, 40)), [1, [2, 3]]):
    for dtype in (None, np.dtype("f4"), np.dtype("S")):
        for copy in (True, False, None):
            g.call("container", make, data, dtype=dtype, copy=copy)

BINARY = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "mod": operator.mod, "divmod": divmod, "pow": operator.pow,
    "lshift": operator.lshift, "rshift": operator.rshift, "and": operator.and_, "xor": operator.xor, "or": operator.or_,
    "lt": operator.lt, "le": operator.le, "eq": operator.eq, "ne": operator.ne, "gt": operator.gt, "ge": operator.ge,
}
REFLECTED = ("add", "sub", "mul", "mod", "divmod", "pow", "lshift", "rshift", "and", "xor", "or")
IN_PLACE = {
    "add": operator.iadd, "sub": operator.isub, "mul": operator.imul, "mod": operator.imod, "pow": operator.ipow,
    "lshift": operator.ilshift, "rshift": operator.irshift, "and": operator.iand, "xor": operator.ixor, "or": operator.ior,
}


def shell(a):
    """A container around the array itself."""
    c = container(0)
    c.array = a
    return c


def in_place(op):
    def run(a, b):
        c = shell(a)
        assert op(c, b) is c

    return run


FAST = [np.dtype(c) for c in ("i8", "f4", "c16", "?", "u1", ">i2")]
for dtype in ALL:
    a = values(dtype, (2, 3))
    others = [values(dtype, (2, 3), 4), 2, 2.5, values("i2", 3, 3)]
    if dtype in FAST:
        others += [[1, 2, 3], np.float32(3), True, 1j, values(dtype, 2), np.array(2), a[0, 0], 300, -1, (1, 2, 3)]
    for name in BINARY if dtype in FAST else ("add", "sub", "mul", "eq", "lt", "mod"):
        op = BINARY[name]
        for other in others:
            g.call(f"op.{name}", lambda a, b, op=op: parts(op(shell(a), b)), a, other)
            if name in REFLECTED:
                g.call(f"rop.{name}", lambda a, b, name=name: parts(getattr(shell(a), f"__r{name}__")(b)), a, other)
            # Without a result for negative powers, converted output is garbage.
            if name in IN_PLACE and not (name == "pow" and type(other) is int and other < 0 and not dtype.isnative):
                g.call(f"iop.{name}", in_place(IN_PLACE[name]), a.copy(), other, mutates=0)
        g.call(f"op.{name}", lambda a, b, op=op: parts(op(shell(a), b)), a[1, 1:2].reshape(()), 3)
    for x in layouts(a):
        g.call("op.add", lambda a, b: parts(shell(a) + b), x, 1)
        for name, fn in (("neg", operator.neg), ("invert", operator.invert), ("abs", abs), ("pos", operator.pos)):
            g.call(f"un.{name}", lambda a, fn=fn: parts(fn(shell(a))), x)
        g.call("copy", lambda a: parts(shell(a).copy()), x)
        if dtype.char not in "OT":  # these have addresses
            g.call("tobytes", lambda a: shell(a).tobytes(), x)
        g.call("byteswap", lambda a: parts(shell(a).byteswap()), x)
        for dt in ("f4", "c16", "S2", "?"):
            g.call("astype", lambda a, d: parts(shell(a).astype(d)), x, np.dtype(dt))
        for index in (0, (0, 1), slice(None), (slice(None), 1), (slice(None, None, -1), slice(1, 3)), ..., None, [1, 0], (0, [2, 1]), 5):
            g.call("getitem", lambda a, i: parts(shell(a)[i]), x, index)
    for index, value in itertools.product((0, (0, 1), ..., (slice(None), 1), [1, 0], 5), (1, 2.5, [1, 2, 3], values(dtype, 3), [[1], [2]], "a", None, 1j, 300)):

        def setitem(a, index, value):
            shell(a)[index] = value

        g.call("setitem", setitem, a.copy(), index, value, mutates=0)
g.call("un.pos", lambda a: parts(+shell(a)), np.array(5))
for a in (np.array(5), np.arange(3), np.ones((1, 1)), np.array([5.0]), np.zeros((0, 2))):
    g.call("len", lambda a: len(shell(a)), a)
    g.call("float", lambda a: float(shell(a)), a)

g.save()
