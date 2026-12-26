"""Golden cases for nan_to_num, real_if_close, iscomplex, isreal, asarray_chkfinite and
numpy.emath."""

import golden
from golden import *  # must come before numpy
import numpy as np
from gen_lib_functions import NUMBERS, OTHERS, SWAPPED, Cases, values

nan, inf = np.nan, np.inf

g = Cases("lib", "type_check", duplicates="skip")
rng = g.rng
PLAIN = (0, 1, -1.5, nan, inf, -inf, 1j, complex(nan, inf), complex(1, -inf), True, "a", b"a", [], [1, nan], [[inf, 1], [2, -inf]], [1j, 2], (1, 2), np.float32(nan), np.float16(inf), np.array(-inf), np.int8(3), 2**64, None)

for dtype in NUMBERS + SWAPPED + OTHERS:
    x = special(dtype) if dtype.names is None else values(dtype, 3)
    for name in ("iscomplex", "isreal", "nan_to_num", "real_if_close", "asarray_chkfinite"):
        g.call(name, x)
        g.call(name, values(dtype, (2, 3)))
        g.call(name, values(dtype, ()))
        g.call(name, values(dtype, (0, 2)))
        for a in layouts(values(dtype, (2, 3))):
            g.call(name, a)
    for options in ({"nan": 5}, {"nan": nan, "posinf": inf}, {"posinf": 7, "neginf": -8}, {"nan": 2.5, "posinf": 300, "neginf": None}, {"nan": 1j}, {"nan": np.float64(1.5)}, {"nan": -inf, "neginf": 9}, {"nan": 1e300, "posinf": 1e300}, {"nan": np.float32(1.5)}, {"nan": np.array(2)}, {"posinf": "a"}):
        if dtype.char == "G" and options in ({"nan": 1j}, {"posinf": "a"}):
            continue  # The message names float128.
        g.call("nan_to_num", x, **options)
    y = x.copy()
    g.call("nan_to_num", y, copy=False, mutates=0)
    y = x.copy()
    g.call("nan_to_num", y, copy=None, posinf=1, mutates=0)
    for order in "CFAK":
        g.call("asarray_chkfinite", values(dtype, (2, 3)), order=order)
    for target in ("f4", "f8", "i4", "c8", "S5", "O"):
        g.call("asarray_chkfinite", x, target)
        g.call("asarray_chkfinite", values(dtype, (2, 2)), dtype=target)
for x in PLAIN:
    for name in ("iscomplex", "isreal", "nan_to_num", "real_if_close", "asarray_chkfinite"):
        g.call(name, x)
    for copy in (True, False, None):
        if isinstance(x, np.ndarray):
            g.call("nan_to_num", x.copy(), copy, mutates=0)
        else:
            g.call("nan_to_num", x, copy)
x = np.array([[nan, inf], [-inf, 1]])
g.call("nan_to_num", x, nan=np.array([7, 8]), posinf=np.array([[1], [2]]), neginf=[5, 6])
g.call("nan_to_num", x, nan=np.zeros(3))
x.flags.writeable = False
g.call("nan_to_num", x, copy=False)
for a in layouts(np.array([[nan, inf, 0], [-inf, 1, nan]])):
    g.call("nan_to_num", a)
    g.call("nan_to_num", a.copy("K"), copy=False, mutates=0)
z = np.array([complex(nan, 1), complex(inf, -inf), complex(1, nan)])
for a in layouts(z):
    g.call("nan_to_num", a, copy=False, mutates=0, nan=3)
for dtype in ("F", "D", "G", ">c8", ">c16"):
    for eps in (0, 1e-14, 1e-13, 1e-7, 1e-5, 1e-4, 1e-3, nan, inf):
        x = np.array([1 + 1j * eps, 5], dtype)
        for tol in (100, 0, 1, 1.5, 1000, 1e-6, 1e-3, 1e6, inf, nan, -1, np.float32(1000), np.float64(1e-3), np.int64(100), np.float16(2), True, 1e300):
            if dtype != "G":  # has another precision
                g.call("real_if_close", x, tol)
    g.call("real_if_close", np.zeros((0, 2), dtype))
    g.call("real_if_close", np.zeros((), dtype), tol=5)
for tol in (np.array([1, 2]), np.array(100), np.array([1000]), 1j):
    g.call("real_if_close", np.array([1 + 1e-14j, 2]), tol)

UNARY = ("sqrt", "log", "log10", "log2", "arccos", "arcsin", "arctanh")


def em(name, *args):
    g.call(name, *args, fn=getattr(np.emath, name))


for dtype in NUMBERS + SWAPPED + OTHERS:
    if dtype.names is not None:
        continue
    x = special(dtype)
    small = (values(dtype, (2, 3)) % 2 if dtype.kind in "iuf" else values(dtype, (2, 3)))
    for name in UNARY:
        em(name, x)
        em(name, small)
        em(name, values(dtype, ()))
        em(name, values(dtype, 0))
        if dtype.kind in "if":
            em(name, -small)
            em(name, np.array([0, 1], dtype))
            em(name, np.array([-1], dtype))
            for a in layouts(-values(dtype, (2, 3))):
                em(name, a)
    for other in "bBlLefdDO":
        if dtype.kind in "iufcb" and dtype.char != "G":  # as complex128 in the port
            for p in ([2, 3], [-1, 2], [0, 0]):
                p = np.array(p).astype(other)
                for y in (values(dtype, 2, 2), np.array([-2, 3]).astype(dtype)):
                    em("power", y, p)
                    em("logn", y, p)
for x in (0, 1, -1, 2, -2, 0.5, -0.5, 1.5, -0.0, nan, inf, -inf, 1j, -1 + 0j, True, [], [1, -1], [[0.5, -2]], [1, 2j], "a", np.float32(-1), np.float16(-1), np.int8(-1), np.int64(-1), 2**70, None):
    for name in UNARY:
        em(name, x)
    for p in (2, -2, 0.5, -0.5, 0, 1j, [1, -1], np.int8(-1), np.array(2)):
        em("power", x, p)
        em("logn", x, p)
        em("logn", p, x)
x = np.concatenate([rng.normal(size=40) * 2, rng.random(20)])
for dtype in "fd":
    for name in UNARY:
        em(name, x.astype(dtype))
        em(name, np.abs(x[:20]).astype(dtype))
g.save()
