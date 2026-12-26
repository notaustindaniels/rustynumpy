"""Ufuncs with loops for objects, on whole arrays: calls with other dtypes, layouts, outputs and
masks, reductions and their relatives, ufuncs without such a loop, and the calls of NumPy's own
tests (`test_ufunc.py`, `test_umath.py`, `test_numeric.py`)."""

import itertools

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "object_loops", duplicates="skip")
rng = g.rng
O = np.dtype("O")
umath = np._core.umath
UFUNCS = sorted({u for u in [*vars(np).values(), *vars(umath).values()] if isinstance(u, np.ufunc)},
                key=lambda u: u.__name__)
WITH_LOOP = [u for u in UFUNCS if u.signature is None and any("O" in t for t in u.types)]
BINARY = [u for u in WITH_LOOP if u.nin == 2 and u.nout == 1]
REDUCED = [u for u in BINARY if "OO->O" in u.types]


def objects(values, shape=None):
    a = np.empty(len(values), object)
    for i, v in enumerate(values):
        a[i] = v
    return a if shape is None else a.reshape(shape)


def record(name, f, *args, **kwargs):
    try:
        g.case(name, f, *args, **kwargs)
    except Unencodable as e:
        if "cannot record" not in str(e) and "longdouble" not in str(e):
            raise


def call(u, *args, **kwargs):
    record(u.__name__, u, *args, mutates="out" if "out" in kwargs else (), **kwargs)


def method(u, name, *args, **kwargs):
    record(f"{u.__name__}.{name}", getattr(u, name), *args,
           mutates="out" if "out" in kwargs else (), **kwargs)


def numbers(n, kind=None):
    kind = kind or rng.choice(["int", "mixed", "bool", "float"])
    if kind == "bool":
        return objects([bool(v) for v in rng.integers(0, 2, n)])
    if kind == "float":
        return objects([float(v) / 4 for v in rng.integers(-9, 9, n)])
    values = [int(v) for v in rng.integers(-6, 7, n)]
    if kind == "mixed":
        for i in rng.choice(n, n // 2, replace=False) if n else []:
            values[i] = [1.5, True, 2**65, 0, 3.0, -0.25][rng.integers(6)]
    return objects(values)


SMALL = (np.power, np.left_shift, np.right_shift)  # only for small numbers


# --- reductions and their relatives -----------------------------------------------------------
# First of all, because for comparisons without a dtype NumPy words the error in another way after
# certain calls.

for u in REDUCED:
    small = u in SMALL
    for _ in range(14):
        ndim = int(rng.integers(1, 4))
        shape = tuple(int(n) for n in rng.integers(1, 4, ndim))
        a = numbers(int(np.prod(shape)), "bool" if small else None).reshape(shape)
        if rng.random() < 0.3:
            a = np.asfortranarray(a)
        if rng.random() < 0.3:
            a = a[..., ::-1]
        axis = int(rng.integers(-ndim, ndim))
        kwargs = {"axis": axis if rng.random() < 0.7 else None if rng.random() < 0.5 else tuple(range(ndim))}
        if rng.random() < 0.4:
            kwargs["keepdims"] = True
        if rng.random() < 0.4:
            kwargs["initial"] = [1, 2.5, True, 2**70][rng.integers(4)]
        if rng.random() < 0.4:
            kwargs["where"] = rng.integers(0, 3, shape) > 0
        method(u, "reduce", a, **kwargs)
        method(u, "accumulate", a, axis=axis)
        n = shape[axis]
        method(u, "reduceat", a, np.sort(rng.integers(0, n, 3)), axis=axis)
        method(u, "reduceat", a, rng.integers(0, n, 3), axis=axis)
        if ndim < 3:
            method(u, "outer", a, numbers(2, "int" if not small else "bool"))
    for shape in [(0,), (0, 2), (2, 0)]:
        a = objects([], shape)
        for axis in [0, None]:
            method(u, "reduce", a, axis=axis)
            method(u, "reduce", a, axis=axis, initial=3)
        method(u, "accumulate", a)
    method(u, "reduce", objects([3], ()), axis=None)
    method(u, "reduce", objects([5]))
    method(u, "reduce", objects([5]), initial=None)
    method(u, "reduce", objects(["a", "b"]))
    method(u, "reduce", objects([3, None, 2]))
    method(u, "accumulate", objects([1, 2, None, 2]))
    method(u, "accumulate", objects([1, 2, None, 2]), out=objects([7, 7, 7, 7]))
    method(u, "reduceat", objects([1, None, 2]), np.array([1, 2]))
    method(u, "reduceat", objects([1, None, 2]), np.array([0, 2]))
    method(u, "reduce", np.array([1, 2, 1]), dtype=O)
    method(u, "accumulate", np.array([True, False, True]), dtype=O)
    method(u, "reduce", numbers(4, "bool"), out=np.zeros((), "i8"))
    method(u, "reduce", numbers(4, "bool"), out=objects(["old"], ()))
for u in [np.equal, np.less, np.not_equal, np.greater]:
    method(u, "reduce", objects([1, 1, True]))
    method(u, "reduce", objects([1, 1, True]), dtype=O)
    method(u, "reduce", objects([1, 1, True]), dtype=np.dtype("?"))
    method(u, "accumulate", objects([1, 1, True]))
    method(u, "outer", objects([1, 2]), objects([2, 1.0]))

# --- calls ----------------------------------------------------------------------------------

def layout(a):
    """The same values with other strides, or in a structure where they are not aligned."""
    kind = rng.integers(5)
    if kind == 0:
        b = np.full(2 * len(a), None)
        b[::2] = a
        return b[::2]
    if kind == 1:
        return a[::-1].copy()[::-1]
    if kind == 2:
        b = np.empty(len(a), "i1,O")
        b["f0"] = 7
        b["f1"] = a
        return b["f1"]
    return a


for u in WITH_LOOP:
    for _ in range(12):
        n = int(rng.integers(1, 6))
        kind = "int" if u in SMALL else None
        args = [layout(numbers(n, kind)) for _ in range(u.nin)]
        if u in SMALL:
            args[1] = objects([abs(v) for v in args[1]])
        elif u.nin > 1 and rng.random() < 0.5:
            args[rng.integers(u.nin)] = rng.integers(1, 7, n).astype(rng.choice(["b", "u8", "f4", ">f8", "?", "e"]))
        kwargs = {}
        if rng.random() < 0.5:
            out = rng.choice(["O", "O", "O", "f8", "i4", "?", "U4"])
            kwargs["out"] = layout(numbers(n, "int")) if out == "O" else np.zeros(n, out)
            if rng.random() < 0.7:
                kwargs["casting"] = "unsafe"
            if rng.random() < 0.4:
                kwargs["where"] = rng.integers(0, 2, n) > 0
        call(u, *args, **kwargs)
    # in place, and an output that lies over the next elements of an input
    a = numbers(5, "int")
    if u in SMALL:
        a = objects([abs(v) for v in a])
    b = a.copy()
    call(u, *[b] * u.nin, out=b, casting="unsafe")
    call(u, *[a[:-1]] * u.nin, out=a[1:], casting="unsafe")
    for shape in [(), (0,), (1, 1), (2, 0)]:
        call(u, *[objects([2] * int(np.prod(shape)), shape)] * u.nin)

# numbers and texts next to objects
for u in REDUCED:
    for x, y in [(objects(["a", "b"]), "c"), (objects([3, None]), 2), (2, objects([3, 5])), (objects([3, 2.0]), 2.5),
                 (objects([1, 2]), np.array(["a", "b"])), (np.array(3), objects([1, 2]))]:
        call(u, x, y)

# ufuncs without a loop for objects
for u in UFUNCS:
    if u not in WITH_LOOP and u.signature is None:
        call(u, *[objects([1, 2])] * u.nin)
        call(u, *[np.array([1, 2])] * u.nin, dtype=O)
        call(u, *[objects([1, 2])] * u.nin, out=np.zeros(2), casting="unsafe") if u.nout == 1 else None

# --- the calls of NumPy's tests -----------------------------------------------------------------

a = objects([3, None, True, False, "test", ""])
for u in [np.logical_or, np.logical_and, np.logical_xor]:
    for other in [None, True, 12, "blah"]:
        call(u, a, objects([other], ()))
        call(u, objects([other], ()), a)
    method(u, "reduce", a)
    for text in [["1", "hi", "0"], ["", ""]]:
        call(u, objects(text), objects(text))
        method(u, "reduce", objects(text))
call(np.logical_not, a)
x = objects([[1], [2, 3]])
method(np.add, "reduce", x, initial=objects([[0]], ()), where=np.array([False, True]))
method(np.add, "reduce", objects([[1], [1], [1]]), out=objects([[]], ()))
for u, values in itertools.product([np.add, np.maximum, np.multiply, np.logical_or, np.logical_and],
                                   [["a", "b", "c"], [True, False, True], [1], [(1,), (2, "a")]]):
    method(u, "reduce", objects(values))
for item in [[1], (2,)]:
    a = objects([item] * 4)
    method(np.add, "accumulate", a, out=a)
    a = objects([item] * 4)
    method(np.add, "reduceat", a, np.arange(4), out=a)
    a = objects([item] * 4 + [1] * 4, (2, 4))
    method(np.add, "accumulate", a, axis=-1, out=a)
    a = objects([item] * 4 + [1] * 4, (2, 4))
    method(np.add, "reduceat", a, np.arange(4), axis=-1, out=a)
for u in [np.equal, np.not_equal]:
    a = objects([np.array([1, 2, 3]), None])
    call(u, a, a)
    a = objects([float("nan")])
    call(u, a, a)
    call(u, a, a, dtype=O)
    call(u, 1, np.array([1]), dtype=O)
foo = np.array([-0.1, 0, 0.1, np.nan])
call(np.sign, foo[:3].astype(object))
call(np.sign, foo.astype(object))
call(np.sign, foo.astype(object), out=objects(["old"] * 4))
for x, y in [([12, 120], [20, 200]), ([12, -12, 12, -12], [20, 20, -20, -20]), ([0, 6, 2**70], [0, 0, 2**65]),
             ([1.5, 6.0], [0.5, 4])]:
    call(np.gcd, objects(x), objects(y))
    call(np.lcm, objects(x), objects(y))
numbers12 = objects([-2.5, 2.5, 3, True, 1e300])
for u in [np.floor, np.ceil, np.trunc, np.rint, np.reciprocal]:
    call(u, numbers12)
call(np.reciprocal, objects([4, 0]))
for lo, hi in [(1, 5), (5, 1), (2.5, None), (None, 3)]:
    call(umath.clip, objects(list(range(10))), objects([lo], ()), objects([hi], ()))
call(np.bitwise_or, np.ones(3), np.zeros(3), out=np.ones(3))
call(np.bitwise_or, np.ones(3), np.zeros(3), dtype=O)
for u in [np.sqrt, np.exp, np.conjugate, np.isnan, np.arctan2, np.hypot, np.logaddexp]:
    call(u, *[objects([1.5, 2, None])] * u.nin)

g.save()
