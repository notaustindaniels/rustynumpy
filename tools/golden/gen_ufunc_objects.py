"""Golden cases for elementwise calls with object arrays: casts, buffers, masks, failures."""

import itertools

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_objects", duplicates="skip")
rng = g.rng
UFUNCS = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}


def call(op, args, small=False, **kwargs):
    ufunc = UFUNCS[op]
    mutates = ("out",) if kwargs.get("out") is not None else ()

    def run(*a, **k):
        old = np.setbufsize(16)
        try:
            return ufunc(*a, **k)
        finally:
            np.setbufsize(old)

    g.case(op + " small buffer" if small else op, run if small else ufunc, *args,
           mutates=mutates, **kwargs)


def objects(values, shape=None):
    a = np.empty(len(values), object)
    a[:] = values
    return a if shape is None else a.reshape(shape)


NUMBERS = objects([1, 2**70, 2.5, 3 - 1j, True, -7])
SMALL = objects([1, 2, 3, 4, 5, 6])
OTHERS = {
    "O": SMALL, "?": np.ones(6, bool), "b": np.arange(6, dtype="b"), "l": np.arange(6),
    "Q": np.arange(6, dtype="Q"), "f": np.arange(6, dtype="f") / 4, "d": np.arange(6) / 8,
    "D": np.arange(6) * 1.5j, ">i4": np.arange(6, dtype=">i4"), "U2": np.array(["a"] * 6),
}

# First of all, because NumPy finds the loops of later calls and then gives an answer.
for op in UFUNCS:
    for weak in [0, 1.5, 2j]:
        call(op, (weak, 3), signature=(np.dtype("O"), None, None))

# --- resolve_dtypes ----------------------------------------------------------------------

D = np.dtype
RESOLVED = [np.add, np.subtract, np.multiply, np.true_divide, np.bitwise_and, np.power,
            np.maximum, np.arctan2, np.logical_and, np.equal, np.less]


def resolve(ufunc, dtypes, **kwargs):
    g.case("resolve " + ufunc.__name__, lambda d, **k: ufunc.resolve_dtypes(d, **k), dtypes,
           **kwargs)


for ufunc in RESOLVED:
    for out in [None, D("d"), D("O"), D("?")]:
        resolve(ufunc, (out, D("O"), None), reduction=True)
        resolve(ufunc, (None, D("O"), None), reduction=True, signature=(None, None, out))
    for signature in [(D("O"), D("O"), D("?")), (D("O"), None, None), (None, None, D("O")),
                      (None, None, D("?")), (D("O"),) * 3]:
        for a, b in [("d", "d"), ("O", "O"), ("d", "O")]:
            resolve(ufunc, (D(a), D(b), None), signature=signature)
    for a in ["?", "i", "Q", "d", ">f8", "D", "U3", "M8[s]", "O"]:
        resolve(ufunc, (D(a), D("O"), None))
        resolve(ufunc, (D("O"), D(a), None))
    for number in [int, float, complex]:
        resolve(ufunc, (D("O"), number, None))
        resolve(ufunc, (number, D("O"), D("d")), casting="unsafe")

# --- calls --------------------------------------------------------------------------------

for op, (name, other) in itertools.product(UFUNCS, OTHERS.items()):
    call(op, (NUMBERS, other))
    call(op, (other, NUMBERS))
    call(op, (other, SMALL), order="F")
    if (op, name) != ("add", "U2"):  # has a loop for strings
        call(op, (other, other), dtype=np.dtype("O"))
    call(op, (other.reshape(2, 3).T, SMALL.reshape(3, 2)))
    call(op, (other[::-1], SMALL[:1]))
for op in UFUNCS:
    for weak in [0, 2**70, 1.5, 2j]:
        call(op, (NUMBERS, weak))
        call(op, (weak, NUMBERS))
        call(op, (np.arange(3), weak), dtype=np.dtype("O"))
    call(op, (objects([]), 1))
    call(op, (objects([4], ()), objects([5], ())))
    # Failures in the middle. Without a buffer the results before them stay.
    for bad in [None, "x"]:
        v = objects([1, 2, 3, 4])
        v[2] = bad
        call(op, (v, 1.5))
        call(op, (v, 2), out=objects([0, 0, 0, 0]))
        call(op, (v, 2), out=np.zeros(4), casting="unsafe")
        call(op, (v, 2), out=np.zeros(4, "l"), casting="unsafe")

# Outputs of other dtypes, and results that do not fit into them.
for dtype in ["b", "l", "f", "d", "D", "?", ">f8", "O"]:
    for casting in ["same_kind", "unsafe"]:
        call("add", (SMALL, 1), out=np.zeros(6, dtype), casting=casting)
    call("add", (np.arange(6), 1.5), out=np.zeros(6, dtype), casting="unsafe",
         dtype=np.dtype("O"))
call("add", (NUMBERS, 1), out=np.zeros(6, "l"), casting="unsafe")
call("add", (NUMBERS, 1), out=np.zeros(6, "d"), casting="unsafe")
call("add", (np.arange(6), np.arange(6)), out=objects([None] * 6))
call("add", (np.arange(6), 0.5), out=objects([None] * 6))

# where=
for mask in [np.array([True, False] * 3), np.array(False), np.zeros(6, bool)]:
    for other in [SMALL, np.arange(6) / 8, 2]:
        call("add", (SMALL, other), where=mask, out=objects(["old"] * 6))
        call("add", (SMALL, other), where=mask, out=np.zeros(6), casting="unsafe")

# More than one buffer
for n in [15, 16, 17, 40]:
    many = objects([int(i) for i in rng.integers(-9, 9, n)])
    for other in [np.arange(n), np.arange(n, dtype=">f4"), many[::-1], 2]:
        call("multiply", (many, other), small=True)
        call("add", (many, other), small=True, out=np.zeros(n), casting="unsafe")
        call("add", (many, other), small=True, out=np.zeros((2, n), "l"), casting="unsafe",
             where=rng.integers(0, 3, n) > 0)
    for i in [3, n - 1]:
        bad = many.copy()
        bad[i] = None
        call("add", (bad, np.arange(n)), small=True, out=np.zeros(n), casting="unsafe")
        call("add", (np.arange(n), bad), small=True, out=objects([0] * n))

g.save()
