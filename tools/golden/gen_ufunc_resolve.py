"""Golden cases for `ufunc.resolve_dtypes`, and for `ufunc.types`."""

import itertools

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_resolve", duplicates="skip")
D = np.dtype
UFUNCS = [np.add, np.subtract, np.multiply, np.true_divide, np.bitwise_and, np.left_shift,
          np.power, np.maximum, np.arctan2, np.logical_and, np.equal, np.less]


def resolve(ufunc, dtypes, **kwargs):
    g.case(ufunc.__name__, lambda d, **k: ufunc.resolve_dtypes(d, **k), dtypes, **kwargs)


# Wrong signatures come first: NumPy keeps loops of earlier calls and then finds them.
SIGNATURES = [
    (D("f"), D("d"), None), (D("d"), D("d"), D("f")), (D("d"), None, None),
    (None, None, D("f")), (None, None, None), (D("i"),) * 3, (D("?"), None, D("?")),
]
FEW = [D("?"), D("b"), D("i"), D("L"), D("e"), D("f"), D(">f8"), D("D"), int, float, complex]
for ufunc in [np.add, np.true_divide]:
    for signature in SIGNATURES:
        for a, b in itertools.product([D("i"), D("f"), D("d"), int, float], repeat=2):
            resolve(ufunc, (a, b, None), signature=signature)
for a in "?bilfD":
    resolve(np.less, (None, D(a), None), reduction=True)
for ufunc in UFUNCS:
    for a, b in itertools.product(FEW, repeat=2):
        if (a, b) != (int, int) or ufunc not in (np.equal, np.less):  # special loops
            resolve(ufunc, (a, b, None))
for casting in ["no", "equiv", "safe", "same_kind", "unsafe"]:
    for a, b in [(D(">i4"), int), (D("f"), float), (D("f"), complex), (D("i"), D("d"))]:
        resolve(np.add, (a, b, None), casting=casting)
        for out in [D("i"), D(">f8"), D("f"), D("S3")]:
            resolve(np.add, (a, b, out), casting=casting)

# Reductions
for ufunc in [np.add, np.multiply, np.subtract, np.true_divide, np.logical_and, np.maximum]:
    for a in "?bBhilLqQefdDF":
        resolve(ufunc, (None, D(a), None), reduction=True)
        for out in "bidfD":
            resolve(ufunc, (D(out), D(a), None), reduction=True)
        for s in "bdf":
            resolve(ufunc, (None, D(a), None), signature=(D(s), None, None), reduction=True)
            resolve(ufunc, (None, D(a), None), signature=(D(s), None, None), reduction=True,
                    casting="unsafe")

# Mistakes
for dtypes in [(), (D("d"), D("d")), (D("d"),) * 4, (None, D("d"), None), (D("d"), None, None),
               (int, int, int), (D("d"), D("d"), float)]:
    for reduction in [False, True]:
        if dtypes[1:2] != (int,) or not reduction:  # NumPy crashes
            resolve(np.add, dtypes, reduction=reduction)
resolve(np.add, (None, D("d"), D("d")), reduction=True)
resolve(np.add, (None, D("d"), None), reduction=True, signature=(None, None, D("d")))
g.case("negative", lambda d, **k: np.negative.resolve_dtypes(d, **k), (None, D("d")),
       reduction=True)
g.case("negative", lambda d, **k: np.negative.resolve_dtypes(d, **k), (int, None))
g.case("divmod", lambda d, **k: np.divmod.resolve_dtypes(d, **k), (D("i"), 3.0.__class__, None, None))

for name in ["add", "subtract", "multiply", "divide", "sin", "divmod", "isnan", "ldexp", "matmul"]:
    g.case("types", lambda n: getattr(np, n).types, name)
g.save()
