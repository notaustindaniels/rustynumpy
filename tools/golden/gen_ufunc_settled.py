"""Golden cases for calls in which the type resolver settles on other classes than those that
led to the loop, as in `np.add(i1, i1, signature="mm->m", casting="unsafe")`."""

import itertools

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_settled", duplicates="skip")
UFUNCS = {f.__name__: f for f in [np.add, np.subtract, np.multiply, np.equal, np.less,
                                  np.not_equal, np.greater_equal]}


def values(dtype, shape):
    dt = np.dtype(dtype)
    size = int(np.prod(shape))
    if dt.kind in "SV":
        raw = g.rng.integers(97, 100, size * dt.itemsize).astype("u1").tobytes()
        return np.frombuffer(raw, dt).reshape(shape)
    return g.rng.integers(0, 2 if dt.kind == "b" else 12, shape).astype(dt)


SIGNATURES = {
    "add": ["mm->m", "Mm->M", "mM->M"], "subtract": ["mm->m", "Mm->M", "MM->m"],
    "multiply": ["mq->m", "qm->m", "md->m", "dm->m"],
    "equal": ["MM->?", "mm->?"], "not_equal": ["MM->?", "mm->?"],
    "less": ["MM->?", "mm->?"], "greater_equal": ["MM->?", "mm->?"],
}


def calls(part, kinds, shapes, **kwargs):
    for name, signatures in SIGNATURES.items():
        for signature, (a, b), (s, t) in itertools.product(signatures, kinds, shapes):
            for casting in ["unsafe", "same_kind"]:
                g.case(f"{part} {name}", UFUNCS[name], values(a, s), values(b, t),
                       signature=signature, casting=casting, **kwargs)


SHAPES = [((5,), (5,)), ((2, 3), (3,)), ((0,), (0,)), ((), ())]
# Arithmetic of numbers has kernels, comparisons are for the dtypes without any loop.
for name in ["equal", "not_equal", "less", "greater_equal"]:
    comparisons = SIGNATURES.pop(name)
calls("numbers", [(c, c) for c in "bhilBfd"] + [("b", "d"), ("i", "h")], SHAPES)
SIGNATURES = {name: comparisons for name in ["equal", "not_equal", "less", "greater_equal"]}
for kwargs in [{}, {"where": np.zeros(5, bool)}, {"where": np.array([1, 0, 0, 1, 1], bool)}]:
    shapes = SHAPES[:1] if kwargs else [*SHAPES, ((2,), (3,)), ((0, 1), (3,))]
    calls("strings", [("S5", "S5"), ("V3", "V3"), ("S3", "V3")], shapes, **kwargs)
g.save()
