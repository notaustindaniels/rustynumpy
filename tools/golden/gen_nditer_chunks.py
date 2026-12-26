"""Golden cases for reductions with `nditer` that start and end anywhere.

NumPy goes through the elements without buffers here, which is what a buffered iterator has to
do as well. NumPy's own buffered iterators lose elements if they start inside of a chunk.
"""

import numpy._core._multiarray_tests as helpers

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

g = Golden("core", "nditer_chunks", duplicates="skip")
rng = g.rng


def reduction(x, y, op_axes, order, start, end):
    """`y = 3 * y + x` for the elements from `start` to `end`: depends on their order."""
    flags = ["reduce_ok", "ranged", "multi_index"]
    op_flags = [["readonly"], ["readwrite"]]
    y = y.copy()
    it = np.nditer([x, y], flags, op_flags, op_axes=op_axes, order=order)
    if end > start:
        it.iterrange = start, end
        for a, b in it:
            b[...] = b * 3 + a
    return y


def too_large(shapes, axis, mode):
    helpers.test_nditer_too_large(tuple(np.empty(s, "i1") for s in shapes), axis, mode)


for _ in range(250):
    ndim = int(rng.integers(1, 5))
    shape = rng.integers(1, 5, ndim).tolist()
    x = rng.integers(0, 1000, shape).astype(">u4" if rng.random() < 0.5 else "u8")
    x = x.transpose(rng.permutation(ndim))
    for i in range(ndim):
        if rng.random() < 0.3:
            x = np.flip(x, i)
    keep = [i for i in range(ndim) if rng.random() < 0.5]
    axes = [keep.index(i) if i in keep else -1 for i in range(ndim)]
    y = rng.integers(0, 9, [x.shape[i] for i in keep]).astype(">u8" if rng.random() < 0.5 else "u8")
    order = "CFAK"[int(rng.integers(4))]
    start, end = sorted(rng.integers(0, x.size + 1, 2).tolist())
    args = x, y, [list(range(ndim)), axes], order
    g.case("reduction", reduction, *args, 0, x.size)
    g.case("reduction", reduction, *args, start, x.size)
    g.case("reduction", reduction, *args, start, end)

shapes = [[1024 if j == 2 * i else 1 for j in range(14)] for i in range(7)]
for mode in range(8):
    for axis in -1, 0, 1, 6, 13, 14:
        g.case("too_large", too_large, shapes, axis, mode)
g.save()
