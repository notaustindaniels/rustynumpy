"""Products of complex numbers with the fused operations that NumPy uses on CPUs with AVX2.

Needs such a CPU. The strides, alignments and sizes decide which of its loops runs.
"""

import os

os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4 AVX512_ICL AVX512_SPR"

from golden import *  # must come before numpy
import numpy as np

assert np._core._multiarray_umath.__cpu_features__["X86_V3"]
g = Golden("core", "ufunc_fused", duplicates="skip")
rng = np.random.default_rng(3)


def numbers(shape, dtype, step=1, swapped=False, offset=0):
    """Random numbers with a step along the last axis; 0 repeats one of them."""
    n = shape[-1] if shape else 1
    full = (*shape[:-1], max(n * abs(step), 1))
    values = (rng.standard_normal(full) + 1j * rng.standard_normal(full)).astype(dtype)
    if swapped:
        values = values.astype(values.dtype.newbyteorder())
    if offset:
        raw = np.zeros(values.nbytes + offset, "u1")
        moved = np.ndarray(full, values.dtype, raw, offset)
        moved[...] = values
        values = moved
    if step == 0:
        return np.broadcast_to(values, shape)
    return (values[..., ::step] if shape else values[0:1].reshape(()))


def buffered(size):
    def call(*args, **kwargs):
        old = np.setbufsize(size)
        try:
            return np.multiply(*args, **kwargs)
        finally:
            np.setbufsize(old)

    return call


STEPS = [(1, 1), (0, 1), (1, 0), (0, 2), (3, 0), (2, 3), (-1, 1), (1, -2), (0, -1), (-1, -1)]
for dtype in ("F", "D"):
    for n in (1, 3, 17):
        for a, b in STEPS:
            g.case("call", np.multiply, numbers((n,), dtype, a), numbers((n,), dtype, b))
        for a, b, o in [(1, 1, 2), (1, 1, -1), (2, 0, -3), (-1, -1, -1), (0, 1, 3)]:
            g.case("into", np.multiply, numbers((n,), dtype, a), numbers((n,), dtype, b),
                   out=numbers((n,), dtype, o), mutates=("out",))
        x = numbers((n,), dtype)
        g.case("into", np.multiply, x, numbers((n,), dtype), out=x, mutates=("out",))
        g.case("into", np.multiply, numbers((n,), dtype, 0), x, out=x, mutates=("out",))
        g.case("into", np.multiply, x, x[::-1], out=x, mutates=("out",))
    for _ in range(3):
        for shapes in [((), ()), ((1,), ()), ((), (1, 1)), ((1, 1), (1, 1))]:
            for kw in [{}, {"swapped": True}, {"offset": 1}, {"offset": dtype == "F" and 4 or 8}]:
                a, b = numbers(shapes[0], dtype, **kw), numbers(shapes[1], dtype)
                g.case("call", np.multiply, a, b)
                g.case("call", np.multiply, b, a)
    for shape in [(40,), (3, 7), (2, 3, 5), (5, 1)]:
        for swapped in [(1, 0), (0, 1), (1, 1)]:
            a, b = (numbers(shape, dtype, pick, s) for pick, s in zip((1, -1), swapped))
            g.case("buffer 16", buffered(16), a, b)
            g.case("buffer 16", buffered(16), a, b.T[..., :1] if len(shape) == 1 else b[:1])
    a = numbers((9, 4), dtype)
    g.case("call", np.multiply, a, numbers((4, 9), dtype).T)
    g.case("call", np.multiply, a, numbers((9, 1), dtype))
    g.case("call", np.multiply, a, 0.1 - 0.7j)
    g.case("call", np.multiply, 0.3, a[::2, ::3])
g.save()
