"""Golden cases for numpy.fft at its limits: huge numbers of points, many axes, operands of the
ufuncs in every layout, with factors that differ from transform to transform."""

from golden import *  # must come before numpy
import numpy as np
from numpy.fft import _pocketfft_umath as umath

ONE = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"]

g = Golden("fft", "fft_extremes", duplicates="skip")
rng = g.rng


def call(name, *args, **kwargs):
    g.case(name, getattr(np.fft, name), *args, **kwargs)


# More points than fit into memory, or into an integer. Without transforms there may be many.
for name in ONE:
    for n in (2**59, 2**60, 2**62, 2**63 - 2, 2**63 - 1):
        call(name, np.ones(3), n=n)
        call(name, np.ones(3, "e"), n=n, norm="ortho")
        call(name, np.ones((2, 3), "f"), n=n, axis=0, norm="forward")
    for shape in ((0, 3), (0, 0), (3, 0, 2), (0, 2, 3)):
        for n in (2**20, 2**40, 2**58, 2**59, 2**60, 2**62, 2**63 - 1):
            if n == 2**20 or 0 in shape[:-1]:
                call(name, np.ones(shape), n=n)
                call(name, np.ones(shape, "f"), n=n, norm="ortho")
    for shape in ((1,) * 64, (2, *(1,) * 62, 3)):
        for axis in (0, 63, -1, 64):
            call(name, np.ones(shape), axis=axis)
            call(name, np.ones(shape), axis=axis, n=4)
for name in ("fftn", "ifftn", "rfftn", "irfftn", "fft2", "irfft2"):
    for axes in (None, (0,), (1, 0), (0, 0, 0)):
        for s in ((2**62,), (3, 2**62), (2**62, 3), (2**40, 2**40), (-1, -2), (-1, -1, -1), (None, None, None)):
            for shape in ((2, 3), (0, 3), (3,)):
                if not (name.startswith("irfft") and 0 in shape):
                    call(name, np.ones(shape), s=s, axes=axes)


def strided(a):
    """A writeable copy with permuted axes, gaps and negative strides, sometimes not aligned."""
    order = rng.permutation(a.ndim)
    steps = [int(k) for k in rng.choice([1, 1, 2], a.ndim)]
    shape = [a.shape[k] * steps[k] for k in order]
    nbytes = int(np.prod(shape)) * a.itemsize
    start = int(rng.random() < 0.3)
    base = np.full(nbytes + 1, GAP, "u1")[start : start + nbytes].view(a.dtype).reshape(shape)
    b = base.transpose(np.argsort(order))[tuple(slice(None, None, k) for k in steps)]
    b = b[tuple(slice(None, None, int(k)) for k in rng.choice([1, 1, -1], a.ndim))]
    b[...] = a
    return b


for f in (umath.fft, umath.ifft, umath.rfft_n_even, umath.rfft_n_odd, umath.irfft):
    inputs, outputs = "fd" if f.__name__.startswith("r") else "FD", "fd" if f is umath.irfft else "FD"
    for i in range(120):
        lead = [int(n) for n in rng.integers(1, 7, rng.integers(1, 3))]
        points, results = int(rng.integers(1, 11)), int(rng.integers(2, 11))
        char = int(rng.integers(2))
        a = strided(rng.integers(-9, 10, (*lead, points)).astype(inputs[char]))
        factors = strided(rng.integers(-3, 4, lead).astype("fd"[char]) / 2)
        if rng.random() < 0.5:
            factors = factors[:1]
        out = strided(np.zeros((*lead, results), outputs[int(rng.integers(2))]))
        i, j = int(rng.integers(a.ndim)), int(rng.integers(out.ndim))
        axes = [(i,), (), (j,)]
        a, out = np.moveaxis(a, -1, i), np.moveaxis(out, -1, j)
        g.case(f"ufunc {f.__name__}", f, a, factors, axes=axes, out=out, mutates="out")
g.save()
