"""Random arrays with unusual strides, shared by generators of layout tests."""

import golden  # noqa: F401  (must come before numpy)
import numpy as np


def random_shape(rng, max_ndim=4, lengths=(1, 1, 2, 2, 3, 3, 4, 0)):
    """Random shape; one in a few dozen has a zero."""
    ndim = int(rng.integers(0, max_ndim + 1))
    weights = np.array([1.0 if n else 0.15 for n in lengths])
    return tuple(int(n) for n in rng.choice(lengths, size=ndim, p=weights / weights.sum()))


def random_view(rng, dtype, max_ndim=4, max_bytes=400, broadcast=True):
    """View of a small block with random steps, order of axes and new axes."""
    dtype = np.dtype(dtype)
    while True:
        shape = random_shape(rng, max_ndim)
        kind = rng.integers(0, 6)
        # A few arrays are plain, most have gaps, turned axes or both.
        steps = [1] * len(shape) if kind < 2 else [int(s) for s in rng.choice([1, 1, 1, -1, 2, -2], size=len(shape))]
        full = tuple(n * abs(s) + int(rng.integers(0, 2)) * (kind > 3) for n, s in zip(shape, steps))
        count = int(np.prod(full, dtype=int))
        if count * dtype.itemsize <= max_bytes:
            break
    data = rng.integers(0, 100, size=count).astype("i1")
    if dtype.kind == "V":
        block = np.frombuffer(rng.bytes(count * dtype.itemsize), "u1").copy().view(dtype)
    else:
        block = data.astype(dtype)
    order = rng.choice(["C", "C", "F"])
    a = block.reshape(full, order=order)
    a = a[(*(slice(None, None, s) for s in steps), ...)][(*(slice(0, n) for n in shape), ...)]
    if kind % 2 and a.ndim > 1:
        a = a.transpose(rng.permutation(a.ndim).tolist())
    if a.ndim < max_ndim and rng.integers(0, 6) == 0:
        at = int(rng.integers(0, a.ndim + 1))
        a = a[(slice(None),) * at + (None, ...)]
        if broadcast and rng.integers(0, 2):
            target = a.shape[:at] + (int(rng.integers(1, 4)),) + a.shape[at + 1 :]
            a = np.lib.stride_tricks.as_strided(a, target, a.strides)
    return a


def random_target(rng, size, max_ndim=5):
    """Random shape with `size` elements, ones and sometimes a -1."""
    ndim = int(rng.integers(0 if size == 1 else 1, max_ndim + 1))
    shape = [1] * ndim
    rest = size
    if size == 0:
        shape = [int(n) for n in rng.integers(1, 4, size=ndim)]
        shape[int(rng.integers(0, ndim))] = 0
        rest = 1
    factor = 2
    while rest > 1:
        while rest % factor:
            factor += 1
        shape[int(rng.integers(0, ndim))] *= factor
        rest //= factor
    if ndim and rng.integers(0, 3) == 0:
        shape[int(rng.integers(0, ndim))] = -1
    return tuple(shape)
