"""Small arrays and random index expressions, shared by the generators for indexing, item
selection and `ufunc.at`."""

import golden
import numpy as np

INTEGERS = [np.dtype(c) for c in "bBhHiIlLqQ"]
ODD_LAYOUTS = ["F", "strided", "reversed", "transposed", "unaligned", "byteswapped", "readonly"]
SHAPES = [(), (1,), (3,), (4,), (2, 3), (3, 1), (1, 3), (2, 1, 3), (2, 2), (0,), (1, 0)]

VALUES = [np.dtype(c) for c in "?bBhHiIlLqQefdFD"]
TYPES = VALUES + [
    np.dtype(c)
    for c in (">i2", ">f8", ">c8", "S3", "U4", ">U2", "M8[s]", "m8[ms]", "m8", "V3", "V16", "S16")
] + [np.dtype("i4,f8"), np.dtype("i2,(2,)u1"), np.dtype("O"), np.dtype("i2,O"), golden.StringDType()]



def pick(rng, items):
    return items[int(rng.integers(0, len(items)))]


def values(dtype, shape, start=1):
    """Small values that every dtype can hold."""
    shape = (shape,) if isinstance(shape, int) else shape
    n = int(np.prod(shape))
    dtype = np.dtype(dtype)
    if dtype.names:
        out = np.zeros(shape, dtype)
        for i, name in enumerate(dtype.names):
            field = out[name]
            grid = np.arange(start + i, start + i + n) % 100
            field[...] = grid.reshape(shape + (1,) * (field.ndim - len(shape)))
        return out
    numbers = np.arange(start, start + n) % 120
    if dtype.kind == "b":
        return (numbers * 7 % 5 % 2).astype(bool).reshape(shape)
    if dtype.kind == "V":
        size = dtype.itemsize
        return np.array([bytes([i, 7, 9]).ljust(size, b"x") for i in numbers.tolist()], dtype).reshape(shape)
    if dtype.kind == "O":
        return numbers.astype(object).reshape(shape)
    if dtype.kind in "SUT":
        return np.array([str(i) for i in numbers.tolist()], dtype).reshape(shape)
    if dtype.kind in "mM" and np.datetime_data(dtype)[0] == "generic":
        return numbers.view(dtype).reshape(shape)
    return numbers.astype(dtype).reshape(shape)


def relayout(rng, a):
    """`a` in a random memory layout, usually the plain one."""
    if rng.integers(0, 3) or a.dtype.char in "gG":
        return a
    found = list(golden.layouts(a, only=[pick(rng, ODD_LAYOUTS)]))
    return found[0] if found else a


def positions(rng, n, shape, errors=0.02):
    """Index array for an axis of length `n`; sometimes one position is out of bounds."""
    low, high = (-n, n) if n else (-1, 1)
    dtype = pick(rng, INTEGERS) if rng.integers(0, 3) == 0 else np.dtype("l")
    if dtype.kind == "u":
        low = 0
    values = np.asarray(rng.integers(low, high, size=shape))
    if values.size and rng.random() < errors:
        values = values.copy()
        values.flat[int(rng.integers(0, values.size))] = pick(rng, [n, n + 3] + [-n - 1] * (low < 0))
    return relayout(rng, values.astype(dtype))


def compatible(rng, shape):
    """Shape that broadcasts to `shape`."""
    shape = [1 if rng.integers(0, 4) == 0 else n for n in shape]
    return tuple(shape[int(rng.integers(0, len(shape) + 1)) if rng.integers(0, 3) == 0 else 0 :])


def random_slice(rng, n):
    def end():
        return None if rng.integers(0, 2) else int(rng.integers(-n - 2, n + 3))

    return slice(end(), end(), pick(rng, [None, None, None, 1, 2, -1, -2, 3]))


def random_index(rng, shape, fancy=0.4, errors=0.02):
    """Tuple of integers, slices, new axes, an ellipsis, index arrays and masks for an
    array of the given shape."""
    common = pick(rng, SHAPES if rng.integers(0, 3) == 0 else SHAPES[1:9])
    parts, axis, dots = [], 0, False
    if rng.random() < errors:
        shape = shape + (3,)
    while True:
        kind = rng.random()
        if kind < 0.06 and len(parts) < 8:
            parts.append(None)
            continue
        if kind < 0.12 and not dots:
            dots = True
            skipped = int(rng.integers(0, len(shape) - axis + 1))
            parts.append(Ellipsis)
            axis += skipped
            # Everything behind has to fit, or it is an error.
            continue
        if kind < 0.135:
            value = bool(rng.integers(0, 3))
            parts.append(pick(rng, [value, np.array(value)]))
            continue
        if axis == len(shape) or (not dots and rng.integers(0, 6) == 0):
            break
        n = shape[axis]
        kind = rng.random()
        if kind < fancy:
            parts.append(positions(rng, n, compatible(rng, common), errors))
            if rng.random() < errors:
                parts[-1] = positions(rng, n, (5,))
        elif kind < fancy + 0.12:
            count = int(rng.integers(1, min(3, len(shape) - axis) + 1))
            mask = rng.random(shape[axis : axis + count]) < pick(rng, [0.3, 0.5, 0.8, 0.0])
            if common and rng.integers(0, 2) and mask.size:
                # As many as the index arrays have.
                mask = np.zeros(mask.shape, bool)
                order = rng.permutation(mask.size)[: common[-1]]
                mask.reshape(-1)[order] = True
            if rng.random() < errors:
                mask = mask[1:]
            parts.append(relayout(rng, mask))
            axis += count
            continue
        elif kind < fancy + 0.3 and n:
            i = int(rng.integers(-n, n))
            i = n + 1 if rng.random() < errors else i
            parts.append(pick(rng, [i, i, np.array(i), np.int16(i)]))
        else:
            parts.append(random_slice(rng, n))
        axis += 1
    return tuple(parts)
