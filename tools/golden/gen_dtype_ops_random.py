"""Golden cases for the element operations of dtypes on random memory.

Unlike `gen_dtype_ops.py`, which goes through the special values of each dtype, this
builds random structured dtypes (nested, with subarrays, gaps, swapped fields and fields
out of order) and fills elements with bit patterns of every kind: NaNs with payloads,
subnormal numbers, code points that do not exist.
"""

from golden import *  # must come before numpy
import arrfuncs
import numpy as np

g = Golden("core", "dtype_ops_random", duplicates="skip")
rng = g.rng
LEAVES = [d.char for d in ALL_NUMERIC + LONGLONGS] * 2
LEAVES += ["M8[s]", "m8[7h]", "M8[D]"] * 2 + ["S1", "S4", "U1", "U3", "V1", "V3"]
BYTES = np.array([0, 1, 0x7F, 0x80, 0xFF, 0x7C, 0xFC, 0xF0, 0x7E], "u1")


# Comparing signalling NaNs warns, which is a matter of whole arrays.
np.seterr(all="ignore")


def pick(items):
    return items[int(rng.integers(len(items)))]


def leaf():
    dtype = np.dtype(pick(LEAVES))
    return dtype.newbyteorder("S") if rng.random() < 0.4 else dtype


def has_gaps(dtype):
    if dtype.subdtype:
        return has_gaps(dtype.base)
    if dtype.names is None:
        return False
    fields = [dtype.fields[name][0] for name in dtype.names]
    return sum(f.itemsize for f in fields) != dtype.itemsize or any(map(has_gaps, fields))


def struct(depth=0):
    n = int(rng.integers(1, 5))
    formats, offsets, at = [], [], 0
    for _ in range(n):
        dtype = struct(depth + 1) if depth < 2 and rng.random() < 0.25 else leaf()
        # Subarrays are compared with the gaps in them, which NumPy does not always copy.
        if rng.random() < 0.25 and not has_gaps(dtype):
            dtype = np.dtype((dtype, tuple(rng.integers(0, 3, rng.integers(1, 3)).tolist())))
        at += int(rng.integers(0, 3)) if rng.random() < 0.3 else 0
        formats.append(dtype)
        offsets.append(at)
        at += dtype.itemsize
    names = [f"f{i}" for i in rng.permutation(n)]
    if rng.random() < 0.3:
        return np.dtype(list(zip(names, formats)), align=bool(rng.integers(2)))
    order = rng.permutation(n)
    return np.dtype(
        {
            "names": [names[i] for i in order],
            "formats": [formats[i] for i in order],
            "offsets": [offsets[i] for i in order],
            "itemsize": at + int(rng.integers(0, 3)),
        }
    )


def memory(n, itemsize):
    """Bytes of `n` elements, many of which are equal or differ in one place only."""
    raw = rng.integers(0, 256, (n, itemsize), "u1")
    mode = rng.random()
    if mode < 0.5:
        base = rng.integers(0, 256, itemsize, "u1")
        if rng.random() < 0.6:
            base[:] = pick(BYTES)
        raw = np.where(rng.random(raw.shape) < pick([0.8, 0.95, 0.99]), base, raw)
    elif mode < 0.8:
        pool = pick([BYTES, BYTES[:2]])
        raw = pool[rng.integers(0, len(pool), raw.shape)]
    return raw[rng.integers(0, max(1, n // 2), n)] if rng.random() < 0.5 else raw


def only_0_and_1(a):
    """NumPy compares other values of `bool` in different ways, depending on the length."""
    if a.dtype.char == "?":
        a.view("u1")[...] &= 1
    for name in a.dtype.names or ():
        if a.dtype[name].subdtype is None:
            only_0_and_1(a[name])


def place(raw, dtype):
    """The elements in memory: contiguous, unaligned, with gaps or backwards."""
    n, z = raw.shape
    step, offset = pick([(z, 0), (z, 1), (z + int(rng.integers(1, 9)), 2), (-z, 0), (-z - 3, 1)])
    a = np.zeros(offset + abs(step) * n, "u1")
    start = offset + (abs(step) * (n - 1) if step < 0 else 0)
    for i in range(n):
        a[start + i * step :][:z] = raw[i]
    return np.ndarray(n, dtype, a, start, step)


def extrema(a):
    g.case("argmax", np.argmax, a)
    g.case("argmin", np.argmin, a)
    g.case("count_nonzero", np.count_nonzero, a)


for i in range(500):
    dtype = struct() if i % 5 else leaf()
    if dtype.itemsize == 0:
        continue
    a = place(memory(int(rng.integers(2, 10)), dtype.itemsize), dtype)
    only_0_and_1(a)
    if dtype.char != "e":  # `argsort` has the order of these; see `gen_dtype_ops.py`.
        g.case("compare", arrfuncs.compare_all, a)
    g.case("equal", lambda a: np.asarray(a[:, None] == a[None, :]), a)
    g.case("nonzero", arrfuncs.nonzero_all, a)
    g.case("argsort", lambda a: np.argsort(a, kind="stable"), a)
    if dtype.names is None:
        extrema(a)
for dtype in ALL_NUMERIC + DATETIMES[:1]:
    for n in (20, 70, 300):
        pool = memory(int(rng.integers(2, 6)), dtype.itemsize)
        rare = rng.integers(0, len(pool), n) * (rng.random(n) < pick([0.02, 0.3]))
        extrema(place(pool[rare], pick([dtype, dtype.newbyteorder("S")])))
g.save()
