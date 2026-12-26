"""Golden cases for crates/core/src/raw/bits.rs: np.packbits and np.unpackbits."""

import golden
import numpy as np
from golden import Golden, layouts

g = Golden("core", "raw_bits", duplicates="skip")
rng = g.rng
INTEGERS = golden.BOOL + golden.INTEGERS + golden.LONGLONGS
SWAPPED = [np.dtype(c).newbyteorder(">") for c in "hIq"]


def truths(dtype, shape):
    """Zeros and numbers with a single bit anywhere, so that no byte may be overlooked."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.integers(0, 2, shape).astype(dtype)
    bits = np.uint64(1) << rng.integers(0, 8 * dtype.itemsize, shape).astype("u8")
    return np.where(rng.integers(0, 2, shape), bits, np.uint64(0)).astype(dtype)


def pack(*args, **kw):
    g.case("packbits", np.packbits, *args, **kw)


def unpack(a, *, count=None, **kw):
    if count is not None:
        if count > 0 and np.shape(a) and np.unpackbits(a, **kw).size == 0:
            return  # NumPy does not write the zeros, but returns whatever was in the memory.
        kw["count"] = count
    g.case("unpackbits", np.unpackbits, a, **kw)


# All numbers of elements next to the sizes of blocks.
SIZES = [*range(0, 18), 23, 24, 25, 63, 64, 65, 71, 72, 73, 127, 128, 129, 200, 256, 300, 513]
for n in SIZES:
    for order in ("big", "little"):
        pack(truths("?", n), bitorder=order)
        pack(truths("u1", n), bitorder=order)
for n in (*range(0, 10), 15, 16, 17, 31, 40, 65):
    for order in ("big", "little"):
        a = rng.integers(0, 256, n, "u1")
        unpack(a, bitorder=order)
        for count in {0, 1, 7, 8, 9, 8 * n - 1, 8 * n, 8 * n + 1, 8 * n + 20, -1, -8, -9, -8 * n}:
            unpack(a, count=count, bitorder=order)
unpack(np.arange(256, dtype="u1"))
unpack(np.arange(256, dtype="u1"), bitorder="little")
pack(np.arange(256, dtype="u1"))

for dtype in INTEGERS + SWAPPED:
    for shape in (0, 5, 70, (3, 11), (2, 3, 9)):
        pack(truths(dtype, shape))
    for axis in (0, 1, -1):
        pack(truths(dtype, (9, 10)), axis=axis)
        pack(truths(dtype, (9, 10)), axis=axis, bitorder="little")
    for a in layouts(truths(dtype, 75)):
        pack(a)
    for a in layouts(truths(dtype, (17, 9))):
        for axis in (None, 0, 1):
            pack(a, axis=axis)

for shape in ((3, 4), (9, 2), (2, 3, 4), (1, 1), (0, 3), (3, 0), (65, 3), (3, 17)):
    a = rng.integers(0, 256, shape, "u1")
    for axis in (None, *range(-len(shape), len(shape))):
        for order in ("big", "little"):
            unpack(a, axis=axis, bitorder=order)
            unpack(np.asfortranarray(a), axis=axis, bitorder=order)
            for count in (5, 8, 11, 40, -3, -30):
                unpack(a, axis=axis, count=count, bitorder=order)
        pack(a, axis=axis)
        pack(np.asfortranarray(a), axis=axis)
for a in layouts(rng.integers(0, 256, (5, 6), "u1")):
    for axis in (None, 0, 1):
        unpack(a, axis=axis)
        unpack(a, axis=axis, count=19, bitorder="little")
        unpack(a, axis=axis, count=60)
for a in layouts(rng.integers(0, 256, 40, "u1")):
    unpack(a)
    unpack(a, count=-3, bitorder="little")

# No dimensions.
for a in (np.array(3), np.array(True), np.array(0, "u1"), np.uint8(200), np.bool_(True)):
    for axis in (None, 0, -1, 1, -2):
        pack(a, axis=axis)
        unpack(a, axis=axis)
unpack(np.uint8(200), count=3)

# Lists.
pack([1, 0, 0, 7])
pack([[True, False], [True, True]], axis=0)
pack([])
unpack([1, 2])

# What is refused.
for dtype in golden.ALL_DTYPES + golden.LONGDOUBLES:
    if dtype.kind not in "biu":
        pack(np.zeros(3, dtype))
    if dtype.char != "B":
        unpack(np.zeros(3, dtype))
for axis in (2, -3):
    pack(np.ones((2, 2), "u1"), axis=axis)
    unpack(np.ones((2, 2), "u1"), axis=axis)
unpack(np.ones(2, "u1"), count=-17)
unpack(np.ones((2, 2), "u1"), axis=1, count=-17)
ones = np.ones(10, "u1")
for order in ("little", "littler", "big", "bigger", "b", "l", "", "Big", "r", "lit", "x"):
    pack(ones, bitorder=order)
    unpack(ones, bitorder=order)
unpack(np.broadcast_to(np.uint8(1), (2**60,)))
unpack(np.broadcast_to(np.uint8(1), (2**60, 0)), axis=0)

g.save()
