"""Golden cases for np.copyto, item assignment, fill, astype, copies and basic indexing."""

import golden
from golden import *  # must come before numpy
import numpy as np

nan, inf = np.nan, np.inf
NATIVE = [np.dtype(c) for c in "?bBhHiIlLqQefdgFDG"]
OTHERS = [
    np.dtype(c)
    for c in (">i2", ">f8", ">c8", "S3", "U4", ">U2", "M8[s]", "M8[D]", "M8", "m8[ms]", "m8", "O")
] + [StringDType(), np.dtype("V3"), np.dtype("i4,f8"), np.dtype("f4,i2"), np.dtype("i2,O")]
ANY = NATIVE + OTHERS
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]


class Cases(Golden):
    def case(self, *args, **kwargs):
        try:
            super().case(*args, **kwargs)
        except golden.Unencodable as e:
            # Values that only an 80-bit longdouble can hold.
            assert "longdouble value" in str(e), e
            return
        # The names of these dtypes in the port, for error messages.
        if self.lines:
            line = self.lines[-1].replace("float128", "float64")
            self.lines[-1] = line.replace("complex256", "complex128")


def values(dtype, shape, start=1):
    """Small positive values that every dtype can hold."""
    n = int(np.prod(shape))
    dtype = np.dtype(dtype)
    if dtype.names:
        out = np.zeros(shape, dtype)
        for i, name in enumerate(dtype.names):
            out[name] = np.arange(start + i, start + i + n).reshape(shape)
        return out
    numbers = np.arange(start, start + n)
    if dtype.kind == "V":
        return np.array([bytes([i % 200, 7, 9]) for i in numbers.tolist()], dtype).reshape(shape)
    if dtype.kind == "O":
        return numbers.astype(object).reshape(shape)
    if dtype.kind in "SUT":
        return np.array([str(i) for i in numbers.tolist()], dtype).reshape(shape)
    if dtype.kind in "mM" and np.datetime_data(dtype)[0] == "generic":
        return numbers.view(dtype).reshape(shape)
    return numbers.astype(dtype).reshape(shape)


# --- copyto --------------------------------------------------------------------

g = Cases("core", "assignment", duplicates="skip")


def copyto(dst, src, **kwargs):
    g.case("copyto", np.copyto, dst, src, mutates=0, **kwargs)


for to in ANY:
    for source in ANY:
        copyto(values(to, 3, 5), values(source, 3))
        copyto(values(to, 2, 5), values(source, ()), casting="unsafe")
    for number in (0, 1, -1, 200, 2**40, 2**64, 2.5, -0.0, 1e300, nan, inf, 1j, 1 + 0j):
        copyto(values(to, 2, 5), number)
        copyto(values(to, (), 5), number, casting="unsafe")
    for casting in CASTINGS + ["same_value"]:
        for source in ("i4", "f8", ">i4", "?", "M8[s]", "S3"):
            copyto(values(to, 2, 5), values(source, 2), casting=casting)
        for number in (3, 2.5, 1j) if to.char not in "gG" else ():
            copyto(values(to, 2, 5), number, casting=casting)

# Broadcasting and its errors.
shapes = [(), 1, 0, 3, (1, 1), (2, 3), (3, 2), (1, 3), (2, 1), (1, 1, 3), (1, 2, 3), (2, 2, 3), (0, 3)]
for x in shapes:
    for y in shapes:
        copyto(np.zeros(x, "i4"), values("i4", y))
        copyto(np.zeros(x, "f8"), values("i2", y))
        copyto(np.zeros((2, 3), "i2"), values("i2", x), where=np.ones(y, bool))

# Masks.
for to in ("i1", "i4", "f8", "c16", "S3", "O", "i4,f8"):
    for x in layouts(values(to, (3, 4), 50)):
        mask = g.rng.random((3, 4)) < 0.5
        copyto(x.copy(order="K"), values(to, (3, 4)), where=mask)
        if x.flags.writeable and np.shares_memory(x, x) and 0 not in x.strides:
            copyto(x, values(to, 4), where=mask[:, :1])
            copyto(x, values("i2", (3, 1)), where=mask.T.copy().T)
for mask in (True, False, np.array(True), np.array([1, 0, 1]), np.array([1.5, 0, 0]), np.array(1)):
    copyto(np.zeros(3), np.ones(3), where=mask)
for mask in ([True, False, True], np.array([], bool), np.array([True, False])):
    copyto(np.zeros(3), np.ones(3), where=mask)
readonly = np.zeros(3)
readonly.flags.writeable = False
g.case("copyto", np.copyto, readonly, 1)
g.case("copyto", np.copyto, readonly, np.ones(3))
g.case("copyto", np.copyto, readonly, np.ones(4))
g.case("copyto", np.copyto, readonly, np.ones(3, "M8[s]"))
g.case("copyto", np.copyto, readonly, np.ones(3), where=np.zeros(3, bool))

# Every layout on both sides.
for to in ("i4", "f8", ">i2"):
    for source in ("i4", "f4"):
        # Swapping twice gives a dtype that is native, but shown with its byte order.
        skip = ("broadcast", "readonly") + ("byteswapped",) * (to == ">i2")
        for x in layouts(values(to, (2, 3, 2), 50), skip=skip):
            for y in layouts(values(source, (2, 3, 2))):
                copyto(x.copy(order="K"), y)
                copyto(x, y, casting="unsafe")


# --- assignment to parts --------------------------------------------------------

def setitem(a, index, value):
    a[index] = value


def assign(a, index, value):
    g.case("setitem", setitem, a, index, value, mutates=0)


# Memory shared by both sides.
S = np.s_
overlaps = [
    (S[1:], S[:-1]),
    (S[:-1], S[1:]),
    (S[::-1], S[:]),
    (S[:], S[::-1]),
    (S[::2], S[:5]),
    (S[:5], S[::2]),
    (S[5:], S[:5]),
    (S[2:8], S[4:10]),
    (S[8:2:-1], S[9:3:-1]),
    (S[9:3:-1], S[8:2:-1]),
    (S[2:8], S[9:3:-1]),
    (S[1:], S[:1]),
    (S[:], S[3:4]),
]
for dtype in ("i1", "i4", "f8", ">i4", "c16", "S3", "V3", "i2,O", "O"):
    for to, source in overlaps:
        a = values(dtype, 10)
        assign(a, to, a[source])
        assign(a, (to,), a[source][::1])
for shape in ((4, 5), (3, 4, 2)):
    for order in "CF":
        a = values("i4", shape).copy(order=order)
        for to, source in (
            (S[1:], S[:-1]),
            (S[:-1], S[1:]),
            (S[:, 1:], S[:, :-1]),
            (S[:, ::-1], S[:, :]),
            (S[::-1], S[:]),
            (S[0], S[1]),
            (S[:], S[1]),
            (S[:, 0], S[:, 1]),
            (S[...], S[:1]),
        ):
            assign(a, to, a[source])
square = values("f4", (4, 4))
assign(square, S[...], square.T)
assign(square, S[1:, 1:], square[:-1, :-1].T)
# Views with another dtype, or not aligned with the elements.
raw = np.arange(48, dtype="u1")
for x, y in (("i2", "i4"), ("i4", "i2"), ("f4", "i4"), ("i8", "i2"), ("i2", "i8")):
    for shift in (0, 1, 2, 5, 8):
        a = raw[:32].copy()
        n = min((32 - shift) // np.dtype(x).itemsize, 32 // np.dtype(y).itemsize)
        to = a[shift:][: n * np.dtype(x).itemsize].view(x)
        assign(to, S[:], a[: n * np.dtype(y).itemsize].view(y))
        assign(to, S[::-1], a[: n * np.dtype(y).itemsize].view(y))
        copyto(to, a[: n * np.dtype(y).itemsize].view(y), casting="unsafe")

# What fits where.
x = values("i4", (2, 3))
indices = [
    (),
    ...,
    0,
    -1,
    1,
    2,
    -3,
    None,
    S[:],
    S[1:],
    S[5:],
    S[::-1],
    (0, 0),
    (1, -1),
    (0, 3),
    (2, 0),
    (0, -4),
    (0, 0, 0),
    (..., 0),
    (0, ...),
    (0, 1, ...),
    (..., 0, 1),
    (..., 1, ...),
    (..., ...),
    (None, 0),
    (0, None, 1),
    (0, 1, None),
    (S[:], None, 1),
    (S[:], S[::2]),
    (S[::-1], S[::-1]),
    (S[:], S[2:0:-1]),
    (S[-1:], S[-2:]),
    (S[1:1], 0),
    (S[:], S[:], S[:]),
    (S[::0],),
    (S[1:0:0], 0),
    (S[-100:100], S[100:-100:-1]),
    (S[-(2**63) + 1 : 2**63 - 1], S[:: 2**62]),
    (S[:], S[:: -(2**62)]),
    (None, None, ..., None),
]
for index in indices:
    for value in (7, 7.9, values("i4", ()), values("i4", 1), values("i4", 3), values("i8", (2, 1)),
                  values("i4", (1, 1, 1)), values("f8", (2, 3)), values("i4", 4)):
        assign(x.copy(), index, value)
for index in ((), ..., None, 0, (...,), (None, ...), (..., 0), S[:]):
    for value in (7, values("i4", ()), values("i4", 1), values("i4", (1, 1)), values("i4", 2)):
        assign(np.array(5), index, value)
readonly = values("i4", 3)
readonly.flags.writeable = False
g.case("setitem", setitem, readonly, 0, 1)
g.case("setitem", setitem, readonly, 5, 1)
g.case("setitem", setitem, readonly, S[:], 1)
g.case("setitem", setitem, readonly, S[:], values("i4", 5))
g.case("setitem", setitem, readonly, (), 2**40)

# Numbers and scalars as single elements and as arrays.
numbers = [0, 1, -1, 127, 128, 255, 256, -129, 2**31, 2**63 - 1, 2**63, 2**64, -(2**63) - 1, 10**30]
numbers += [0.0, -0.0, 1.5, -1.5, 300.0, 1e10, 1e300, nan, inf, -inf, 5e-324, 65519.9, 65520.0]
numbers += [1 + 0j, 1 + 2j, complex(nan, 1), 1e300j]
scalars = [np.bool(True), np.int8(-1), np.uint8(200), np.int64(2**40), np.uint64(2**64 - 1)]
scalars += [np.float16(0.1), np.float32(0.1), np.float32(nan), np.float64(1e300), np.complex64(1 + 2j)]
scalars += [np.array(300), np.array(1e300), np.array(1 + 2j), np.array("12"), np.array(b"7")]
for dtype in ANY:
    for value in numbers + scalars:
        assign(values(dtype, 2), 0, value)
        assign(values(dtype, 2), S[:], value)
    for value in (True, "12", "abcdef", b"12", ""):
        assign(values(dtype, 2), 0, value)
        assign(values(dtype, (), 3), (), value)

for dtype in ("i4,f8", "i4,(2,)f4", [("a", "i2"), ("b", "i4,f8")], {"names": ["a", "b"], "formats": ["i1", "i4"], "offsets": [0, 4], "itemsize": 12}):
    dtype = np.dtype(dtype)
    b = np.zeros(3, dtype)  # np.ones and copies leave the gaps between fields undefined
    b[:] = 1
    for index in (0, S[:], S[1:], ()):
        for value in (3, 2.5, np.float32(1.5), b[:1], b[:1].reshape(()), b):
            assign(np.zeros(3, dtype), index, value)

for value in (np.datetime64(5, "s"), np.datetime64(5, "ns"), np.timedelta64(300, "ns"), np.timedelta64("NaT", "D"),
              np.array((1, 2.0), "i4,f8")[()]):
    for dtype in ("i1", "u1", "f4", "?"):
        for index in (0, S[:]):
            assign(np.zeros(2, dtype), index, value)

# Lists and tuples.
lists = [[], [1], [1, 2], [1, 2, 3], (1, 2, 3), [1.5, 2, 3], [[1], [2]], [[1, 2, 3], [4, 5, 6]], [[[1, 2, 3]]]]
lists += [[1, 2, 3, 4], [[1, 2], [3]], [1, [2, 3], 4], [300, -1, 0], [2**40, 0, 0], [2**64, 0, 0], [nan, 0, 0]]
lists += [[1j, 0, 0], ["1", "2", "3"], ["a", "bcdefg", ""], [b"1", b"22", b"3"], [True, False, True]]
lists += [[np.int8(1), 2, 3.5], [np.array(1), np.array(2), np.array(3)], [values("i2", 3), values("f4", 3)]]
lists += [[np.float64(1e300), 1, 2], [np.uint8(200), 0, 0], (), (1,), [()], [(1, 2, 3), (4, 5, 6)]]
for dtype in ("?", "i1", "u1", "i4", "u8", "f2", "f4", "f8", "c8", ">i2", "S2", "U2", "i4,f8", "i2,i2,i2"):
    for value in lists:
        for index in (S[:], 0, (0, 0), (), (S[:], 1), (..., 0, 0)):
            assign(np.zeros((2, 3), dtype), index, value)
pair = "i4,f8"
for value in ((1, 2), (1, 2.5), (1,), (1, 2, 3), (), [1, 2], [(1, 2)], [(1, 2), (3, 4)], [(1, 2), 3], [(1, 2), (3,)],
              (2.5, 1), (2**40, 1), (1, "2.5"), ("a", 1), (1j, 0), [[1, 2], [3, 4]], ((1, 2), (3, 4)), (nan, 0),
              (np.int8(3), np.float32(0.5)), (np.array(3), np.array([4])), (np.array([3, 4]), 1)):
    for index in (0, S[:], S[:1], ()):
        assign(np.zeros(2, pair), index, value)
    assign(np.zeros((), pair), (), value)
    assign(np.zeros((), pair), ..., value)
sub = np.dtype([("a", "i2", (2,)), ("b", "i4,f8"), ("c", "S2")])
for value in (((1, 2), (3, 4), b"x"), ([1, 2], (3, 4), "xyz"), ((1, 2, 3), (3, 4), b"x"), (1, 2, 3), (1, (2, 3), 4),
              ([1], (2, 3), 4), ((1, 2), [3, 4], b""), ((1, 2), (3,), b""), ([[1, 2]], (3, 4), b"")):
    for index in (0, S[:]):
        assign(np.zeros(2, sub), index, value)


def fill(a, value):
    a.fill(value)


for dtype in ("i4", "u1", "f4", "S2", pair):
    for value in ([], [1], [1, 2], [[1, 2], [3, 4]], (1,), (1, 2), (1, 2, 3), "7", b"7", "ab", True):
        g.case("fill", fill, np.zeros((2, 2), dtype), value, mutates=0)


for dtype in ANY:
    for value in (0, 1, -1, 300, 2**64, 1.5, nan, 1 + 2j, np.int16(300), np.float32(2.5), np.array(3)):
        g.case("fill", fill, values(dtype, (2, 2)), value, mutates=0)
for x in layouts(values("i4", (2, 3)), skip=("broadcast",)):
    g.case("fill", fill, x, 9, mutates=0)
    g.case("fill", fill, x, np.arange(2), mutates=0)
g.case("fill", fill, np.zeros(3), np.array([5.0]), mutates=0)
g.case("fill", fill, np.zeros(3), np.array([[5]]), mutates=0)
g.case("fill", fill, np.zeros(3), np.array([]), mutates=0)
g.case("fill", fill, np.zeros((0, 3), "i4"), 5, mutates=0)
g.case("fill", fill, np.zeros((0, 3), "u1"), 300, mutates=0)
g.case("fill", fill, values("i4,f8", 3), 7, mutates=0)
g.case("fill", fill, values("i4,f8", 3), values("i4,f8", ()), mutates=0)
g.case("fill", fill, values("i4,f8", 3), values("i4,f8", 1), mutates=0)

# --- targets whose elements overlap with each other: the value that is written last stays ------------


def overlapping(dtype):
    """Views of a new block of memory in odd steps, some of them unaligned."""
    unit = np.dtype(dtype).itemsize
    for shape, strides in [
        ((3, 5), (1, 2)), ((3, 5), (1, -2)), ((3, 5), (-3, -1)), ((3, 5), (2, -2)),
        ((3, 5), (2, 2)), ((3, 5), (0, 0)), ((3, 2), (0, 1)), ((2, 3, 4), (1, 3, 1)),
        ((2, 3, 4), (-2, 1, 2)), ((6,), (0,)),
    ]:
        for step in {unit, 1}:
            block = values(dtype, 80)
            yield np.ndarray(shape, block.dtype, block, 30 * unit, tuple(s * step for s in strides))


for dtype in ("i2", "f8", ">i4", "S3"):
    for source in ("i2", "f8", ">i4", "S3"):
        for target in overlapping(dtype):
            copyto(target, values(source, target.shape, 100), casting="unsafe")
    for target in overlapping(dtype):
        copyto(target, values(dtype, target.shape[::-1], 100).T)
    for target in overlapping(dtype):
        mask = np.arange(target.size).reshape(target.shape) % 3 != 1
        copyto(target, values(dtype, target.shape, 100), where=mask)

g.save()


# --- reading and converting ------------------------------------------------------

g = Cases("core", "access", duplicates="skip")

for index in indices:
    for shape in ((), 3, (2, 3), (3, 1, 2), (0, 2)):
        a = values("i2", shape)
        g.case("getitem", lambda a, index: a[index], a, index)
for x in layouts(values("i4", (3, 4, 5))):
    for index in (0, S[1:], S[::-2], (S[:], 1), (..., -1), (1, 2, 3), (S[2:0:-1], None, S[::3]), S[7:],
                  (S[:], S[:0], 0), ()):
        g.case("getitem", lambda a, index: a[index], x, index)
for dtype in ("S3", "O", "M8[s]", "V3", "i4,f8", ">f8", StringDType()):
    for index in (0, S[1:], ..., (), (1, None), (1, ...)):
        g.case("getitem", lambda a, index: a[index], values(dtype, 3), index)
deep = np.zeros((1,) * 63, "i1")
for index in ((None,), (None, None), (None,) * 60, (0, None, None), (None,) * 128, (None,) * 129, (0,) * 63, (0,) * 64):
    g.case("getitem", lambda a, index: a[index], deep, index)
    g.case("getitem", lambda a, index: a[index], np.zeros(2, "i1"), index)

for x in [*layouts(values("i4", (2, 3, 2))), *layouts(values("f8", 4)), values("i2", ()), values("i2", (2, 0))]:
    for order in "CFAK":
        g.case("copy", lambda a, order: a.copy(order), x, order)
        g.case("tobytes", lambda a, order: a.tobytes(order), x, order)
        for dtype in ("i4", "f8", ">i4", "(2,)i4", "l"):
            dtype = np.dtype(dtype)
            if dtype.shape and x.size and x.astype(dtype, order).strides[-1] != dtype.base.itemsize:
                continue  # NumPy writes the subarrays as if they were contiguous.
            g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), x, dtype, order=order)
            g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), x, dtype, order=order, copy=False)
for x in (*layouts(values("i4", (2, 1, 3))), *layouts(values("f4", (1, 3)))):
    g.case("copy", lambda a, order: a.copy(order), x, "K")
    g.case("tobytes", lambda a, order: a.tobytes(order), x, "K")
for dtype in ("U2", "S2", "i4,U1", "i4,S2", "i2,f4"):
    for x in layouts(values(dtype, (2, 3, 2))):
        for order in "CFAK":
            g.case("tobytes", lambda a, order: a.tobytes(order), x, order)
for source in ANY:
    a = values(source, 3)
    if not source.hasobject and source.char not in "gG":
        g.case("tobytes", lambda a, order: a.tobytes(order), a, "A")
    for shape in ((), 2, (1, 2), (2, 0), 0, (0, 2)):
        g.case("tolist", lambda a: a.tolist(), values(source, shape))
    for to in ANY + [np.dtype(c) for c in "SUV"]:
        if source.char in "gG" and to.char == "V":
            continue  # The bytes of an 80-bit longdouble.
        g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, to)
        if source.char != "T" or to.char != "T":  # depends on the identity of the dtypes
            g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, to, copy=False, casting="safe")
        g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), values(source, ()), to, casting="same_kind")
        g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, to, casting="same_value")
for source in "bBiLefdFD":
    for to in "?bBiLefdFD":
        for value in special(source)[:]:
            a = np.array([1, value], source)
            g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, np.dtype(to), casting="same_value")
for casting in CASTINGS:
    for to in ("i4", ">i4", "i8", "u4", "f4", "l", "q", "c8"):
        for a in (values("i4", 2), values("f8", 2), values("l", ())):
            for copy in (True, False):
                g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, np.dtype(to), casting=casting, copy=copy)

for shape in ((), 1, 3, (2, 3), (1, 1), (0,), (2, 0)):
    for x in (values("i4", shape), values("f8", shape)):
        for index in ((), (0,), (1,), (-1,), (5,), (6,), (-6,), (-7,), (0, 0), (1, 2), (-1, -3), (2, 0), (0, 3), (0, -4), (0, 0, 0)):
            g.case("item", lambda a, index: a.item(*index), x, index)
for dtype in ANY:
    g.case("item", lambda a, index: a.item(*index), values(dtype, 3), (1,))
g.save()
