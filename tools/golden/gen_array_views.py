"""Golden cases for dtype views, fields, parts, byte swapping and flags."""

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np
from random_views import random_view

g = Golden("core", "array_views", duplicates="skip")
rng = g.rng
NUM = 0x507


def with_flags(r):
    # Some functions turn zero-dimensional arrays into scalars, which have other flags.
    return r, r.flags.num & NUM if r.ndim else None


def view(a, dtype):
    return with_flags(a.view(dtype))


def getfield(a, dtype, offset):
    return with_flags(a.getfield(dtype, offset))


PLAIN = "? i1 u2 i4 >i4 f8 >f8 c8 c16 S1 S3 S4 S12 U1 U2 V1 V3 V8 V16 M8[s] m8 e >c8".split()
STRUCTS = [
    np.dtype([("a", "i4"), ("b", "f8")]),
    np.dtype([("a", "i1"), ("b", ">i2"), ("c", "f4", (2,)), ("d", "u1")]),
    np.dtype([("a", "i2"), ("b", "f8")], align=True),
    np.dtype([("x", "f4"), ("y", "f4")]),
    np.dtype([(("title", "p"), "c8"), ("q", [("r", ">u4"), ("s", "S4")])]),
    np.dtype({"names": ["x", "y"], "formats": ["i4", "i2"], "offsets": [6, 0], "itemsize": 16}),
]
SUBARRAYS = [np.dtype(("i4", (2,))), np.dtype(("i2", (2, 2))), np.dtype(("f8", (1, 1))), np.dtype(("u1", (3,)))]
TARGETS = PLAIN + STRUCTS + SUBARRAYS + ["V0", "S0", "U0", "V", "S", "U", "M8", "O", np.dtypes.StringDType()]
TARGETS = [np.dtype(d) for d in TARGETS]

for _ in range(1500):
    source = TARGETS[int(rng.integers(0, len(PLAIN) + len(STRUCTS)))]
    a = random_view(rng, source, max_ndim=3, max_bytes=200)
    target = TARGETS[int(rng.integers(0, len(TARGETS)))]
    g.case("view", view, a, target)
    offset = int(rng.integers(-1, source.itemsize + 1))
    g.case("getfield", getfield, a, target, offset)

base = np.arange(12.0).reshape(3, 4)
for x in (
    base, base[:, ::2], base[:, :1], base.T, base[:0], np.zeros(()), np.zeros((3, 0)),
    np.zeros((0, 3)), np.zeros(3, "V0"), np.zeros((3, 0), "V0"), np.zeros(3, "S"), np.zeros(4, "U1"),
    np.zeros((1, 3, 1), "i4"), np.zeros((4, 1, 1), "i2"), np.zeros(3, STRUCTS[0]),
    np.asfortranarray(base), base[::-1], np.broadcast_to(np.arange(3), (2, 3)),
):
    for target in TARGETS:
        g.case("view", view, x, target)
        g.case("getfield", getfield, x, target, 0)
        g.case("getfield", getfield, x, target, 4)

# Memory with references.
T = np.dtypes.StringDType
with_objects = [
    np.dtype("O"), np.dtype([("a", "O"), ("b", "f8")]), np.dtype([(("t", "a"), "O"), ("b", "f8")]),
    np.dtype([("b", "O"), ("a", "f8")]), np.dtype([("a", "O"), ("b", "i8")]), np.dtype([("a", "O")]),
    np.dtype([("b", "i4"), ("a", "O", (2,)), ("c", "i4")]), np.dtype(("O", (2,))), np.dtype(("O", (1,))),
    np.dtype([("i", [("a", "O"), ("b", "f8")]), ("j", "i4")]),
]
for source in with_objects:
    if source.subdtype:
        continue
    a = np.zeros((2, 2), source)
    for target in with_objects + [np.dtype(c) for c in ("V8", "V16", "i8", "i4", "f8", "V")]:
        g.case("view", view, a, target)
        for offset in (0, 4, 8):
            g.case("getfield", getfield, a, target, offset)
    if source.names:
        for name in (*source.names, "t"):
            g.case("field", lambda a, name: with_flags(a[name]), a, name)
s = np.array(["a", "bc"], dtype=T())
for target in ("V16", "O", "i8", "S4"):
    g.case("view", view, s, np.dtype(target))
    g.case("getfield", getfield, s, np.dtype(target), 0)
g.case("getfield", getfield, s, T(na_object=np.nan), 0)
g.case("view", view, np.zeros(2, "V16"), T())


def set_dtype(a, dtype):
    a = a.view()
    a.dtype = dtype
    return with_flags(a)


for target in ("i4", "V3", "c16", "S8", ("i4", (2,)), "O"):
    g.case("set_dtype", set_dtype, base, np.dtype(target))

# Fields.
for source in STRUCTS:
    for a in (random_view(rng, source, max_ndim=2) for _ in range(8)):
        for name in (*source.names, "title", "zz"):
            g.case("field", lambda a, name: with_flags(a[name]), a, name)
g.case("field", lambda a, name: with_flags(a[name]), base, "a")

# Real and imaginary parts.
for d in ALL_NUMERIC + DATETIMES + STRINGS + [np.dtype(c) for c in (">c8", ">c16", ">f4", "V3")]:
    for _ in range(6):
        a = random_view(rng, d, max_ndim=3, max_bytes=300)
        g.case("real", lambda a: with_flags(np.real(a)), a)
        g.case("imag", lambda a: with_flags(np.imag(a)), a)
for a in (np.array(["ab"], dtype=T()), np.zeros((2, 3), STRUCTS[0])):
    g.case("real", lambda a: with_flags(np.real(a)), a)
    g.case("imag", lambda a: with_flags(np.imag(a)), a)


def set_real(a, value):
    a.real = value


def set_imag(a, value):
    a.imag = value


# Conversions to other byte orders and copies of structured arrays need all of the
# casts: they go to a file of their own.
later = Golden("core", "array_views_casts", duplicates="skip")
for d in ("c8", "c16", ">c16", "f8", "i4"):
    for x in layouts(np.arange(6).reshape(2, 3).astype(d), skip=["broadcast"]):
        to = g if x.dtype.isnative else later
        for op, f in (("set_real", set_real), ("set_imag", set_imag)):
            for value in (7, np.arange(3.0), np.zeros((4, 3))):
                to.case(op, f, x, value, mutates=0)


def setfield(a, value, dtype, offset):
    a.setfield(value, dtype, offset)


for dtype, offset in (("i4", 0), ("i4", 4), ("i4", 5), ("i4", -1), ("c16", 0), ("i2", 3), ("O", 0)):
    for x in (base, base[::2, ::-1]):
        g.case("setfield", setfield, x, np.arange(x.shape[1], dtype="i4"), np.dtype(dtype), offset, mutates=0)
readonly = np.zeros(3)
readonly.flags.writeable = False
g.case("setfield", setfield, readonly, 1, np.dtype("i4"), 0, mutates=0)
g.case("setfield", setfield, readonly, 1, np.dtype("i4"), 7, mutates=0)

# Byte swapping.
SWAP = ALL_NUMERIC + LONGLONGS + DATETIMES + [np.dtype(c) for c in ("S3", "U2", ">U1", "V5", ">f8", ">c8", "U0")] + STRUCTS
for d in SWAP + [np.dtype([("a", "i2", (2, 3)), ("b", STRUCTS[1], (2,)), ("c", "U2", (2,)), ("d", "c8", (2,))])]:
    for _ in range(4):
        a = random_view(rng, d, max_ndim=3, max_bytes=300, broadcast=False)
        g.case("byteswap_inplace", lambda a: with_flags(a.byteswap(inplace=True)), a, mutates=0)
        to = later if d.names else g
        to.case("byteswap", lambda a: with_flags(a.byteswap()), a)
g.case("byteswap_inplace", lambda a: with_flags(a.byteswap(inplace=True)), readonly, mutates=0)
g.case("byteswap", lambda a: with_flags(a.byteswap()), np.zeros((2, 3), "i4").T[::2])
g.case("byteswap_inplace", lambda a: with_flags(a.byteswap(inplace=True)), np.zeros(2, [("a", "O"), ("b", "i4")]), mutates=0)

for d in SWAP:
    a = random_view(rng, d, max_ndim=2, broadcast=False)
    for order in ("<", ">", "S", "=", "|", "big", "x", ""):
        g.case("newbyteorder", lambda a, order: with_flags(a.view(a.dtype.newbyteorder(order))), a, order)

# Flags.
NAMES = """C F W B O A X CA FA FNC FORC CARRAY FARRAY FORTRAN BEHAVED OWNDATA ALIGNED WRITEABLE CONTIGUOUS
C_CONTIGUOUS F_CONTIGUOUS WRITEBACKIFCOPY c_contiguous writeable Z""".split() + ["", "WRITEABLEX"]


def flags(a):
    f = a.flags
    return repr(f), f.num, f.fnc, f.forc, f.farray, f.behaved, f.carray, f.writeable, np.isfortran(a)


def warned(a, shape):
    return np.broadcast_arrays(a, np.empty(shape))[0]


a = np.arange(6).reshape(2, 3)
shapes = [a, a.T, a[:, ::2], a[:1], np.zeros((2, 0, 3)), np.array(1)]
shapes += list(layouts(a.astype("f8")))
for x in shapes:
    g.case("flags", flags, x)
    for name in NAMES:
        g.case("flag", lambda a, name: a.flags[name], x, name)
for name in NAMES:
    g.case("flag_warned", lambda a, name: warned(a, (2, 6)).flags[name], np.arange(6), name)
g.case("flags_warned", lambda a: flags(warned(a, (2, 6))), np.arange(6))


def setflags(a, how, *args):
    a = {"owner": lambda: a.copy(), "view": lambda: a.copy()[...], "of read-only": lambda: frozen(a),
         "broadcast": lambda: np.broadcast_to(a, (2, *a.shape)), "warned": lambda: warned(a, (2, *a.shape)),
         "unaligned": lambda: np.zeros(17, "u1")[1:].view("f8")}[how]()
    before = a.flags.num
    try:
        a.setflags(*args)
    except ValueError as e:
        return str(e), a.flags.num - before
    after = a.flags.num
    return "", after, a[...].flags.num


def frozen(a):
    a = a.copy()
    v = a[...]
    a.flags.writeable = v.flags.writeable = False
    return v


for how in ("owner", "view", "of read-only", "broadcast", "warned", "unaligned"):
    for write in (None, True, False):
        for align in (None, True, False):
            for uic in (None, True, False):
                g.case("setflags", setflags, np.arange(2.0), how, write, align, uic)


def set_flag(a, name, value):
    a = a.copy()
    a.flags[name] = value
    return a.flags.num


for name in NAMES:
    for value in (True, False):
        g.case("set_flag", set_flag, np.arange(2.0), name, value)


def set_warn(a, writeable, value):
    a = a.copy()
    a.flags.writeable = writeable
    a.flags._warn_on_write = value
    return a.flags.num


for writeable in (True, False):
    for value in (True, False):
        g.case("set_warn", set_warn, np.arange(2.0), writeable, value)
g.save()

# More that has to wait for casts.
STRUCT_COPIES = STRUCTS + [np.dtype([("a", "O"), ("b", "i4")]), np.dtypes.StringDType()]
for d in STRUCT_COPIES:
    for _ in range(12):
        if d in STRUCTS:
            a = random_view(rng, d, max_ndim=3, broadcast=False)
        else:
            a = np.zeros((2, 3), d)
            a = [a, a.T, a[::-1], a[:, ::2]][int(rng.integers(0, 4))]
        order = str(rng.choice(list("CFAK")))
        later.case("ravel", lambda a, order: with_flags(a.ravel(order)), a, order=order)
        later.case("flatten", lambda a, order: with_flags(a.flatten(order)), a, order=order)
        later.case("reshape_copy", lambda a, shape: with_flags(a.reshape(shape, copy=True)), a, (-1,))
        later.case("reshape", lambda a, shape: with_flags(a.reshape(shape)), a, (-1, 1))
later.save()

# The message holds the text of the dtype.
names = Golden("core", "array_views_names")
names.case("byteswap_inplace", lambda a: with_flags(a.byteswap(inplace=True)), s, mutates=0)
names.case("byteswap", lambda a: with_flags(a.byteswap()), s)
names.save()

# Strings without a length get one when they are copied.
unsized = Golden("core", "array_views_unsized", duplicates="skip")
for d in ("S0", "<U0", ">U0"):
    for shape in ((), (3,), (2, 3), (2, 0)):
        a = np.zeros(shape, "i4").getfield(d)
        for x in (a, a.T):
            unsized.case("imag", lambda a: with_flags(np.imag(a)), x)
            unsized.case("byteswap", lambda a: with_flags(a.byteswap()), x)
            unsized.case("reshape_copy", lambda a, shape: with_flags(a.reshape(shape, copy=True)), x, (-1, 1))
            for order in "CFAK":
                unsized.case("flatten", lambda a, order: with_flags(a.flatten(order)), x, order=order)
unsized.save()
