"""Golden file for the tests of the golden harness itself (crates/testkit/tests/selftest.rs).

The functions recorded here are simple enough for the test to imitate them without the
port, or return their argument, which checks the decoding of arguments.
"""

import builtins
import datetime
import warnings

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

T = np.dtypes.StringDType


def values():
    """Every value that can be encoded, apart from arrays."""
    yield from (None, True, False, Ellipsis, np._NoValue)
    yield from (0, 1, -1, 2**63 - 1, -(2**63), 2**64 - 1, 2**64, -(2**63) - 1, 10**40, -(10**40))
    yield from (0.0, -0.0, 1.5, 0.1, -1e300, 5e-324, float("inf"), float("-inf"), float("nan"))
    yield from (1 + 2j, complex(-0.0, 0.0), complex(float("nan"), float("-inf")))
    yield from (
        "",
        "abc",
        "caf\u00e9 \u4e2d \U0001f600",
        "nul\0nul",
        "\ud800 lone",
        'quote " \\ \n',
    )
    yield from (b"", b"abc\0\xff")
    yield from (slice(None), slice(1, -2, 3), slice(None, 5, None))
    yield from ((), (1, "a", None), [], [1, [2.5, (3,)]], {}, {"a": 1, 2: [None]})
    yield np.linalg.slogdet(np.eye(2)).__class__(1.0, 2.0)
    yield from (datetime.date(2020, 2, 29), datetime.timedelta(-1, 5, 7))
    yield datetime.datetime(1969, 12, 31, 23, 59, 58, 123456)
    yield from (int, float, complex, bool, str, bytes, object)
    yield from (np.bool, np.int8, np.uint64, np.longlong, np.float16, np.longdouble, np.complex64)
    yield from (np.str_, np.bytes_, np.void, np.object_, np.datetime64, np.timedelta64)
    yield from (np.integer, np.floating, np.generic, np.dtypes.Float64DType, np.dtypes.StringDType)
    yield from (np.add, np.matmul)


def dtypes():
    yield from ALL_DTYPES + LONGDOUBLES
    yield from (
        np.dtype(c) for c in (">i2", ">f8", ">c8", ">U3", ">M8[ms]", ">m8", "S0", "U0", "V0")
    )
    yield from (np.dtype(f"M8[{u}]") for u in "Y M W h m s ms us ps fs as".split())
    yield from (T(coerce=False), T(na_object=None), T(na_object="NA", coerce=False))
    yield np.dtype([])
    yield np.dtype([(("title", "a"), "i1"), ("b", ">f8", (2, 3)), ("c", "O")])
    yield np.dtype([("a", "i1"), ("b", "f8")], align=True)
    yield np.dtype(
        {"names": ["x", "y"], "formats": ["i4", "i2"], "offsets": [6, 0], "itemsize": 16}
    )
    yield np.dtype(("i4", (2, 3)))


def describe(a):
    """What the callee can see of an array apart from its elements."""
    f = a.flags
    # A longdouble has 8 bytes in the port.
    unit = 2 if a.dtype.char in "gG" else 1
    return (
        a.dtype,
        a.shape,
        tuple(s // unit for s in a.strides),
        f.c_contiguous,
        f.f_contiguous,
        f.aligned,
        f.writeable,
        f.owndata,
    )


def identity(x):
    return x


def copy(x):
    return np.array(x)


def double_into(a, out):
    out[...] = a * 2


def overlap(a, b):
    """Shares memory: the test sees the write through the other array."""
    b[...] = 7
    return a.copy()


def warn(*messages):
    for category, text in messages:
        warnings.warn(text, getattr(np.exceptions, category, None) or getattr(builtins, category))
    return len(messages)


g = Golden("testkit", "selftest")

for v in values():
    g.case("identity", identity, v)
    if not isinstance(v, str):
        g.case("tuple", lambda x: (x, 1), v)
for d in dtypes():
    g.case("identity", identity, d)

# Arrays of every dtype in every layout.
for d in ALL_DTYPES + LONGDOUBLES:
    if d.hasobject or isinstance(d, T):
        continue
    a = special(d) if d not in LONGDOUBLES else np.array([0.0, -0.0, 1.5, np.inf, np.nan], d)
    for x in (a, sample(d, (2, 3), g.rng), sample(d, (3, 1, 2), g.rng), sample(d, (2, 0), g.rng)):
        for y in layouts(x):
            g.case("identity", identity, y)
            g.case("describe", describe, y)
    for x in layouts(a[1:2].reshape(())):
        g.case("identity", identity, x)
        g.case("describe", describe, x)
    # NumPy scalars, as arguments and results.
    for x in a[:4]:
        g.case("identity", identity, x)
for x in (np.str_("\ud800"), np.zeros(1, "i4,f8")[0]):
    g.case("identity", identity, x)

# Object arrays that hold nothing but NULL pointers, which read as None.
g.case("identity", identity, np.empty((2, 2), object))
g.case("describe", describe, np.empty((2, 2), object)[:, 1:])
g.case("item01", lambda a: a[0, 1], np.empty((2, 2), object))

# Results.
g.case("sequences", lambda: (np.arange(3), [np.float32(1.5), {"k": np.eye(2)}], None))
g.case("slogdet", np.linalg.slogdet, np.array([[2.0, 0.0], [0.0, 0.5]]))
g.case("shape", np.shape, np.zeros((2, 3)))
g.case("scalars", lambda: (np.bool(True), np.int64(3), np.float64(0.5), True, 3, 0.5))
g.case("padded", copy, sample(np.dtype([("a", "i1"), ("b", "f8")], align=True), 3, g.rng))

# Errors and warnings.
g.case("reshape", np.reshape, np.arange(6), (4, 2))
g.case("axis", np.sum, np.arange(3), axis=2)
g.case("memory", np.zeros, (2**40, 2**10))
g.case("log", np.log, np.array([-1.0, 0.0, 1.0]))
g.case(
    "warn",
    warn,
    ("ComplexWarning", "one"),
    ("DeprecationWarning", "two"),
    ("RuntimeWarning", "three"),
)

# Written arguments and shared memory.
a = np.arange(12.0).reshape(3, 4)
g.case("double_into", double_into, a[:, :2], a[:, 2:], mutates=1)
g.case("double_into", double_into, a[1], out=np.full(9, np.nan)[::2][:4], mutates="out")
a = np.arange(10)
g.case("overlap", overlap, a[:6], a[3:9], mutates=1)
g.case("overlap", overlap, a, a, mutates=(0, 1))
raw_memory = np.zeros(33, "u1")
g.case("overlap", overlap, raw_memory[1:].view("f8"), raw_memory[1:].view("i4")[2:3], mutates=1)
b = bytearray(24)
g.case("overlap", overlap, np.frombuffer(b, "i4"), np.frombuffer(b, "i2", offset=8), mutates=1)

# Layout of results, and results that are views of arguments.
a = sample("f8", (3, 4), g.rng)
g.case("transpose", np.transpose, a)
g.case("tail", lambda a: a[1:, ::-2], a.copy("F"))
g.case("fortran", np.asfortranarray, a)
g.case("broadcast_to", np.broadcast_to, a[0], (2, 4))
g.case("copy", copy, a[::-1])
g.case("empty", lambda: np.empty((2, 0, 3)))
g.case("empty_view", lambda a: a[:, 1:1], a)

# Getters.
g.case(
    "getters",
    lambda *args, **kwargs: None,
    a[0],
    (a, [1, 2.5]),
    np.float32(2.5),
    -7,
    2.5,
    1 - 1j,
    "text",
    b"bytes",
    (2, -1),
    shape=(2, 3),
    n=4,
    none=None,
    axis=(0, -1),
    dtype=np.float32,
    typestr=">i2",
    casting="same_kind",
    order="F",
    index=(slice(1, None, -1), None, Ellipsis, 3, [1, 2], [True, False], "f", ["a", "b"], True),
    mapping={"a": 1, "b": (2, 3)},
    flag=np.bool(True),
    novalue=np._NoValue,
)

g.save()

g = Golden("testkit", "selftest_object")

# Arrays that hold references, for selftest_object.rs.
a = np.array([1, -2.5, None, "x'y", 2**64 - 1, True], object)
for x in layouts(a):
    g.case("object", identity, x)
    g.case("object_describe", describe, x)
g.case("object", identity, np.array([(1, 5), (2, None)], [("a", "i1"), ("b", "O")]))
g.case("object_item", lambda a, i: a[i], a, 1)
g.case("object_item", lambda a, i: a[i], a, 4)
g.case("object_double", double_into, np.arange(3), out=np.empty((2, 3), object), mutates="out")
g.case("object_double", double_into, np.arange(2), out=a.copy()[1::3], mutates="out")

# Elements of every kind, nested ones too.
nested = np.array([[1, [2.0, None]], ["x", (10**30, b"\0'")]], object)
for d in [np.dtype("O"), np.dtype([("a", "i2"), ("b", "O")])]:
    g.case("object_kinds", identity, special(d))
    g.case("object_kinds", identity, sample(d, (2, 2), g.rng)[::-1])
g.case("object_kinds", identity, nested)
for d in VSTRINGS:
    g.case("string", identity, special(d))
    g.case("string", identity, sample(d, (2, 2), g.rng)[::-1])
# The port has no objects for NumPy's own scalars.
g.case("later", identity, np.array([np.float32(3)], object))

g.save()
