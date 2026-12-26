"""Conversions between arrays of objects and all other dtypes: `astype`, assignment, `np.array`,
`item` and `fill`, with the errors for objects that do not fit."""

import datetime as dt

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "object_casts", duplicates="skip")
times = Golden("core", "object_casts_times", duplicates="skip")
texts = Golden("core", "object_casts_vstring", duplicates="skip")
rng = g.rng
T = np.dtypes.StringDType

OBJECTS = [
    None, True, False, 0, 1, -1, 127, 128, 255, -129, 65536, 2**31, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64,
    -(2**63) - 1, 10**400, 0.0, -0.0, 1.5, -2.5, 65519.9, 65520.0, 1e39, 1e-50, 1e300, float("nan"), float("inf"),
    -float("inf"), 1 + 2j, 3 + 0j, complex("nan+infj"), "", "a", "abc", "12", " 12 ", "1_000", "-7", "1.5", "1e400", "nan",
    "Infinity", "1+2j", "0x10", "True", "\u0661", "\u00e9\U0001f600", "\udc80", "a\0b\0", "NaT", "2020-02-29", "2020-02-29T12:30",
    "5", "1" * 400, b"", b"a", b"12", b" 1.5 ", b"\xff\x00a\x00", b"2020-01-01", b"\xc3\xa9", b"1+2j",
    (), (1,), (1, 2), (1, 2, 3), (1, "a"), ((1, 2), 3), [], [1], [1, 2], [1, 2, 3], [[1, 2], [3, 4]], ["a", "b"],
    dt.date(2020, 2, 29), dt.datetime(2020, 2, 29, 12, 30, 5, 7), dt.datetime(1, 1, 1), dt.timedelta(1, 2, 3),
    dt.timedelta(-999999999),
    np.int8(-5), np.uint64(2**64 - 1), np.float32(1.1), np.float64(1e300), np.float16("nan"), np.bool(True),
    np.complex64(1 - 2j), np.complex128(3), np.str_("12"), np.bytes_(b"12"),
    np.array(7), np.array(1.5), np.array("12"), np.array([1]), np.array([1, 2]), np.array([[1, 2], [3, 4]]), np.array(None),
    np.dtype("f4"),
]
TIMES = [np.datetime64("2020-02-29T12", "h"), np.datetime64("NaT"), np.timedelta64(5, "m"), np.timedelta64(7)]

NUMBERS = [np.dtype(c) for c in "?bBhHiIqQefdFD"] + [np.dtype(c) for c in (">i2", ">u8", ">f4", ">f8", ">c16")]
TEXTS = [np.dtype(c) for c in ("S", "S1", "S5", "U", "U1", "U5", ">U3", "V", "V1", "V4")] + [
    T(), T(coerce=False), T(na_object=None), T(na_object=float("nan")), T(na_object="abc")]
RECORDS = [np.dtype([("a", "i4"), ("b", "O")]), np.dtype([("a", "f8"), ("b", "U2")]), np.dtype([("x", "i2")]), np.dtype([])]
SUBARRAYS = [np.dtype([("a", "i4", (2,))]), np.dtype([("a", "O", (2, 2)), ("b", "S1")])]
MOMENTS = [np.dtype(c) for c in ("M8", "M8[Y]", "M8[D]", "M8[h]", "M8[us]", "M8[ns]", ">M8[s]", "M8[3D]")]
DELTAS = [np.dtype(c) for c in ("m8", "m8[Y]", "m8[D]", "m8[s]", "m8[us]", ">m8[ms]", "m8[2h]")]


def objects(*values):
    a = np.empty(len(values), object)
    for i, v in enumerate(values):
        a[i] = v
    return a


def chars(value):
    """The type codes of all dtypes, arrays and scalars in a value."""
    if isinstance(value, np.dtype):
        if value.subdtype:
            return chars(value.base)
        return value.char + "".join(chars(value[name]) for name in value.names or ())
    if isinstance(value, np.ndarray):
        found = chars(value.dtype)
        return found + "".join(map(chars, value.flat)) if value.dtype.hasobject else found
    if isinstance(value, (list, tuple)):
        return "".join(map(chars, value))
    return chars(value.dtype) if isinstance(value, np.generic) else ""


def record(name, f, *args, **kwargs):
    found = chars([*args, *kwargs.values()])
    topic = texts if "T" in found else times if "M" in found or "m" in found else g
    try:
        topic.case(name, f, *args, **kwargs)
    except Unencodable as e:
        if "cannot record" not in str(e) and "longdouble" not in str(e):
            raise


def is_time(dtype):
    return dtype.kind in "mM"


def astype(a, dtype, casting="unsafe"):
    return a.astype(dtype, casting=casting)


def setitem(a, value):
    a[0] = value[0]


def assign(a, value):
    a[...] = value[0]


def fill(a, value):
    a.fill(value[0])


def array(value, **kwargs):
    return np.array(value[0], **kwargs)


def full(shape, value, **kwargs):
    return np.full(shape, value[0], **kwargs)


def copyto(a, value):
    np.copyto(a, value)


# --- from objects ---------------------------------------------------------------------------

for dtype in NUMBERS + TEXTS + RECORDS + SUBARRAYS + MOMENTS + DELTAS:
    for value in OBJECTS + TIMES:
        record("astype", astype, objects(value), dtype)
    name = dtype.char
    if dtype.itemsize or dtype.char == "T":
        for value in OBJECTS:
            if rng.random() < 0.35 or dtype.char in "T" or isinstance(value, (np.ndarray, np.generic, list, tuple)):
                old = np.zeros(2, dtype)
                record("setitem", setitem, old, objects(value), mutates=0)

# sizes and units that depend on all elements
MIXES = [
    [1, "abc", 2.5], ["a", "bcd", None], [b"ab", b"c"], [b"ab", "cde", 1.25], [10**30, 1], [None, None], [True, 1],
    [1 + 1j, 2], ["\u00e9", "a"], [dt.date(2020, 1, 1), dt.datetime(2020, 1, 1, 5)], [dt.date(2020, 1, 1), None, "2021"],
    [dt.timedelta(1), 5], [1, 2], ["2020", "2021-05", "2022-01-01T05"], ["x", 1], [[1], "ab"], [(1, 2), (3, 4)], [],
    [np.float32(0.1), 1], [np.int8(3), "a"], [1.0, float("nan"), None], [np.array([1, 2]), 5],
]
for mix in MIXES:
    a = objects(*mix)
    for dtype in ["S", "U", "V", "M8", "m8", T(), "O", "f8", "i8", "?", "D", "S2", "U2", "V3"]:
        dtype = np.dtype(dtype)
        record("astype", astype, a, dtype)
    if len(mix) == 2:
        record("astype", astype, a, np.dtype("i4,O"))
for casting in ["no", "equiv", "safe", "same_kind", "same_value", "unsafe"]:
    for dtype in ["O", "f8", "i4", "S", "U3", "?", "V2", "M8[D]", "m8", T(), "i4,O"]:
        dtype = np.dtype(dtype)
        record("astype", astype, objects(1, 2), dtype, casting=casting)
        if dtype.itemsize and not is_time(dtype):
            record("astype", astype, np.zeros(2, dtype), np.dtype("O"), casting=casting)

# --- to objects -----------------------------------------------------------------------------

SOURCES = [
    np.array([0, 1], "?"), np.array([-128, 127], "b"), np.array([255], "B"), np.array([-5, 5], ">i2"),
    np.array([2**63, 2**64 - 1], "Q"), np.array([-(2**63)], "q"), np.array([1.1, -0.0, np.nan, np.inf], "e"),
    np.array([1.1, 1e-45, 3e38], "f"), np.array([0.1, 5e-324, -np.inf]), np.array([0.1, 2], ">f8"),
    np.array([1 + 2j, complex("nan+infj")], "F"), np.array([1 + 2j, -0.0]), np.array([1 + 2j], ">c16"),
    np.array([b"", b"ab", b"a\0b"]), np.array(["", "ab", "\U0001f600\u00e9", "a\0b"]), np.array(["ab", "c"], ">U2"),
    np.array(["", "ab", "\u00e9 a text of more than fifteen bytes"], T()), np.array(["a", None], T(na_object=None)),
    np.array(["a", np.nan], T(na_object=np.nan)), np.array(["a", "b"], T(na_object="b")),
    np.array([b"ab\0", b"\0\xff\1"], "V3"), np.zeros(2, "V1"),
    np.array([(1, 2.5), (3, 4.5)], "i4,f4"), np.array([(1, ("a", 2 + 1j))], [("a", "i4"), ("b", [("c", "U2"), ("d", "D")])]),
    np.array([((1, 2), "a")], [("a", "i4", (2,)), ("b", "S1")]), np.array([(None, [1])], "O,O"), np.zeros(2, []),
    np.array([None, "a", [1], 2**80], object),
]
MOMENT_SOURCES = [
    np.array(["2020-02-29", "NaT", "0001-01-01", "9999-12-31", "-5000-01-01", "12000-01-01"], "M8[D]"),
    np.array(["2020-02-29T12:30:05.000007", "NaT", "1500-01-01"], "M8[us]"), np.array(["2020", "NaT"], "M8[Y]"),
    np.array(["2020-02-29T12:30:05.000007001"], "M8[ns]"), np.array(["2020-02-29T12"], ">M8[h]"), np.array(["NaT"], "M8"),
    np.array([5, -7], "m8[D]"), np.array([5, -(2**62)], "m8[us]"), np.array([5], "m8[Y]"), np.array([5, -1], "m8"),
    np.array([5], "m8[ns]"), np.array([5, 7], ">m8[h]"), np.array([2**62], "m8[D]"),
    np.array([(1, np.datetime64("2020-01-01"))], "i4,M8[D]"),
]
O = np.dtype("O")
for a in SOURCES + MOMENT_SOURCES:
    record("astype", astype, a, O)
    record("astype", astype, np.repeat(a, 3)[::-2], O)
    record("astype", astype, a[:0], O)
    record("tolist", lambda a: objects(a.tolist()), a)
    record("item", lambda a: objects(a.item()), a[:1])
    record("array", array, objects(a[0]), dtype=O)
    record("setitem", setitem, objects(1, 2), objects(a[-1]), mutates=0)
    record("copyto", copyto, objects(None, "old"), a[:1], mutates=0)
    record("astype and back", lambda a: a.astype(object).astype(a.dtype), a)

# a value for all elements
for value in OBJECTS:
    for shape in [(3,), (2, 2), (), (0,)]:
        record("fill", fill, np.zeros(shape, object), objects(value), mutates=0)
    record("full", full, (2,), objects(value), dtype=O)
    for dtype in ["f8", "U3", "i4"]:
        record("fill", fill, np.zeros(2, dtype), objects(value), mutates=0)

# --- np.array of nested lists ---------------------------------------------------------------

NESTED = [
    [1, "a"], [None], [[1, 2], [3]], [[1, 2], [3, 4]], [(1, 2), [3, 4]], [[], []], [[1], []], [], (), [[[1]], [[2]]], 5, None, "abc",
    [np.array([1, 2]), np.array([3, 4])], [np.array([1, 2]), np.array([3])], [np.array([1, 2]), 3], [np.array([1, 2]), None],
    [np.array(1), 2], [np.array([[1, 2]]), [3, 4]], [[1, 2], np.array([3, None], object)], [1, [2, [3, [4]]]],
    [np.array([]), np.array([])], [np.zeros((0, 2)), np.zeros((0, 3))], [np.float32(1), np.int8(2)], [2**70], [2**70, 1.5], [2**64, "a"],
    [dt.date(2020, 1, 1)], [dt.date(2020, 1, 1), 1], [np.array([1, 2]), [3, [4]]], [[1, None], [2, "b"]], [b"a", "b"], [b"a", 1], [None, 1.5],
    [(1,), (2,)], [[(1, 2)], [(3, 4)]],
]
for value in NESTED:
    record("array", array, objects(value))
    record("array", array, objects(value), dtype=O)
    for ndmin in [0, 2, 4]:
        record("array", array, objects(value), dtype=O, ndmin=ndmin)
    for ndmax in [1, 2]:
        record("array", array, objects(value), dtype=O, ndmax=ndmax)
    for shape in [(2,), (2, 2), (1,), ()]:
        a = np.zeros(shape, object)
        record("assign", assign, a, objects(value), mutates=0)
        if shape and shape[0] == 2:
            record("setitem", setitem, np.zeros(shape, object), objects(value), mutates=0)

g.save()
times.save()
texts.save()
