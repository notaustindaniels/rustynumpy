"""Golden cases for conversions from and to StringDType, and for storing single values.

Writes vstring_casts, vstring_casts_object and vstring_items."""

import itertools

from golden import *  # must come before numpy
import numpy as np

T = StringDType
nan, inf = np.nan, np.inf
NAN, NONE, TEXT, EMPTY, PLAIN, STRICT = (
    T(na_object=nan),
    T(na_object=None),
    T(na_object="__nan__"),
    T(na_object=""),
    T(),
    T(coerce=False),
)
STRICT_NAN = T(na_object=nan, coerce=False)
DTYPES = [PLAIN, NAN, NONE, TEXT, EMPTY, STRICT, STRICT_NAN]
LONG = "The quick brown fox jumps over the lazy dog. "


def missing(dt):
    na = getattr(dt, "na_object", 0)
    return [] if na == 0 and na is not None else [na]


g = Golden("core", "vstring_casts", duplicates="skip")
late = Golden("core", "vstring_casts_object", duplicates="skip")


def astype(a, dtype, **kwargs):
    return a.astype(dtype, **kwargs)


def layouts(a):
    """The array in native order, swapped, with steps, and misaligned."""
    yield a
    if a.dtype.byteorder != "|" or a.dtype.char in "SU":
        yield a.astype(a.dtype.newbyteorder("S")) if a.dtype.kind != "T" else a[::-1]
    yield a[::-2]
    if a.dtype.kind != "T" and a.dtype.char not in "gG":
        b = np.zeros(a.nbytes + 1, "u1")[1:].view(a.dtype)
        b[...] = a
        yield b


# To StringDType.
SOURCES = [np.array([True, False, True])]
for code in "bBhHiIlLqQ":
    info = np.iinfo(code)
    SOURCES.append(np.array([0, 1, 42, info.min, info.max], code))
# `longdouble` is `float64` in the port: use numbers that both print alike.
SOURCES.append(np.array([0.0, -0.0, 1.0, -1.5, 0.125, 1e15, 123456.0, nan, inf, -inf], "g"))
SOURCES.append(np.array([0, 1 + 2j, -1.5j, complex(nan, 1), complex(1, -inf), complex(-0.0, -0.0)], "G"))
for code in "efd":
    info = np.finfo(code)
    values = [0.0, -0.0, 1.0, -1.5, 0.1, 1 / 3, 1e16, 1e-5, 1e5, 123456.0, float(info.max), float(info.tiny), nan, inf, -inf]
    with np.errstate(all="ignore"):
        SOURCES.append(np.array(values, code))
for code in "FD":
    SOURCES.append(np.array([0, 1 + 2j, -1.5j, complex(nan, 1), complex(1, -inf), 1e20 + 1e-7j, complex(-0.0, -0.0), 0.1 + 0.2j], code))
SOURCES += [
    np.array(["", "a", "abc", "\u00e9\u4e2d\U0001d11e", "a\0b", LONG]),
    np.array([b"", b"a", b"abc", "\u00e9\u4e2d\U0001d11e".encode(), b"a\0b", LONG.encode()]),
    np.array([b"a", b"\xc3\xa9", b"b\0c", b""], "V4"),
    np.array([(1, 2.0), (0, 0.0)], "i4,f8"),
    np.array(["2020-01-02T03:04:05.123", "NaT", "0001-01-01", "-0044-03-15", "1969-12-31T23:59:59.999"], "M8[ms]"),
    np.array(["2020-01", "NaT", "1000"], "M8[M]"),
    np.array([1, 2, 5000], "M8[7D]"),
    np.array([1, 2**40, "NaT"], "M8[as]"),
    np.array(["NaT"], "M8"),
    np.array([0, 5, -7, "NaT", 2**62], "m8[s]"),
    np.array([0, 5, "NaT"], "m8"),
    np.array([1, "NaT"], "m8[25us]"),
]
for unit in ["Y", "W", "D", "h", "m", "s", "us", "ns", "ps", "fs"]:
    SOURCES.append(np.array([0, 123456, -5, "NaT"], f"M8[{unit}]"))
for a in SOURCES:
    for dt in DTYPES:
        g.case("astype", astype, a, dt)
    for b in layouts(a):
        g.case("astype", astype, b, PLAIN)
        g.case("astype", astype, b, NAN)
    for casting in ["no", "equiv", "safe", "same_kind", "unsafe", "same_value"]:
        if a.dtype.char not in "gG":  # their names differ
            g.case("astype", astype, a, PLAIN, casting=casting)
for bad in [b"\xff", b"ok\xc3", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xc0\x80"]:
    for dt in ["S", "S6", "V6"]:
        g.case("astype", astype, np.array([b"fine", bad, b"x"], dt), PLAIN)
for code in [0xD800, 0xDFFF, 0xDBFF]:
    a = np.array([0x61, code, 0x62], np.uint32).view("U1")
    g.case("astype", astype, a, PLAIN)
    g.case("astype", astype, a.astype(">U2"), NAN)
for n in [1, 2, 14, 15, 16, 17, 254, 255, 256, 257, 5000]:
    for c in ["x", "\u00e9", "\U0001d11e"]:
        a = np.array([c * n, c], "U")
        g.case("astype", astype, a, PLAIN)
        g.case("astype", astype, np.array([c * n, c], PLAIN), a.dtype)
        g.case("astype", astype, np.char.encode(a, "utf-8"), PLAIN)
bools = np.array([0, 1, 2], "u1").view("?")
g.case("astype", astype, bools, PLAIN)

# From StringDType.
TEXTS = ["", "a", "abc", "\u00e9\u4e2d\U0001d11e", "a\0b", "a\0", LONG]
FIXED = ["U0", "U1", "U3", ">U3", "U60", "S1", "S3", "S60", "V1", "V3", "V60", "U", "S", "V", "?", "i4,f8", "(2,)U3", "U3,U3"]
for dt in DTYPES:
    for values in [TEXTS, TEXTS[:3] + missing(dt), ["\u00e9"] + missing(dt)]:
        a = np.array(values, dt)
        for to in FIXED:
            g.case("astype", astype, a, np.dtype(to))
        g.case("astype", astype, a[::-2], np.dtype("U3"))
    ascii = np.array(["", "a", "a" * 20, "a\0b"], dt)
    for to in FIXED:
        g.case("astype", astype, ascii, np.dtype(to))
    for to in DTYPES:
        g.case("astype", astype, np.array(TEXTS + missing(dt), dt), to)
        g.case("astype", astype, np.array(TEXTS, dt), to)
        for casting in ["no", "safe", "same_kind"]:
            g.case("astype", astype, np.array(TEXTS, dt), to, casting=casting)

INTS = """0 1 -1 +5 -0 127 128 -128 -129 255 256 32767 32768 -32769 65535 65536 2147483647 2147483648 -2147483649 4294967295 4294967296
9223372036854775807 9223372036854775808 -9223372036854775808 -9223372036854775809 18446744073709551615 18446744073709551616
123456789012345678 1234567890123456789 -123456789012345678 1_000 1__0 _1 1_ 0x10 1.0 1e3 abc - -- 007 \u0663 \u00b2 1\0 12a""".split(" ")
INTS = [w for part in INTS for w in part.split("\n")]
INTS += ["", " 12 ", "\t7\n", "\u20035\u2003", "1 2", "9" * 5000, "nan", "- 1"]
FLOATS = """0 -0 1 1.5 -2.5 .5 5. 1e5 1E-5 1e400 -1e400 1e-400 1e-320 3.5e38 1e39 65504 65520 1e5 nan NaN -nan inf -Infinity infinity infin
1_0.5 1__0 0x1p3 0x1.8 1e 1e+ e5 abc 1.7976931348623159e308 2.2250738585072011e-308 1.0f \u0663.\u0665 0.1 1\0 1.0000000596046448""".split(" ")
FLOATS = [w for part in FLOATS for w in part.split("\n")]
FLOATS += ["", " 1.5 ", "\t2\n", "1.5 x", "1" * 400, "0." + "1" * 400]
COMPLEXES = """0 1 1j 1+2j -1.5-2.5J (1+2j) j -j nan+infj 1e400j 1e-400+1j 1e39+1j 1+1e39j 1+ 1+2 1j+2 ((1)) 1_0j \u0663j 1+2j\0""".split(" ")
COMPLEXES += ["", " 1+2j ", "( 1+2j )", "1 +2j", "1+2jx"]


def same_as_double(word, code):
    """Is the longdouble result a number that float64 has too, or an error?"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x = np.array([word], PLAIN).astype(code)
        except Exception:
            return True
        return np.array_equal(x.astype("D" if code == "G" else "d").astype(code), x, equal_nan=True)



for code in FIXED + ["M8", "m8", "M8[s]", "O", "T", "(2,)T", "T,i4"] + list("bBhHiIlLqQefdFD"):
    for dt in [PLAIN, NAN]:
        for casting in ["no", "equiv", "safe", "same_kind", "unsafe"]:
            h = late if code == "O" else g
            h.case("can_cast", np.can_cast, dt, np.dtype(code), casting)
            h.case("can_cast", np.can_cast, np.dtype(code), dt, casting)
TARGETS = {**{c: INTS for c in "bBhHiIlLqQ"}, **{c: FLOATS for c in "efdg"}, **{c: COMPLEXES for c in "FDG"}}
for code, words in TARGETS.items():
    for word in words:
        a = np.array([word], PLAIN)
        if code in "gG" and not same_as_double(word, code):
            continue
        for to in [code] if code in "gG?bB" else [code, ">" + code]:
            g.case("astype", astype, a, np.dtype(to))
    good = []
    for word in words:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                np.array([word], PLAIN).astype(code)
                if code not in "gG" or same_as_double(word, code):
                    good.append(word)
            except Exception:
                pass
    for dt in DTYPES:
        g.case("astype", astype, np.array(good, dt), np.dtype(code))
        g.case("astype", astype, np.array(["1"] + missing(dt), dt), np.dtype(code))
        g.case("astype", astype, np.array([""], dt), np.dtype(code))
    a = np.array(good, PLAIN)
    g.case("astype", astype, a[::-2], np.dtype(code))
    if code not in "gGbB":
        g.case("astype", astype, a, np.dtype(">" + code))
        g.case("astype", astype, a, np.dtype([("a", "i1"), ("b", code)]))
    if code == "e":
        g.case("astype", astype, np.array(["1e6", "2", "1e7"], PLAIN), np.dtype(code))
for dt in DTYPES:
    # What was written before an error, and targets that are not contiguous.
    a = np.array(["1", "2", "x", "4"], dt)
    for to in ["i4", ">i4", "f8", "c8", "i1", "M8[s]", "m8[s]", "S2"]:
        g.case("copyto", np.copyto, np.zeros(4, to), a, casting="unsafe", mutates=0)
    g.case("copyto", np.copyto, np.zeros((4, 2), "i4")[:, 1], a[:2].repeat(2), casting="unsafe", mutates=0)
    g.case("astype", astype, np.array(TEXTS + missing(dt), dt), np.dtype("?"))

TIMES = ["2020-01-02", "2020-01-02T03:04:05.678901234", "2020", "nat", "NaT", "", "now?", "2020-13", "-0044-03-15", "2020-01-02T03:04Z", "2020-01-02 03", "12", "20200102", "2020-01-02T03:04+01:00", " 2020", "292277026597-01-01"]
SPANS = ["0", "12", "-7", "nat", "NAT", "", "1.5", "x", "9223372036854775807", "9223372036854775808", "-9223372036854775808", " 5 ", "1_0"]
for words, units in [(TIMES, ["M8", "M8[D]", "M8[s]", ">M8[ns]", "M8[7D]", "M8[Y]", "M8[as]"]), (SPANS, ["m8", "m8[D]", ">m8[ns]"])]:
    for to in units:
        for word in words:
            g.case("astype", astype, np.array([word], PLAIN), np.dtype(to))
        for dt in DTYPES:
            g.case("astype", astype, np.array(words[:1] + ["", "NaT"] + missing(dt), dt), np.dtype(to))
for dt in DTYPES:
    a = np.array(["x"] * 3, dt)
    for source in [np.arange(3), np.array([1.5, nan, 2]), np.array(["a", "b", "c"]), np.array("q"), np.array([b"1", b"\xff", b"3"]), np.array(["u", "v", "w"], NAN)]:
        g.case("copyto", np.copyto, a, source, casting="unsafe", mutates=0)
    g.case("copyto", np.copyto, a, np.arange(3), where=np.array([True, False, True]), mutates=0)
    g.case("copyto", np.copyto, a[1:], a[:2], mutates=(0, 1))
    g.case("copyto", np.copyto, a, a[::-1], mutates=(0, 1))
    for source in [np.arange(3).astype(object), np.array([None, "a", 1.5], object), np.array([nan, b"a", b"\xff"], object)]:
        late.case("astype", astype, source, dt)
    late.case("astype", astype, np.array(["a", ""] + missing(dt), dt), np.dtype(object))
    late.case("copyto", np.copyto, np.zeros(3, object), a, mutates=0)
g.save()
late.save()


g = Golden("core", "vstring_items", duplicates="skip")
SCALARS = [
    "xx", "", "a\0", "\u00e9", LONG, np.str_("xx"), np.str_("a\0"), b"xx", b"\xff", b"\xc3\xa9", b"a\0", np.bytes_(b"xx"), np.bytes_(b"\xff"),
    1, 0, -5, 2**63, 2**64, -(2**70), True, False, np.True_, np.int8(3), np.uint64(2**64 - 1), np.int64(7), 7, 7.0,
    1.5, 0.1, 1e16, 1e-5, -0.0, nan, inf, np.float16(0.1), np.float32(0.1), np.float64(0.1), np.float64(nan), np.float32(nan), np.float16(nan),
    1 + 2j, complex(nan, 0), np.complex64(1 + 2j), np.complex128(0.1j),
    np.datetime64("2020-01-01"), np.datetime64("NaT"), np.datetime64("2020-01-01T01:02:03.5"), np.timedelta64(3, "D"), np.timedelta64(1, "s"), np.timedelta64("NaT"), np.timedelta64(5),
    np.void(b"ab"), "\ud800", "a\udc80\ud800b", "nan", "None", "__nan__",
]  # fmt: skip
LISTS = [
    [1, 2], (1, "a"), (1,), [], (), [[1.5, 2j], "\u00e9'", b"x"], [True, False], [np.int8(1), np.float32(0.1)], [2**70], [nan], ["a\0"],
    [np.str_("a"), np.True_], [np.datetime64("2020-01-01")], [None], (None, [None, 1]),
]  # fmt: skip
ARRAYS = [
    np.array([1, 2]), np.array(3), np.array(1.5), np.array("xx"), np.array(b"\xff"), np.array([[1.5, nan]]), np.array(["a"]), np.array("a", NAN),
    np.array(nan), np.array([]), np.arange(2000), np.array(True), np.array(5, ">i4"),
]  # fmt: skip


def setitem(a, index, value):
    a[index] = value


def fill(a, value):
    a.fill(value)


for dt in DTYPES:
    for value in SCALARS + [None]:
        g.case("setitem", setitem, np.array(["old", "x"], dt), 0, value, mutates=0)
        g.case("setitem", setitem, np.array(["old", "x"], dt), slice(None), value, mutates=0)
        g.case("fill", fill, np.array(["old", "x"], dt), value, mutates=0)
        for shape in [lambda v: v, lambda v: [v], lambda v: [v, "b"], lambda v: [[v], [v]]]:
            g.case("array", np.array, shape(value), dtype=dt)
        if value is not None and not (type(value) is int and abs(value) > 2**63):
            g.case("full", np.full, (2,), value, dtype=dt)
    for value in LISTS + ARRAYS:
        g.case("setitem", setitem, np.array(["old", "x"], dt), 0, value, mutates=0)
        g.case("setitem", setitem, np.array("old", dt), (), value, mutates=0)
        g.case("setitem", setitem, np.array(["old", "x"], dt), slice(None), value, mutates=0)
        g.case("array", np.array, value, dtype=dt)
        g.case("fill", fill, np.array(["old", "x"], dt), value, mutates=0)
    for value in [[[1, 2], [3]], [[1, 2], [3.5, "x"]], [np.array([1, 2]), [3, nan]], [np.array(1), b"b"], [["a", None], [nan, True]]]:
        g.case("array", np.array, value, dtype=dt)
    for value in [["a", "b"], [1, 2], [1.5, nan], ["\u00e9", LONG], [None, "a"]]:
        g.case("setitem", setitem, np.array(["old", "x"], dt), slice(None), value, mutates=0)
        g.case("setitem", setitem, np.array([["old"], ["x"]], dt), slice(None), value, mutates=0)
g.save()
