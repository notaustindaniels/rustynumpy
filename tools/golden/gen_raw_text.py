"""Golden cases for crates/core/src/raw: np.fromstring, np.fromfile and ndarray.tofile.

  raw_text     all numbers, text and binary
  raw_tofile   elements as text; the operation says what they need: plain, dates, objects or
               arrays inside of structures
"""

import contextlib
import itertools
import os
import tempfile

import golden
import numpy as np
from golden import Golden, layouts, sample, special
from numpy.dtypes import StringDType

d = np.dtype
g = Golden("core", "raw_text", duplicates="skip")
rng = g.rng
folder = tempfile.mkdtemp()
name = os.path.join(folder, "data")
NUMBERS = golden.ALL_NUMERIC + golden.LONGLONGS + [d("g")]
TIMES = [d("M8[s]"), d("m8[D]"), d("M8")]


def record(*args, **kw):
    # Values that need the precision of a real longdouble cannot be recorded.
    with contextlib.suppress(golden.Unencodable):
        g.case(*args, **kw)


def fromstring(string, dtype=float, *, count=-1, **kw):
    if count >= 0:
        with contextlib.suppress(ValueError):
            if len(np.fromstring(string, dtype, **kw)) < count:
                return  # The end of the array is not initialised, but zero in the port.
        kw["count"] = count
    record("fromstring", np.fromstring, string, dtype, **kw)


def read(data, start=0, **kw):
    with open(name, "wb") as f:
        f.write(data)
    with open(name, "rb") as f:
        f.seek(start)
        a = np.fromfile(f, **kw)
        return a, f.tell()


def fromfile(data, *args, **kw):
    record("fromfile", read, data, *args, **kw)


def both(text, dtype=float, **kw):
    fromstring(text, dtype, **kw)
    fromfile(text if isinstance(text, bytes) else text.encode(), dtype=dtype, **kw)


INTS = ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "q", "Q"]
WORDS = [
    "0", "1", "-1", "+5", "- 5", "+ 5", "+-5", "--5", "007", "0x10", "0b1", "1.5", "1e3", "12abc", "abc",
    "127", "128", "-128", "-129", "255", "256", "32767", "32768", "-32769", "65535", "65536",
    "2147483647", "2147483648", "-2147483649", "4294967295", "4294967296", "4294967297",
    "9223372036854775807", "9223372036854775808", "-9223372036854775808", "-9223372036854775809",
    "18446744073709551615", "18446744073709551616", "99999999999999999999", "-99999999999999999999",
    "1_000", "", " ", "  3", "3  ", "\t3\n", "\v3\f", "1\x002", "\x00", "-", "+", "\xa03",
]  # fmt: skip
for word, dtype in itertools.product(WORDS, [*INTS, *TIMES[:2]]):
    both(word, dtype, sep=" ")
    both(word, dtype, sep=" ", count=1)
FLOATS = [
    "0", "-0", "-0.0", "1.", ".5", "-.5e2", ".", "-.", "e5", ".e5", "1e", "1e+", "1e5", "1E-5", "1e5.5", "1..2", "1.2.3",
    "nan", "NaN", "-nan", "+nan", "nan(123)", "nan(a_b)", "nan(", "nan(1 2)", "nan()x", "na", "n", "nanx",
    "inf", "Inf", "-inf", "+INF", "infinity", "-Infinity", "infinite", "infin", "in", "i", "+", "-", "+ 1", "- 1",
    "1e400", "-1e400", "1e-400", "4.9e-324", "1.7976931348623157e308", "0.1", "0.30000000000000004",
    "123456789012345678901234567890", "3.4028236e38", "65519.99", "65520", "2.98e-8", "abc", "1abc", "0b1", "1_0",
    "", " ", "\n ", "  1", "1 ", "1j", "1+2j", "1-2j", "1+2", "1+j", "+j", "j", "2j", "-2.5e3j", "1 +2j", "1+ 2j",
    "1+2J", "1+2jj", "1j+2", "1++2j", "nan+infj", "1e5+1e-5j", "1+2j3", "\xff", "1\xff", "1+2\xff", "1+2j\xff",
    "5e-324", "2.2250738585072014e-308", "1" + "0" * 118, "1" + "0" * 119, "1" + "0" * 120, "0." + "1" * 200, " " * 200 + "7",
    "1" * 119 + "+1j",
]  # fmt: skip
for word, dtype in itertools.product(FLOATS, ["f8", "f4", "e", "?", "F", "D", "g"]):
    data = word.encode("latin1")
    fromfile(data, dtype=dtype, sep=" ")
    fromfile(data, dtype=dtype, sep=" ", count=1)
    fromstring(data, dtype, sep=" ")
    fromstring(data, dtype, sep=" ", count=1)
HEX = ["0x10", "0X1F", "0x1.8", "0x.8p1", "0x1p10", "-0x1p-3", "0x", "0xg", "0x1p", "0x1p+", "0x.p1", "0x1p-1074",
       "0x1.8p-1070", "0x1fffffffffffff", "0x1p5 0x2", "0x1p1000", "+0x0p99999", "0x1.8p3x"]  # fmt: skip
for word in HEX:
    both(word, "g", sep=" ")
    both(word, "f8", sep=" ")

# Separators.
SEPS = [" ", ",", ", ", " ,", " , ", "  ", "\t", ",,", ", ,", "a", "ab", " a b ", "\n", ";\n", ".", "1", "-", "é", "  a", "a  "]
TEXTS = [
    "1 2 3", "1,2,3", "1, 2, 3", "1 ,2 ,3", "1 , 2 , 3", "1  2\n3", "1,,2,,3", "1, ,2, ,3", "1,  ,2", "1a2a3", "1ab2ab3",
    "1 a b 2 a b 3", "1a b2", "1 ab 2", "1;\n2;\n3", "1;2", "1.2.3", "11213", "1-2-3", "1 2 3 ", "1,2,3,", "1,2,3, ",
    " 1,2", ",1,2", "1 2,3", "1,2 3", "1é2é3", "1a 2", "1 a2", "1aa2", "1,2\x003", "1 2 x", "1 x 2", "1,2,x", "1,2,3,,", "1ab", "1a",
]  # fmt: skip
for sep, text in itertools.product(SEPS, TEXTS):
    for dtype in ("f8", "i4"):
        both(text, dtype, sep=sep)
        both(text, dtype, sep=sep, count=2)
for count in (-1, -7, 0, 1, 2, 3):
    both("1, 2, 3", "i8", sep=",", count=count)
    both("1, 2, 3 x", "f4", sep=",", count=count)
    both("", "i8", sep=",", count=min(count, 0))
fromfile(b"1, 2, 3", dtype="i8", sep=",", count=9)
fromfile(b"", dtype="i8", sep=",", count=9)
fromfile(b"", dtype="?", sep=",", count=9)
fromfile(b"junk 5 6", 4, dtype="i4", sep=" ")
fromfile(b"junk 5 6 7", 4, dtype="i4", sep=" ", count=2)
fromfile(b"5 6 7", 30, dtype="i4", sep=" ")
# More than the block by which NumPy enlarges the array, and than any buffer.
long = " ".join(map(str, range(9000)))
both(long, "i4", sep=" ")
both(long, "f8", sep=" ", count=8500)
for dtype in NUMBERS:
    if dtype.char == "g":
        continue
    a = special(dtype) if dtype.kind != "c" else sample(dtype, 20, rng)
    both(",".join(str(v.item()).strip("()") for v in a), dtype, sep=",")
    both(" ; ".join(str(v.item()).strip("()") for v in a), dtype, sep=";")
values = rng.integers(0, 2**63, 60).view("f8")
both(" ".join(map(repr, map(float, values))), sep=" ")
both(" ".join(map("{:.25e}".format, values)), sep=" ")
both(" ".join(map("{:.12g}".format, values)), "f4", sep=" ")

ALL = golden.ALL_DTYPES + golden.LONGDOUBLES + [d("S"), d("U"), d("V"), d([]), d("S0"), d((">i2", (2, 3))), d(("i4", (0,)))]
for dtype in ALL:
    fromstring("1 2", dtype, sep=" ")
    fromstring("1 2", dtype, sep="")
    fromfile(b"1 2", dtype=dtype, sep=" ")
    fromfile(b"1 2", dtype=dtype, sep=" ", count=2)
    if dtype.char not in "gG":
        fromfile(bytes(range(200)), dtype=dtype)
        fromfile(bytes(range(200)), dtype=dtype, count=2)
        fromfile(bytes(range(200)), dtype=dtype, count=2000)
fromstring("1 2", d((">i2", (2, 3))), sep=" ")
fromstring("1 2")
fromstring("")
fromstring("1 2", sep="")
fromstring("1 2", count=1)

data = bytes(rng.integers(0, 256, 100, "u1"))
for dtype in ("u1", "<i2", ">i2", "f8", "S7", "V9", "?", d([("a", "i1"), ("b", ">f4")]), d((">i2", (2, 3)))):
    for count in (-1, -3, 0, 1, 3, 8, 200):
        fromfile(data, dtype=dtype, count=count)
        fromfile(data, 13, dtype=dtype, count=count)
        for offset in (1, 8, 95, 100, 104, 500, -5):
            fromfile(data, 13, dtype=dtype, count=count, offset=offset)
fromfile(data)
fromfile(data, offset=8)
fromfile(b"")
fromfile(b"", count=3)
fromfile(b"ab", dtype="i2", count=2**62)
fromfile(b"ab", dtype="u1", count=2**46)
fromfile(b"1 2", sep=" ", count=2**62)
fromfile(b"1 2", sep=" ", count=2**45)
fromfile(b"1 2", sep=" ", offset=1)
fromfile(b"1 2", sep="", offset=-1)
g.save()

# --- tofile ---

g = Golden("core", "raw_tofile", duplicates="skip")
rng = g.rng


def write(a, sep="", format=""):
    try:
        with open(name, "wb") as f:
            a.tofile(f, sep, format)
    except ValueError as e:
        if "embedded" not in str(e):
            raise
    with open(name, "rb") as f:
        return f.read()


def tofile(a, *args, needs="plain", **kw):
    g.case(f"tofile ({needs})", write, a, *args, **kw)


for dtype in golden.ALL_NUMERIC + golden.LONGLONGS:
    a = sample(dtype, 12, rng)
    tofile(special(dtype), sep=" ")
    tofile(special(dtype), ", ", "%s")
    tofile(special(dtype), ", ", "%r")
    for v in layouts(a.reshape(3, 4)):
        tofile(v)
        tofile(v, sep=",")
    for format in ("%d", "%5.2f", "%g", "%x", "%i;", "%%", "%s %s", "none", "%(a)s", "%", "%c", "%-8a|", "%08.3e", "%q", "é%s"):
        tofile(a[:3], " ", format)
        tofile(a[:0], " ", format)
for format in ("", "%s", "%r", "%d", "%.3f"):
    tofile(np.array([1.0, 1.5, -2, np.nan, np.inf], "g"), " ", format)
    tofile(np.array([1.0, 1.5 - 2j], "G"), " ", format)
for a in (np.array(1.5), np.array([]), np.zeros((2, 0)), np.zeros((2, 2, 2), "u1")):
    tofile(a)
    tofile(a, sep="é")
    tofile(a, sep="\n")
    tofile(a, "", "%d")
PLAIN = [d("S5"), d("U3"), d("V6"), d("S0"), d("U0"), d("V0"), *golden.STRUCTURED[:1], d([]), d([("a", "S2"), ("b", "U2"), ("c", "?")]),
         d([("n", [("k", "u1"), ("h", "f4")]), ("v", "V2")]), d([("one", "F")]),
         d({"names": ["p", "q"], "formats": ["f8", "?"], "offsets": [8, 1], "itemsize": 20})]  # fmt: skip
for dtype in PLAIN:
    if dtype.itemsize and dtype.names is None and dtype.kind != "V":
        a = sample(dtype, 8, rng)
    elif dtype.kind == "V" and dtype.names is None:
        a = np.frombuffer(bytes(range(5 * dtype.itemsize)), dtype) if dtype.itemsize else np.zeros(3, dtype)
    else:
        a = np.zeros(6, dtype)
        if dtype.names:
            for i, n in itertools.product(range(6), dtype.names):
                if dtype[n].names is None and dtype[n].kind != "V":
                    a[n][i] = str(i) if dtype[n].kind in "SU" else i % 2 if dtype[n].kind == "b" else i * 1.5
    for v in layouts(a):
        tofile(v)
        tofile(v, sep=" ")
    for format in ("%s", "%r", "%a", "%.4s", "%12s|", "%d", "%f", "%c"):
        tofile(a[:2], " ", format)
for text in ("a", "é", "aéb", "éà", "\ud800", "€uro", "😀"):
    a = np.array(["ok", text])
    for format in ("", "%s", "%r", "%a"):
        tofile(a, " ", format)
tofile(np.array([b"\xff\x00a", b"it's"]), " ")

DATES = ["2020-02-29", "0001-01-01", "9999-12-31", "1969-12-31", "NaT", "-0044-03-15", "10000-01-01"]
for unit in ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "3D", "7s"):
    a = np.array(DATES if unit not in ("ns",) else DATES[:1] + ["NaT"], f"M8[{unit}]")
    a = np.concatenate([a, np.array([-1, 0, 1, 1234567, 86399], "i8").view(f"M8[{unit}]")])
    t = np.array([0, 1, -1, 86400, 90061, -90061, 10**9 + 1, 2**62, -(2**63), 3661], "i8").view(f"m8[{unit}]")
    s = np.zeros(4, [("d", a.dtype), ("t", t.dtype)])
    s["d"], s["t"] = a[:4], t[:4]
    for v in (a, t, s):
        tofile(v)
        for format in ("", "%s", "%r", "%d", "%5s|", "%f"):
            tofile(v, ", ", format)
tofile(np.array([1, "NaT"], "m8"), " ")
tofile(np.array(["NaT"], "M8"), " ")
for v in layouts(np.array(DATES, "M8[s]")):
    tofile(v)
    tofile(v, " ", needs="plain" if v.dtype.isnative else "swapped dates")

for dtype in (StringDType(), StringDType(na_object=np.nan), StringDType(na_object=None), StringDType(na_object="n/a")):
    a = np.array(["a", "it's", "x" * 40, "b"], dtype)
    if hasattr(dtype, "na_object"):
        a[3] = dtype.na_object
    tofile(a)
    for format in ("", "%s", "%r", "%.2s"):
        tofile(a, " ", format)
for a in (
    np.array([1, 2.5, "a", None, (1, 2), b"x", 10**30], "O"),
    np.array([(1, "b")], [("a", "i4"), ("o", "O")]),
):
    tofile(a, needs="objects")
    for format in ("", "%s", "%r", "%5s"):
        tofile(a, " ", format, needs="objects")
SUBARRAYS = [golden.STRUCTURED[1], d([("a", "i4", (2, 2)), ("b", "f8", (0,))]), d([("a", "f8", (3,))])]
for dtype in SUBARRAYS:
    a = np.zeros(3, dtype)
    tofile(a)
    tofile(a, " ", needs="arrays")
    tofile(a, " ", "%s", needs="arrays")
g.save()
