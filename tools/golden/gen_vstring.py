"""Golden cases for the loops of string ufuncs with StringDType operands.

Writes vstring_ufuncs, vstring_mixed, vstring_late, vstring_methods and vstring_random."""

import itertools

from golden import *  # must come before numpy
import numpy as np
from numpy._core import umath as um
from vstring_ufuncs import Ufuncs

T = StringDType
nan = np.nan
NAN, NONE, TEXT, EMPTY, PLAIN, STRICT = (
    T(na_object=nan),
    T(na_object=None),
    T(na_object="__nan__"),
    T(na_object=""),
    T(),
    T(coerce=False),
)
DTYPES = [PLAIN, NAN, NONE, TEXT, EMPTY, STRICT, T(na_object=nan, coerce=False)]
LONG = "The quick brown fox jumps over the lazy dog. "
WORDS = [
    "", "a", "A", " ", "ab", "Ab c", "  x ", "\t a\nb\r\n", "123", "\u0663\u00b2", "\u00bd", "a1", "\u00e9t\u00e9", "\u00c9T\u00c9",
    "\u4e2d\u6587", "a\u4e2db\U0001d11ec", "a\0b", "a\0", "\0", "Title Case", "Not title", "UPPER 12", "aXbXc", "XXaXX",
    "exactly 15 byte", "exactly 16 bytes", LONG, LONG * 7, "\u01c5", "\u2003pad\u2003", "-12", "+3", "-", "\u00e9" * 8, "\u00e9" * 130, "ab" * 128,
]  # fmt: skip


def missing(dt):
    na = getattr(dt, "na_object", 0)
    return [] if na == 0 and na is not None else [na]


def array(words, dt):
    """An array with a missing value, if the dtype knows them."""
    return np.array(list(words) + missing(dt), dtype=dt)


late = Golden("core", "vstring_late", duplicates="skip")
g = Ufuncs(late, "core", "vstring_ufuncs", duplicates="skip")

UNARY = """str_len isalpha isdecimal isdigit isnumeric isalnum isspace islower isupper istitle isnan
_lstrip_whitespace _rstrip_whitespace _strip_whitespace""".split()
for name in UNARY:
    f = getattr(um, name)
    for dt in DTYPES:
        g.case(name, f, array(WORDS, dt))
    g.case(name, f, np.array([], dtype=PLAIN))
    # Without the missing value, which some functions do not take.
    for dt in DTYPES[1:5]:
        g.case(name, f, np.array(["ab ", " A", "12"], dtype=dt))

COMPARISONS = "equal not_equal less less_equal greater greater_equal".split()
FEW = ["", "a", "ab", "b", "\u00e9", "a\0", LONG, "__nan__"]


def pairs(xs, a, b):
    """All pairs, missing values included."""
    xs, ys = xs + missing(a), xs + missing(b)
    both = list(itertools.product(xs, ys))
    return np.array([x for x, _ in both], dtype=a), np.array([y for _, y in both], dtype=b)


for name in COMPARISONS + ["maximum", "minimum", "add"]:
    f = getattr(np, name)
    for dt in DTYPES:
        g.case(name, f, *pairs(FEW, dt, dt))
    for a, b in itertools.permutations(DTYPES, 2):
        g.case(name, f, *pairs(["", "a", "b"], a, b))
        g.case(name, f, np.array(["a", "b"], dtype=a), np.array(["ab", "b"], dtype=b))
    for a in DTYPES[1:5]:
        # Each kind of missing value on one side only.
        g.case(name, f, np.array(missing(a), dtype=a), np.array(["x"], dtype=a))
        g.case(name, f, np.array(["x"], dtype=a), np.array(missing(a), dtype=a))

for dt in DTYPES:
    x = array(["", "ab", "\u00e9", "0123456789abcdef"], dt)
    for code in "bBhHiIlLqQ?":
        g.case("multiply", np.multiply, x, np.ones(1, code) * True)
    for n in [-1, 0, 1, 2, 7, 20, np.int8(3), 2.0, np.uint64(2)]:
        g.case("multiply", np.multiply, x, n)
        g.case("multiply", np.multiply, n, x)
    g.case("multiply", np.multiply, x[:3], np.array([1, -2, 3]))
    g.case("multiply", np.multiply, np.array([["a"], ["bc"]], dtype=dt), np.arange(4))
big = np.array(["ab", "c"], dtype=PLAIN)
for n in [2**62, 2**63 - 1, 2**40]:
    g.case("multiply", np.multiply, big, n)
g.case("multiply", np.multiply, big, np.uint64(2**63))
g.case("multiply", np.multiply, big, 2**64)
g.case("multiply", np.multiply, big, big)
g.case("multiply", np.multiply, big, None)

SEARCH = ["aXbXc", "", "abcabcabc", "\u00e9a\u00e9a", "a\0b\0", LONG, "a\u4e2db\U0001d11ec", "xaax"]
NEEDLES = ["", "X", "abc", "\u00e9a", "\0", "lazy", "\U0001d11e", "aa", "zz"]
END = np.iinfo(np.int64).max
RANGES = [(0, END), (1, END), (0, 2), (2, 1), (-3, -1), (-100, 100), (100, 200), (3, 3), (0, -1)]
for name in ["find", "rfind", "index", "rindex", "count", "startswith", "endswith"]:
    f = getattr(um, name)
    for dt in DTYPES:
        for start, end in RANGES[:5]:
            g.case(name, f, array(["aXbXc", "X"], dt), "X", start, end)
        for needle in ["X", "a", ""]:
            g.case(name, f, array(["aXbXc", "", "X"], dt), np.array(needle, dtype=dt), 0, END)
            g.case(name, f, np.array(["aXbXa"], dtype=dt), np.array(needle, dtype=dt), 0, END)
        for na in missing(dt):
            g.case(name, f, np.array(["a", "nan"], dtype=dt), np.array(na, dtype=dt), 0, END)
            g.case(name, f, np.array([na, "a"], dtype=dt), np.array([na, na], dtype=dt), 0, END)
    for start, end in RANGES:
        for needle in NEEDLES:
            g.case(name, f, np.array(SEARCH, dtype=PLAIN), np.array(needle, dtype=PLAIN), start, end)
    g.case(name, f, np.array(SEARCH[:5], dtype=PLAIN), np.array(["a"] * 5, dtype=PLAIN), np.arange(-2, 3), np.arange(5, 0, -1))
    g.case(name, f, np.array(SEARCH[:2], dtype=PLAIN), "a", np.uint8(1), np.int16(4))
    g.case(name, f, np.array(["a"], dtype=NAN), np.array(["a"], dtype=NONE), 0, END)
    g.case(name, f, np.array(["a"], dtype=NAN), np.array(["a"], dtype=PLAIN), 0, END)
    g.case(name, f, np.array(["a"], dtype=PLAIN), np.array(["a"], dtype=PLAIN), 0.0, END)
    g.case(name, f, np.array(["a"], dtype=PLAIN), 1, 0, END)

STRIPPED = ["", "aXb", "aabXbaa", "\u00e9xx\u00e9", "\u00e9\u4e2d", " a ", "aaaa", LONG, "\0a\0", "\U0001d11ex\U0001d11e"]
CHARS = ["", "a", "ab", "\u00e9", "\u4e2d\u00e9", " ", "\0", "Te. ", "\U0001d11e"]
for name in ["_lstrip_chars", "_rstrip_chars", "_strip_chars"]:
    f = getattr(um, name)
    for dt in DTYPES:
        for chars in CHARS if dt is PLAIN else ["a", ""]:
            g.case(name, f, array(STRIPPED, dt), np.array(chars, dtype=dt))
            g.case(name, f, np.array(STRIPPED, dtype=dt), np.array(chars, dtype=dt))
        for na in missing(dt):
            g.case(name, f, np.array(["a", "nan", ""], dtype=dt), np.array(na, dtype=dt))
            g.case(name, f, np.array([na, "a"], dtype=dt), np.array([na, na], dtype=dt))
    g.case(name, f, np.array(["axa"], dtype=NAN), np.array(["a"], dtype=NONE))
    g.case(name, f, np.array(["axa"], dtype=NAN), np.array(["a"], dtype=PLAIN))

for dt in DTYPES:
    x = array(["aXbXc", "XX", "", "abc", "X" * 20], dt)
    for old, new, count in [("X", "yy", -1), ("X", "", -1), ("", "-", -1), ("X", "\u00e9", 1), ("b", LONG, 5), ("X", "yy", 0)]:
        old, new = np.array(old, dtype=dt), np.array(new, dtype=dt)
        for a in (x, x[:5]):
            g.case("_replace", um._replace, a, old, new, count)
    for na in missing(dt):
        y, na = np.array(["aXb", "nan"], dtype=dt), np.array(na, dtype=dt)
        g.case("_replace", um._replace, y, na, y[:1].copy(), -1)
        g.case("_replace", um._replace, y, y[:1].copy(), na, -1)
        g.case("_replace", um._replace, na, y[:1].copy(), y[:1].copy(), -1)
        g.case("_replace", um._replace, na, na, na, -1)
for old, new in itertools.product(["", "a", "\u00e9", "bc", "\0"], ["", "\u4e2d", "a", "xyz" * 90]):
    x = np.array(["", "a", "aabcbc", "\u00e9a\u00e9\u4e2d", "a\0\0b"], dtype=PLAIN)
    for count in [-1, 0, 1, 2, END]:
        g.case("_replace", um._replace, x, np.array(old, dtype=PLAIN), np.array(new, dtype=PLAIN), count)
g.case("_replace", um._replace, np.array(["a"], dtype=NAN), np.array("a", dtype=NONE), np.array("b", dtype=NAN), -1)
g.case("_replace", um._replace, np.array(["a"], dtype=PLAIN), "a", "b", 1.0)

for name in ["_expandtabs"]:
    for dt in DTYPES:
        x = array(["a\tb", "\t", "ab\n\tc\r\td", "no tabs", "", "\u00e9\t\u4e2d\t", "\t" * 9], dt)
        for size in [0, 1, 4, 8, -1, 100, np.int8(3), np.uint64(8)]:
            g.case(name, um._expandtabs, x, size)
            g.case(name, um._expandtabs, x[:7], size)
    g.case(name, um._expandtabs, np.array(["\t\t"], dtype=PLAIN), 2**62)
    g.case(name, um._expandtabs, np.array(["\t"], dtype=PLAIN), 1.5)
    g.case("_expandtabs_length", um._expandtabs_length, np.array(["\t"], dtype=PLAIN), 1)

for name in ["_center", "_ljust", "_rjust"]:
    f = getattr(um, name)
    for dt in DTYPES:
        x = array(["ab", "abc", "", "\u00e9\u4e2d", "0123456789"], dt)
        for width in [0, 3, 4, 5, 17, -4]:
            for fill in [" ", "*", "\u4e2d"]:
                for a in (x, x[:5]):
                    g.case(name, f, a, width, np.array(fill, dtype=dt))
        for fill in ["", "ab", "\0", "\u00e9\u00e9"]:
            g.case(name, f, x[:5], 5, np.array(fill, dtype=dt))
        for na in missing(dt):
            g.case(name, f, x, 5, np.array(na, dtype=dt))
        g.case(name, f, x[:5], np.arange(5), "-")
    g.case(name, f, np.array(["a"], dtype=NAN), 3, np.array("a", dtype=NONE))
    g.case(name, f, np.array(["a"], dtype=PLAIN), np.uint8(3), np.array("a", dtype=PLAIN))
    g.case(name, f, np.array(["a"], dtype=PLAIN), 2.5, np.array("a", dtype=PLAIN))
    g.case(name, f, np.array(["a"], dtype=PLAIN), 2**62, np.array("\u4e2d", dtype=PLAIN))

for dt in DTYPES:
    x = array(["12", "-12", "+1", "", "-", "a\u00e9", "123456", "--1", "+", "\u00e9"], dt)
    for width in [0, 1, 3, 6, 20, -1, np.int8(4)]:
        g.case("_zfill", um._zfill, x, width)
        g.case("_zfill", um._zfill, x[:10], width)
g.case("_zfill", um._zfill, np.array(["1"], dtype=PLAIN), 2**63 - 1)

for name in ["_partition", "_rpartition"]:
    f = getattr(um, name)
    for dt in DTYPES:
        x = array(["aXbXc", "X", "abc", "", "XX", "\u00e9X\u4e2d", LONG], dt)
        for sep in ["X", "bXc", "zz", "\u4e2d", "q"]:
            g.case(name, f, x, np.array(sep, dtype=dt))
            g.case(name, f, x[:7], np.array(sep, dtype=dt))
        g.case(name, f, x[:3], np.array("", dtype=dt))
        for na in missing(dt):
            g.case(name, f, x[:3], np.array(na, dtype=dt))
    g.case(name, f, np.array(["a"], dtype=NAN), np.array("a", dtype=NONE))
    g.case(name, f, np.array(["aXb"], dtype=NAN), np.array("X", dtype=PLAIN))
    g.case(name, f, np.array(["aXb"], dtype=PLAIN), "X")

for dt in DTYPES:
    x = array(["hello", "", "\u00e9\u4e2da\U0001d11eb", "0123456789" * 3], dt)
    for a in (x, x[:4]):
        for start, stop, step in [
            (0, 3, 1), (1, END, 2), (4, 0, -1), (-3, -1, 1), (END, -END, -1), (2, 2, 1), (0, 40, 7), (3, 1, 1), (-1, -5, -2), (0, 5, 0),
        ]:  # fmt: skip
            g.case("_slice", um._slice, a, start, stop, step)
x = np.array(["hello", "\u00e9\u4e2da\U0001d11eb"], dtype=PLAIN)
for start, stop, step in itertools.product([-7, -2, 0, 1, 4, 9], [-6, -1, 0, 3, 5, 8], [-3, -1, 1, 2]):
    g.case("_slice", um._slice, x, start, stop, step)
g.case("_slice", um._slice, x, np.array([0, 1]), np.array([2, 4]), np.array([1, 0]))
g.case("_slice", um._slice, x, np.array([0, 1]), np.array([[2, 4], [1, 3], [5, 5]]), np.array([1, -1]))
g.case("_slice", um._slice, x, np.array([0.0, 1]), 2, 1)
g.case("_slice", um._slice, x, np.array([0, 1], np.int8), np.uint16(2), 1)
g.case("_slice", um._slice, x, np.array([0, 1], np.uint64), 2, 1)
# Functions that have no loops for StringDType.
for name in ["subtract", "logical_and", "negative", "isfinite", "absolute", "matmul", "less"]:
    f = getattr(np, name)
    g.case(name, f, *([x] * f.nin))
g.save()


g = Ufuncs(late, "core", "vstring_mixed", duplicates="skip")
# Fixed width strings and Python texts.
for dt in DTYPES[:5]:
    x = array(["a", "b", "\u00e9", LONG], dt)
    n = len(x)
    others = [
        np.array(["a", "c", "\u00e9", "", "nan"][:n]),
        np.array(["a", "c", "\u00e9", "", "nan"][:n], dtype=">U4"),
        np.array([b"a", b"c", b"\xc3\xa9", b"", b"nan"][:n]),
        np.array("b"),
        "b",
        "\u00e9",
        LONG,
        np.str_("a"),
        b"b",
        np.bytes_(b"b"),
        "a\0",
    ]
    for name in COMPARISONS + ["maximum", "minimum", "add"]:
        f = getattr(np, name)
        for y in others:
            g.case(name, f, x, y)
            g.case(name, f, y, x)
        for y in [np.arange(n), 1, 1.5, True, np.float64(1), np.datetime64(1, "D")]:
            g.case(name, f, x, y)
            g.case(name, f, y, x)
    a = np.array(["aXb", " c "], dtype=dt)
    for sep in [np.array(["X", "c"]), "X", np.array(b"X"), np.array(["X"], ">U1")]:
        for name in ["find", "rfind", "index", "rindex", "count", "startswith", "endswith"]:
            f = getattr(um, name)
            g.case(name, f, a, sep, 0, END)
            g.case(name, f, np.array(["aXb", " c "]), np.array(["X", "c"], dtype=dt), 0, END)
        for name in ["_lstrip_chars", "_rstrip_chars", "_strip_chars", "_partition", "_rpartition"]:
            f = getattr(um, name)
            g.case(name, f, a, sep)
            g.case(name, f, np.array(["aXb", " c "]), np.array(["X", "c"], dtype=dt))
        g.case("_replace", um._replace, a, sep, "yy", -1)
        g.case("_replace", um._replace, a, "X", sep, -1)
        g.case("_replace", um._replace, np.array(["aXb"]), np.array("X", dtype=dt), "z", -1)
        # `bytes` are found by a rule that belongs to the other strings.
        h, prefix = (late, "strings ") if np.asarray(sep).dtype.kind == "S" else (g, "")
        h.case(prefix + "_center", um._center, a, 7, sep)
        g.case("_ljust", um._ljust, np.array(["ab"]), 5, np.array("-", dtype=dt))

# Outputs, masks, signatures and casts of the arguments.
a = np.array(["b", "a", "ccc"], dtype=NAN)
for out in [
    np.array(["x"] * 3, dtype=NAN),
    np.array(["x"] * 3, dtype=PLAIN),
    np.array(["x"] * 3, dtype=NONE),
    np.array(["xyz"] * 3),
    np.array([b"xyz"] * 3),
    np.zeros(3),
    np.zeros(3, object),
]:
    h, prefix = (late, "objects ") if out.dtype == object else (g, "")
    for name in ["add", "maximum"]:
        for casting in ["same_kind", "no", "unsafe", "safe"]:
            f = getattr(np, name)
            h.case(prefix + name, f, a, "b", out=out, casting=casting, mutates="out")
    h.case(prefix + "equal", np.equal, a, "b", out=out, mutates="out")
    h.case(prefix + "_strip_whitespace", um._strip_whitespace, a, out=out, mutates="out")
out = np.array(["x"] * 3, dtype=NAN)
mask = np.array([True, False, True])
g.case("add", np.add, a, a, out=out, where=mask, mutates="out")
g.case("maximum", np.maximum, a, a[::-1], out=out, where=mask, mutates="out")
g.case("add", np.add, a, np.array(["1", nan, "3"], dtype=NAN), out=out[::-1], mutates="out")
for strings in [["a", "b", nan], [LONG, "", "b"]]:
    # In place.
    x = np.array(strings, dtype=NAN)
    g.case("add", np.add, x, "!", out=x, mutates=(0, "out"))
    g.case("add", np.add, x, x, out=x, mutates=(0, 1, "out"))
    g.case("add", np.add, x[:2], x[1:], out=x[1:], mutates=(0, 1, "out"))
    g.case("add", np.add, x[1:], x[:2], out=x[:2], mutates=(0, 1, "out"))
    g.case("multiply", np.multiply, x, 3, out=x, mutates=(0, "out"))
    g.case("maximum", np.maximum, x, x[::-1], out=x, mutates=(0, 1, "out"))
    g.case("_strip_whitespace", um._strip_whitespace, x, out=x, mutates=(0, "out"))
    g.case("_center", um._center, x, 5, "*", out=x, mutates=(0, "out"))
    g.case("_replace", um._replace, x, "b", x[::-1], 5, out=x, mutates=(0, 2, "out"))
    g.case("_slice", um._slice, x, 1, 3, 1, out=x, mutates=(0, "out"))
# Errors in the middle of the loop: the results before them stay.
x = np.array(["a", "b", None, "d"], dtype=NONE)
out = np.array(["x"] * 4, dtype=NONE)
g.case("add", np.add, x, "!", out=out, mutates="out")
g.case("_strip_whitespace", um._strip_whitespace, x, out=out, mutates="out")
g.case("_zfill", um._zfill, x, 3, out=out, mutates="out")
g.case("_slice", um._slice, x, 0, 1, 1, out=out, mutates="out")
g.case("add", np.add, x, "!", out=x, mutates=(0, "out"))
lengths = np.arange(4)
g.case("str_len", um.str_len, x, out=lengths, mutates="out")
g.case("find", um.find, x, "a", 0, 5, out=lengths, mutates="out")
for dt in [PLAIN, NAN, "U3", "S3", "f8", "O"]:
    for name in ["add", "equal", "maximum"]:
        h, prefix = (late, "objects ") if dt == "O" else (g, "")
        h.case(prefix + name, getattr(np, name), np.array(["a", "b"], dtype=PLAIN), "b", dtype=np.dtype(dt))
g.save()


g = Golden("core", "vstring_methods", duplicates="skip")
for dt in DTYPES[:5]:
    x = np.array([["b", "a", "\u00e9"], ["", LONG, "zz"]], dtype=dt)
    with_na = np.array([["b", "a", "c"], missing(dt) * 2 + ["d"]], dtype=dt) if missing(dt) else x[::-1]
    for a in (x, with_na, x[:, :1], x[:0], x[:, :0], np.array("a", dtype=dt), x[0]):
        for name in ["add", "maximum", "minimum"]:
            f = getattr(np, name)
            for axis in [0, 1, -1, None, (0, 1)]:
                g.case(name + ".reduce", f.reduce, a, axis=axis)
            g.case(name + ".reduce", f.reduce, a, axis=0, keepdims=True)
            g.case(name + ".reduce", f.reduce, a, axis=0, initial="q")
            g.case(name + ".reduce", f.reduce, a, axis=0, initial=None)
            for axis in [0, 1]:
                g.case(name + ".accumulate", f.accumulate, a, axis=axis)
                g.case(name + ".reduceat", f.reduceat, a, np.array([0, 1, 0]), axis=axis)
        g.case("equal.reduce", np.equal.reduce, a, axis=0)
        g.case("logical_or.reduce", np.logical_or.reduce, a, axis=0)
    for name in ["add", "maximum", "equal"]:
        f = getattr(np, name)
        g.case(name + ".outer", f.outer, x, np.array(["a", "b"], dtype=dt))
        g.case(name + ".outer", f.outer, with_na, "b")
    out = np.array(["x"] * 3, dtype=dt)
    for name in ["add", "maximum"]:
        f = getattr(np, name)
        g.case(name + ".reduce", f.reduce, x, axis=0, out=out, mutates="out")
        g.case(name + ".accumulate", f.accumulate, x[0], axis=0, out=out, mutates="out")
        g.case(name + ".reduce", f.reduce, x, axis=0, out=np.array(["xyz"] * 3), mutates="out")
        g.case(name + ".reduce", f.reduce, x, axis=0, dtype=np.dtype("U3"))
        g.case(name + ".reduce", f.reduce, x, axis=0, dtype=NAN)
        g.case(name + ".reduce", f.reduce, x, axis=0, initial="0", where=np.array([True, False, True]))
        g.case(name + ".reduce", f.reduce, x, axis=0, where=np.array([True, False, True]))
    many = np.array([f"{i * 37 % 101}-" for i in range(300)], dtype=dt)
    for size in ("", " small buffer"):
        for name in ["add", "maximum", "minimum"]:
            f = getattr(np, name)
            old = np.getbufsize()
            np.setbufsize(16 if size else 8192)
            g.case(name + ".reduce" + size, f.reduce, many, axis=0)
            g.case(name + ".reduce" + size, f.reduce, many.reshape(3, 100), axis=0)
            g.case(name + ".reduce" + size, f.reduce, many.astype("U5"), axis=0, dtype=dt)
            np.setbufsize(old)
g.save()


g = Ufuncs(late, "core", "vstring_random", duplicates="skip")
rng = g.rng
ALPHABET = list("aabbAB 01-+\t\nX") + ["\u00e9", "\u4e2d", "\U0001d11e", "\0", "\u00df", "\u0130", "\u2003"]


def text(most=20):
    n = int(rng.integers(0, 4) if rng.random() < 0.5 else rng.integers(0, most))
    return "".join(rng.choice(ALPHABET, n))


def texts(dt, shape):
    n = int(np.prod(shape))
    x = [text() for _ in range(n)]
    if missing(dt):
        x = [missing(dt)[0] if rng.random() < 0.1 else t for t in x]
    a = np.empty(n, dt)
    for i, t in enumerate(x):
        a[i] = t
    a = a.reshape(shape)
    return a[::-1] if rng.random() < 0.3 else a


def integers(shape):
    return rng.integers(-6, 12, shape)


KINDS = {
    "add": "TT", "maximum": "TT", "minimum": "TT", "equal": "TT", "less": "TT", "greater_equal": "TT", "multiply": "Ti", "str_len": "T",
    "isalpha": "T", "isdigit": "T", "isdecimal": "T", "isnumeric": "T", "isalnum": "T", "isspace": "T", "islower": "T", "isupper": "T", "istitle": "T",
    "find": "Tsii", "rfind": "Tsii", "count": "Tsii", "index": "Tsii", "rindex": "Tsii", "startswith": "Tsii", "endswith": "Tsii",
    "_strip_whitespace": "T", "_lstrip_whitespace": "T", "_rstrip_whitespace": "T", "_strip_chars": "TT", "_lstrip_chars": "TT", "_rstrip_chars": "TT",
    "_replace": "TssI", "_expandtabs": "Ti", "_center": "Tic", "_ljust": "Tic", "_rjust": "Tic", "_zfill": "Ti",
    "_partition": "Ts", "_rpartition": "Ts", "_slice": "TiiI",
}  # fmt: skip


def argument(kind, dt, shape, least):
    if kind == "T":
        return texts(dt, shape)
    if kind in "sc":
        a = np.empty(shape, dt)
        for i in np.ndindex(*shape):
            a[i] = "".join(rng.choice(ALPHABET, 1 if kind == "c" else int(rng.integers(least, 3))))
        return a
    a = integers(shape)
    if kind == "I":
        a[a == 0] = 1
    return a


for name, kinds in KINDS.items():
    for _ in range(80):
        least = int("partition" in name or rng.random() < 0.5)
        dt = DTYPES[rng.integers(0, 5)]
        shape = [(6,), (2, 3), (1, 4)][rng.integers(0, 3)]
        args = [argument(k, dt, shape if k == "T" or rng.random() < 0.7 else shape[-1:], least) for k in kinds]
        g.case(name, getattr(um, name), *args)
g.save()
late.save()
