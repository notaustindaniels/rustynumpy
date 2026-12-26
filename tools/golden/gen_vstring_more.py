"""More golden cases for StringDType, after NumPy's own tests of it.

Writes vstring_calls (extreme arguments, shared memory, `signature=`), vstring_values
(random conversions, arrays of many texts and texts with NULs) and vstring_calls_late."""

import itertools

from golden import *  # must come before numpy
import numpy as np
from numpy._core import umath as um
from vstring_ufuncs import Ufuncs

T = StringDType
nan = np.nan
NAN, NONE, TEXT, PLAIN, STRICT = T(na_object=nan), T(na_object=None), T(na_object="__nan__"), T(), T(coerce=False)
DTYPES = [PLAIN, NAN, NONE, TEXT, STRICT]
MIN, MAX = np.iinfo(np.int64).min, np.iinfo(np.int64).max
TEXTS = ["hello" * 10, "Ae\u00a2\u2603\u20ac \U0001f60a" * 20, "entry\nwith\nnewlines", "entry\twith\ttabs", "S\u00edE\u00ef", "\0", "x\0y\0"]

late = Golden("core", "vstring_calls_late", duplicates="skip")
g = Ufuncs(late, "core", "vstring_calls", duplicates="skip")

EXTREMES = [MIN, MIN + 1, -(2**32), -3, -1, 0, 1, 2, 2**32, MAX - 1, MAX]
x = np.array(["", "hello", "\u00e9\u4e2da\U0001d11eb", "ab" * 9], PLAIN)
for start, stop, step in itertools.product(EXTREMES, EXTREMES, [MIN, MIN + 1, -3, -1, 1, 2, MAX]):
    if start in (MIN, -3, 1, MAX) or stop in (MIN, -1, 2, MAX):
        g.case("_slice", um._slice, x, start, stop, step)
for name in ["_center", "_ljust", "_rjust"]:
    f = getattr(um, name)
    for width in [MAX, MAX - 1, MAX // 2, MIN, MIN + 1]:
        for fill in ["*", "\u00e9", "\U0001d11e"]:
            for text in ["", "ab", "\u00e9", "x" * 20]:
                if width > 0 or text:
                    g.case(name, f, np.array([text], PLAIN), width, np.array(fill, PLAIN))
    for a in (["ab", "", "x" * 300], ["-", "\u00e9", "*"]):
        for width in [3, 20, 301]:
            # The output is one of the inputs.
            a, fill = np.array(a, NAN), np.array(["*", "\u00e9", "\U0001d11e"], NAN)
            g.case(name, f, a, width, fill, out=a, mutates=(0, "out"))
            a, fill = np.array(a, NAN), np.array(["*", "\u00e9", "\U0001d11e"], NAN)
            g.case(name, f, a, width, fill, out=fill, mutates=(2, "out"))
    # Only one character may be used to fill, however long its text.
    g.case(name, f, np.array(["ab"], PLAIN), 5, np.array("y" * 300, PLAIN))
for width in [MAX, MAX - 1, MIN, MIN + 1, 300]:
    for text in ["", "ab", "-ab", "\u00e9", "+"]:
        g.case("_zfill", um._zfill, np.array([text], PLAIN), width)
for width in [0, 1, 5, 15, 16, 300]:
    a = np.array(["", "+1", "-", "x" * 20, "\u00e9"], NAN)
    g.case("_zfill", um._zfill, a, width, out=a, mutates=(0, "out"))
    a = np.array(["", "\t1", "\t", "x\t" * 20, "\u00e9"], NAN)
    g.case("_expandtabs", um._expandtabs, a, width, out=a, mutates=(0, "out"))
for size in [MIN, MAX, 2**62]:
    for text in ["", "ab", "\t", "a\tb", "\n\t"]:
        if size != MAX or "\t" not in text:
            g.case("_expandtabs", um._expandtabs, np.array([text], PLAIN), size)
for count in [MIN, -2, -1, 0, MAX]:
    g.case("_replace", um._replace, np.array(["aaa", "", "b"], PLAIN), np.array("a", PLAIN), np.array("X", PLAIN), count)
    g.case("_replace", um._replace, np.array(["aaa", "", "b"], PLAIN), np.array("", PLAIN), np.array("X", PLAIN), count)
    g.case("multiply", np.multiply, np.array(["", ""], PLAIN), count)
for factor in [0, 1, 2**63, 2**64 - 1]:
    for text in ["", "ab"]:
        g.case("multiply", np.multiply, np.array([text], PLAIN), np.uint64(factor))
for name in ["find", "rfind", "count", "startswith", "endswith", "index", "rindex"]:
    for start, end in itertools.product([MIN, -2, 0, 2, MAX], repeat=2):
        a = np.array(["aXbX", "\u00e9X\u00e9", ""], PLAIN)
        for needle in ["X", "", "\u00e9"]:
            g.case(name, getattr(um, name), a, np.array(needle, PLAIN), start, end)

SEPARATORS = [("a\0b", "\0"), ("aXXb", "X"), ("x" * 40 + "-" + "\u00e9" * 40, "-"), ("--", "--"), ("-\u00e9-", "\u00e9"), ("abc", "abcd")]
for name in ["_partition", "_rpartition"]:
    a, b = (np.array(t, PLAIN) for t in zip(*SEPARATORS))
    g.case(name, getattr(um, name), a, b)

# Three operands with different instances.
for one, two, three in itertools.product([PLAIN, NAN, NONE, STRICT], repeat=3):
    a, b, c = np.array(["aXb", "X"], one), np.array("X", two), np.array("-", three)
    g.case("_replace", um._replace, a, b, c, -1)
for one, two in itertools.product([*DTYPES, T(na_object="Mm"), T(na_object="Mm", coerce=False)], repeat=2):
    a, b = np.array(["Mm", "n"], one), np.array(["Mm", getattr(two, "na_object", "q")], two)
    if isinstance(getattr(two, "na_object", ""), str) and two.coerce:
        for name in ["_partition", "_rpartition", "_strip_chars"]:
            g.case(name, getattr(um, name), a, b)
        for name in ["_center", "_ljust"]:
            g.case(name, getattr(um, name), a, 4, np.array(["M", "q"], two))
        for name in ["find", "count", "startswith"]:
            g.case(name, getattr(um, name), a, b, 0, MAX)

CODES = {"T": T, "U": np.dtypes.StrDType, "S": np.dtypes.BytesDType, "l": np.dtypes.Int64DType, "?": np.dtypes.BoolDType, "-": None}


def signed(name, signature, *args, casting="same_kind"):
    """Call with a class of dtype, or none, for every operand; or with `dtype=`."""
    if signature.startswith("dtype="):
        return getattr(um, name)(*args, dtype=CODES[signature[-1]], casting=casting)
    return getattr(um, name)(*args, signature=tuple(CODES[c] for c in signature), casting=casting)


a = np.array(["a", "b"], PLAIN)
u = np.array(["ab", "c"])
s = np.array([b"ab", b"c"])
for casting in ["same_kind", "unsafe", "safe"]:
    for x, y in [(a, "add"), (a, a), (u, u), (u, "x"), ("a", "b"), (s, s), (a, u), (u, a), (a, s), (s, u), (np.array(["x"], NAN), a), ("3", 6), (a, 6)]:
        for signature in ["dtype=T", "dtype=U", "T--", "-T-", "--T", "TTT", "TT-", "UU-", "-U-", "UUT", "TUT", "UTT", "TT?", "SS-"]:
            for name in ["add", "maximum", "equal"]:
                if (name == "equal") == (signature[-1] in "?-"):
                    foreign = set("SU") & set(signature) or x is u and y is u
                    h, op = (late, "strings signature") if foreign else (g, "signature")
                    h.case(op, signed, name, signature, x, y, casting=casting)
    for x, y in [(a, 2), (2, a), (a, np.int8(2)), (np.uint8(2), a), (a, 2.0), (u, 2), (a, a), (a, True)]:
        for signature in ["dtype=T", "T--", "-T-", "--T", "Tl-", "lT-", "TlT", "TTT", "ll-"]:
            g.case("signature", signed, "multiply", signature, x, y, casting=casting)
g.save()


g = Ufuncs(late, "core", "vstring_values", duplicates="skip")
rng = g.rng


def astype(a, dtype):
    return a.astype(dtype)


# Random numbers there and back.
for code in "?bBhHiIlLqQefdFD":
    dtype = np.dtype(code)
    for i in range(25):
        if code == "?":
            a = rng.integers(0, 2, 20).astype("?")
        elif i % 2:
            a = np.frombuffer(rng.bytes(20 * dtype.itemsize), dtype)
        else:
            a = (rng.integers(-(10**6), 10**6, 20) / 10.0 ** rng.integers(0, 7, 20)).astype(dtype)
        if i % 5 == 0 and code != "?":
            a = a.astype(dtype.newbyteorder())
        with np.errstate(all="ignore"):
            texts = a.astype([PLAIN, NAN][i % 2])
        g.case("astype", astype, a, [PLAIN, NAN][i % 2])
        g.case("astype", astype, texts, a.dtype)
for unit in ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as", "3D", "25s"]:
    for kind in "Mm":
        for _ in range(6):
            a = rng.integers(-(10**12), 10**12, 12) if unit not in "YMWD3Dhm" or kind == "m" else rng.integers(-(10**5), 10**5, 12)
            a = a.astype(f"{kind}8[{unit}]")
            a[rng.integers(0, 12)] = "NaT"
            dt = [PLAIN, NAN, NONE][rng.integers(0, 3)]
            g.case("astype", astype, a, dt)
            g.case("astype", astype, a.astype(dt), a.dtype)
# Mutated texts of numbers.
PIECES = list("0123456789") + list("+-.eEjJ_ ()xinfan") + ["\0", "\u0663", "\u2003", "nan", "inf", "1e", "00"]
for code in "blBQefdFDMm?":
    for _ in range(90):
        words = "".join(rng.choice(PIECES, int(rng.integers(1, 6)), p=None))
        g.case("astype", astype, np.array([words], PLAIN), np.dtype({"M": "M8[s]", "m": "m8[s]"}.get(code, code)))
# Fixed width, there and back.
for dt in DTYPES:
    a = np.array(TEXTS, dt)
    for to in ["U1", "U20", ">U20", "U200", "S20", "V20", "U"]:
        g.case("astype", astype, a, np.dtype(to))
        try:
            fixed = a.astype(to)
        except Exception:
            continue
        g.case("astype", astype, fixed, dt)
        g.case("equal", np.equal, a, fixed) if to[0] in "U>" else None
    many = np.array([("t%d " % i) * (i % 40) for i in range(400)], dt)
    g.case("astype", astype, many, np.dtype("U"))
    g.case("astype", astype, many, np.dtype("S80"))
    g.case("astype", astype, many.astype("S200"), dt)
    for name in ["add", "maximum", "less", "equal"]:
        g.case(name, getattr(np, name), many, many[::-1])
    for name in ["str_len", "_strip_whitespace", "isalnum"]:
        g.case(name, getattr(um, name), many)
    g.case("copyto", np.copyto, many[5:300], many[:295].copy(), mutates=(0,))
    a = np.array(["hello", "abcdefghijklmnopqestuvwxyz", "hello" * 200], dt)
    for _ in range(4):
        # Every kind of text grows.
        g.case("add", np.add, a, a)
        a = a + a
    zeros, sizes = "0" * 256, [256, 256, 256, 255, 256, 255, 256, 256, 255]
    src = np.array(["0" * n for n in sizes], dt)
    dst = np.array(["0" * n for n in [255, 256, 256, 255, 256, 255]] + [""] * 5, dt)
    g.case("copyto", np.copyto, dst[1:10], src, mutates=0)
    for value in ["", "abc", "x" * 25, "x" * 26, "y" * 300] + ([dt.na_object] if hasattr(dt, "na_object") else []):
        # Texts of any length replace texts of any length.
        g.case("copyto", np.copyto, np.array(["", "abc", "x" * 26, "y" * 300], dt), np.array(value, dt), mutates=0)
NULS = ["", "\0", "\0\0", "a", "a\0", "a\0b", "a\0\0", "ab", "\0a"]
a, b = (np.array(t, PLAIN) for t in zip(*itertools.product(NULS, NULS)))
for name in ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "maximum", "minimum", "add"]:
    g.case(name, getattr(np, name), a, b)
for name in ["str_len", "_strip_whitespace", "_rstrip_whitespace", "_lstrip_whitespace"]:
    g.case(name, getattr(um, name), np.array(NULS + ["x\0 \t", " \0", "\0 "], PLAIN))
for name in ["find", "rfind", "count", "endswith", "startswith"]:
    g.case(name, getattr(um, name), np.array(NULS, PLAIN), np.array("\0", PLAIN), 0, MAX)
    g.case(name, getattr(um, name), np.array(NULS, PLAIN), "\0", 0, MAX)
g.save()
late.save()
