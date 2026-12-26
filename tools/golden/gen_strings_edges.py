"""Golden cases for the arguments of the string ufuncs and of numpy.strings: dtypes that mix, dtypes
that do not, sizes, missing and wrong arguments."""

from golden import *  # must come before numpy
import numpy as np

from string_arrays import *

g = Golden("core", "strings_edges", duplicates="skip")
objects = Golden("core", "strings_edges_objects", duplicates="skip")
times = Golden("core", "strings_edges_times", duplicates="skip")
rng = g.rng
S = np.strings
UMATH = np._core.umath
E = np.array([], "U3")

# --- ufuncs with any dtypes -------------------------------------------------------


def ufunc(name, *args, **kwargs):
    return getattr(UMATH, name)(*args, **kwargs)


def call(name, *args, **kwargs):
    has_time = any(getattr(a, "dtype", E.dtype).char == "m" for a in args)
    (times if has_time else g).case("ufunc", ufunc, name, *args, **kwargs)


ANY = [
    np.array(["ab", "\xe9"]),
    np.array([b"ab", b"c"]),
    np.array(["ab", "c"], ">U4"),
    np.array([1, 2]),
    np.array([1.5, 2]),
    np.array([True, False]),
    np.array([b"ab", b"c"], "V2"),
    np.array([1, 2], "m8[s]"),
]
UNARY = """isalpha isdigit isspace isalnum islower isupper istitle isdecimal isnumeric str_len
_lstrip_whitespace _rstrip_whitespace _strip_whitespace""".split()
for name in UNARY:
    for a in ANY + ["ab", b"ab", 5, ""]:
        call(name, a)
BINARY = "add equal not_equal less less_equal greater greater_equal _lstrip_chars _rstrip_chars _strip_chars"
for name in BINARY.split():
    for i, a in enumerate(ANY):
        for j, b in enumerate(ANY):
            if min(i, j) < 3 and (name[0] in "ae_n" or name == "less"):
                call(name, a, b)
    call(name, ANY[0], "a")
    call(name, b"a", ANY[1])
    call(name, "a", 5)
for a in ANY:
    for b in ANY + [3, 2.5, True, 2**63, "a"]:
        if a.dtype.char in "SU" or getattr(b, "dtype", a.dtype).char in "SU" and a.dtype.char == "l":
            call("multiply", a, b)
for name in "find rfind index rindex count startswith endswith".split():
    for a, b in [(0, 0), (1, 1), (0, 1), (1, 0), (2, 0), (3, 0), (0, 3), (6, 6)]:
        a, b = ANY[a][:1], ANY[b][:1]
        call(name, a, b, 0, 5)
        if name in ("find", "startswith"):
            call(name, a, b, 0.5, 5)
            call(name, a, b, np.array([0], "u8"), 5)
            call(name, a, b, np.array([0], "u4"), np.array([5], ">i2"))
            call(name, a, b, 0, 2**70)
            call(name, a, b, "0", 5)
            call(name, a, b)
            call(name, a, b, True, 2**63 - 1)

# Outputs of all sizes, mostly large enough, and layouts.
OUTS = ["U1", "U3", "U9", ">U9", "S9", "i8", "O"]
for name, args in [
    ("add", (ANY[0], ANY[0])),
    ("_strip_whitespace", (np.array([" ab", "a "]),)),
    ("_strip_chars", (np.array(["ab", "ba"]), "b")),
    ("_replace", (np.array(["ab", "ba"]), "b", "xy", 1)),
    ("_expandtabs", (np.array(["a\t", "\tb"]), 4)),
    ("_center", (np.array(["ab", "b"]), 7, "*")),
    ("_ljust", (np.array(["ab", "b"]), 7, b"*")),
    ("_rjust", (np.array(["ab", "b"]), 7, "*")),
    ("_zfill", (np.array(["ab", "-1"]), 5)),
    ("multiply", (np.array(["ab", "b"]), 3)),
    ("multiply", (3, np.array(["ab", "b"]))),
    ("_slice", (np.array(["abc", "b"]), 1, 3, 1)),
    ("_slice", (np.array(["abc", "b"]), 3, 0, -1)),
]:
    call(name, *args)
    for dtype in OUTS:
        if name in ("add", "multiply", "_replace") and dtype in ("U1", "U3"):
            continue  # NumPy writes behind the end of the output
        if dtype in ("U1", "U3") and name in ("_center", "_ljust", "_rjust", "_zfill", "_expandtabs"):
            continue
        if dtype == "O":
            continue
        for out in layouts(np.zeros(2, dtype), only=["C", "strided", "reversed", "unaligned"]):
            call(name, *args, out=out, mutates="out")
for args in [
    (["a-b", "c"], "-", [1, -1], np.empty(2, "U3"), np.empty(2, "U1"), np.empty(2, "U3")),
    (["a-b", "c"], "-", [1, -1], np.empty(2, "U1"), np.empty(2, "U1"), np.empty(2, "U1")),
    (["a-b", "c"], "-", [1, -1]),
    ([b"a-b", b"c"], b"-", [1, -1], np.empty(2, "S3"), np.empty(2, "S1"), np.empty(2, "S3")),
    ([b"a-b", b"c"], "-", [1, -1], np.empty(2, "S3"), np.empty(2, "S1"), np.empty(2, "S3")),
    (["a-b", "c"], "", [1, -1], np.empty(2, "U3"), np.empty(2, "U1"), np.empty(2, "U3")),
]:
    args = [np.array(a) if isinstance(a, list) else a for a in args]
    for a in args[3:]:
        a[...] = a.dtype.type()
    for name in "_partition_index", "_rpartition_index":
        call(name, *[a.copy() if isinstance(a, np.ndarray) else a for a in args], mutates=(4, 5, 6) if args[3:] else ())
for name in "_partition", "_rpartition":
    call(name, ANY[0], ANY[0])
    call(name, 1, 2)
call("_center", ANY[1], 5, "*", np.zeros(2, "S5"), mutates=4)
call("_center", ANY[0], 5, b"\xe9", np.zeros(2, "U5"), mutates=4)
call("_center", ANY[0], 5, 5, np.zeros(2, "U5"), mutates=4)
call("_center", ANY[0], 5.0, "*", np.zeros(2, "U5"), mutates=4)
call("_center", ANY[0], 5, np.array(["*", ""]), np.zeros(2, "U5"), mutates=4)
call("_center", ANY[0], 5, "**", np.zeros(2, "U5"), mutates=4)
call("add", ANY[0], ANY[0], where=np.array([True, False]), out=np.array(["xyz", "xyz"], "U4"), mutates="out")
call("equal", ANY[0], ANY[0], where=np.array([True, False]), out=np.array([False, False]), mutates="out")


def reduction(name, method, a, **kwargs):
    return getattr(getattr(UMATH, name), method)(a, **kwargs)


for method in "reduce", "accumulate":
    for a in ANY[:3]:
        for name in "add", "multiply", "equal", "maximum":
            g.case("reduction", reduction, name, method, a)
for name in "maximum minimum fmax subtract logical_and logical_not isnan bitwise_and".split():
    for a in ANY[:2]:
        call(name, a) if name in ("logical_not", "isnan") else call(name, a, a)


# --- functions --------------------------------------------------------------------


def f(name, *args, **kwargs):
    huge = name == "expandtabs" and type(args[-1]) is int and args[-1] == 2**70
    (objects if huge else g).case(name, getattr(S, name), *args, **kwargs)


u, s = np.array(["ab", "c d"]), np.array([b"ab", b"c d"])
big = np.array([2, 3], "u8")
for a in u, s, u.astype(">U3"):
    sep = " " if a.dtype.char == "U" else b" "
    other = b" " if a.dtype.char == "U" else " "
    for name in "center ljust rjust zfill".split():
        fills = [()] if name == "zfill" else [(), ("*",), (b"*",)]
        for fill in fills:
            f(name, a, 5, *fill)
        for w in [0, -1, 5.0, big, 2**70, 2**63, 2**62, 2**31, True, "5", np.array([5, 1], "i1"), [4, 6],
                  np.array([1, 2, 3])]:
            f(name, a, w)
    for name in "center ljust rjust".split():
        for fill in ["", "**", b"**", ["*", "+"], ["*", "+", "-"], "\xe9", b"\xe9", 5, None, np.array(["*", ""]),
                     np.array([["*"], ["-"]])]:
            if fill is not None:
                f(name, a, 5, fill)
    for i in [2.5, big, 2**70, 2**63, 2**63 - 1, 2**60, True, "2", [1, 2], [1, 2, 3], -1, np.int8(3)]:
        f("multiply", a, i)
    for tab in [2.5, big, 2**70, 2**62, 0, -3, True, "2", [1, 2], [1, 2, 3], np.int8(3)]:
        f("expandtabs", a, tab)
        f("expandtabs", np.array(["a\tb", "\t"]).astype(a.dtype.char), tab)
    for count in [2.5, big, 2**70, 2**62, 0, -3, True, "2", [1, 0], [1, 2, 3], np.int8(1)]:
        f("replace", a, sep, sep + sep, count)
    for old, new in [("a", "b"), (b"a", b"b"), ("a", b"b"), (np.array("a"), np.array(b"b")), ("", "-"), (b"", b"--"),
                     (sep, ""), ("\xe9", "a"), (1, 2), (["a", "c"], ["x", "yyyy"]), (np.array(["a", "c"]), "z"),
                     (["a", "b", "c"], "x"), (np.array(1), "a")]:
        f("replace", a, old, new)
    for x in [sep, other, sep * 2, "", b"", 1, ["a", "c"], np.array(["a", "b", "c"]), "\xe9", np.array([[sep]])]:
        f("partition", a, x)
        f("rpartition", a, x)
        f("add", a, x)
        f("find", a, x)
        f("startswith", a, x)
        f("count", a, x)
        f("strip", a, x)
        f("equal", a, x)
        f("less", a, x)
    for start, stop in [(0, None), (None, None), (2.5, None), (0, 2.5), (big, None), (0, big), ("0", None), (2**70, 1),
                        (0, 2**64), ([0, 1], None), ([0, 1], [[2], [3]]), ([0, 1, 2], 5), (-2, -1), (True, 5)]:
        if start is not None:
            f("find", a, a[:1], start, stop)
            f("index", a, a[:1], start, stop)
            f("endswith", a, a[:1], start, stop)
        f("slice", a, start, stop)
    for args in [(1,), (None,), (0, 5, 0), (0, 5, None), (None, None, -1), (5, None, -1), (None, None, big), (1, 2, 2.5),
                 (None, None, [1, -1]), (None, None, [1, 0]), ([1, 2],), (None, -1, [[1], [-2]]), (0, 5, 2**70),
                 (-(2**63), 2**63 - 1, 2**63 - 1), (2**63 - 1, -(2**63), -(2**63)), (big,)]:
        f("slice", a, *args)
    for name in "zfill center ljust rjust multiply expandtabs".split():
        f(name, a[:0], 5)
        f(name, a[0], 5)
        f(name, np.zeros((2, 0), a.dtype), np.zeros((2, 1), int))
        f(name, np.zeros(2, a.dtype.char + "0"), 5)
    f("replace", a[:0], "a", "b")
    f("partition", a[:0], sep)
    f("partition", a[0], sep)
    f("rpartition", a[0], sep)
    f("slice", a[:0], 1)
    f("add", a[:0], a[:0])
    f("find", a[:0], sep)
    f("strip", a[:0])
    f("strip", a, None)
    f("str_len", np.zeros(2, a.dtype.char + "0"))
    f("add", np.zeros(2, a.dtype.char + "0"), np.zeros(2, a.dtype.char + "0"))
    f("equal", np.zeros(2, a.dtype.char + "0"), a)
    f("isalpha", np.zeros(2, a.dtype.char + "0"))
    f("strip", np.zeros(2, a.dtype.char + "0"))
    f("replace", np.zeros(2, a.dtype.char + "0"), "", "ab")
    f("slice", np.zeros(2, a.dtype.char + "0"), 1)
    f("upper", np.zeros(2, a.dtype.char + "0"))

NUMBERS = np.array([1, 20])
ONE = "isalpha isdecimal str_len upper title strip encode decode expandtabs".split()
for name in ONE:
    f(name, NUMBERS)
    f(name, 5)
    f(name, "ab")
    f(name, b"ab")
    f(name, ["ab", "c"])
    f(name, [])
for name in "find count startswith add equal strip partition mod".split():
    f(name, NUMBERS, "1")
    f(name, NUMBERS, 1)
    f(name, "a1", "1")
    f(name, ["a1", "1"], ["1", "a"])
for name in "center zfill multiply ljust".split():
    f(name, NUMBERS, 3)
    f(name, "a1", 3)
    f(name, ["a", "b"], [2, 3])
f("replace", NUMBERS, 1, 2)
f("replace", "a1", "1", "2")
f("replace", ["a1", "1"], ["1", "a"], "\xe9")
f("slice", NUMBERS, 1)
f("slice", "abc", 1)
f("isdecimal", s)
f("isnumeric", s)

g.save()
times.save()
objects.save()
