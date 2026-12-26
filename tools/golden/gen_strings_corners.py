"""Golden cases for strings where NumPy does one thing before another: `at`, `reduceat`, `accumulate`
and `outer` of the string ufuncs, padding of arrays without elements, precisions that are not used,
formats that are too wide, and `translate` of StringDType."""

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "strings_corners", duplicates="skip")
S = np.strings
UMATH = np._core.umath


def at(a, name, *args):
    getattr(UMATH, name).at(a, *args)


def reduceat(a, name, indices):
    return getattr(UMATH, name).reduceat(a, indices)


def accumulate(a, name):
    return getattr(UMATH, name).accumulate(a)


def outer(a, name, b):
    return getattr(UMATH, name).outer(a, b)


# --- methods of the ufuncs ------------------------------------------------------

WORDS = np.array(["ab", "c", "de", "a", " b ", "", "abba", "-7"], "U9")
for dtype in "U9", ">U9", "S9", "U3", "S4":
    a = WORDS.astype(dtype)
    kind = dtype.strip("<>")[0]
    other = np.array(["x", "", "yz", "a"], kind)
    for name in "add equal less _strip_chars _lstrip_chars _rstrip_chars".split():
        g.case("outer", outer, a[:3], name, other)
        if name[0] == "_":
            g.case("reduceat", reduceat, a, name, np.array([0, 3, 2, 7]))
            g.case("accumulate", accumulate, a, name)
            g.case("accumulate", accumulate, a[::-2], name)
        g.case("reduceat", reduceat, a, name, np.array([0, 9]))
        g.case("at", at, a.copy(), name, np.array([0, 5, 0, 7]), other, mutates=0)
        g.case("at", at, a.copy(), name, np.array([0, 9]), other[:1], mutates=0)
    for name in "multiply _zfill".split():
        # Not the number with a sign: NumPy overwrites that before it is moved.
        g.case("at", at, a.copy(), name, np.array([0, 5, 0, 6]), np.array([2, 1, 0, 3]), mutates=0)
    for name in "_strip_whitespace _lstrip_whitespace str_len isalpha".split():
        g.case("at", at, a.copy(), name, np.array([4, 4, 1]), mutates=0)

# --- padding --------------------------------------------------------------------

for kind in "US":
    none, fill = np.array([], kind + "3"), np.array(["*", "-", "+"], kind)
    for name in "center", "ljust", "rjust":
        pad = getattr(S, name)
        g.case(name, pad, none, 5)
        g.case(name, pad, none, 5, fill)
        g.case(name, pad, none, 5, fill[:1])
        g.case(name, pad, none, np.array([1, 2, 3]))
        g.case(name, pad, np.array(["a", "b"], kind), 5, fill)
        g.case(name, pad, np.array(["a", "b"], kind), 5, none)
    g.case("zfill", S.zfill, none, 5)
    g.case("zfill", S.zfill, none, np.array([3, 4, 5]))

# --- formats --------------------------------------------------------------------

for text in ["%.c", "%.0c", "%-5.c|", "%05.0c", "%.3c", "%5.2lc", "%.hc", "x%.0c%%"]:
    for value in np.array([65]), np.array(["a"]), np.array([b"a"]), np.array([300]):
        g.case("mod", S.mod, np.array([text]), value)
        g.case("mod", S.mod, np.array([text.encode()]), value)
for text in ["%.\xe9", "%5.\xe9", "%.5\xe9", "%5\xe9", "%.l\xe9", "%.5l\xe9", "%\xe9"]:
    g.case("mod", S.mod, np.array([text]), np.array([1]))
    g.case("mod", S.mod, np.array([text.encode("latin-1")]), np.array([1]))
for conversion in "%99999999999999", "%9223372036854775807", "%-9999999999999.3", "%9999999999999.0":
    for value, kinds in (np.array([5]), "dxfgsc"), (np.array(["a"]), "sc"), (np.array([b"a"]), "sc"):
        for c in kinds:
            g.case("mod", S.mod, np.array([conversion + c]), value)
            g.case("mod", S.mod, np.array([(conversion + c).encode()]), value)
for text in "%.2147483647d %.2147483645x %.2147483648d %.2147483647f %.2147482624g %.2147483000e".split():
    g.case("mod", S.mod, np.array([text]), np.array([5]))
    g.case("mod", S.mod, np.array([text.encode()]), np.array([5]))

# Missing strings that are text; other ones are in `strings_objects`.
MISSING = np.array(["a", "NA"], np.dtypes.StringDType(na_object="NA"))
for c in "srdc":
    g.case("mod", S.mod, np.array(["%" + c]), MISSING)
    g.case("mod", S.mod, np.array([f"%{c}".encode()]), MISSING)

# --- translate of StringDType -----------------------------------------------------

T = np.array(["abc", "x"], "T")
TABLE = "\0" * 97 + "xyz"
for delete in [None, "a", "", np.array(["a", "b"]), np.array(["a", "b", "c"])]:
    g.case("translate", S.translate, T, TABLE, delete)
    g.case("translate", S.translate, T[:0], TABLE, delete)

g.save()
