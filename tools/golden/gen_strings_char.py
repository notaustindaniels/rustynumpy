"""Golden cases for numpy.char: its own functions, compare_chararrays, and the class chararray
with array and asarray. Lists of strings are in gen_strings_split.py."""

from golden import *  # must come before numpy
import numpy as np

from string_arrays import *

warnings.filterwarnings("ignore", "The chararray class is deprecated")
g = Golden("core", "strings_char", duplicates="skip")
rng = g.rng
import numpy._core.defchararray as C  # noqa: E402


def f(name, *args, **kwargs):
    g.case(name, lambda *args: optional(getattr(C, name)(*args)), *args, **kwargs)


def optional(x):
    return None if x is NotImplemented else x


COMPARISONS = {"equal": "==", "not_equal": "!=", "less": "<", "less_equal": "<=", "greater": ">", "greater_equal": ">="}
for kind in "SU":
    for i in range(120):
        a, b = operands(rng, kind, 2, ["ab ", "a \t", "ab\0 ", None][i % 4])
        for j, (name, cmp) in enumerate(COMPARISONS.items()):
            if j == i % 6:
                f(name, *((a, b) if i % 7 < 4 else (b, a)))
                f("compare_chararrays", a, b, cmp, i % 5 == 0)
    if kind == "U":
        for space in "\x1c\x1f\x85\xa0\u2003\u3000\u200b\ufeff":
            f("equal", np.array(["a" + space, "a"]), np.array([["a"], ["a" + space + " "]]))
    for i in range(20):
        a, sep = operands(rng, kind, 2)
        f("partition", a, sep)
        f("rpartition", a, sep)
        (a,) = operands(rng, kind, 1)
        f("multiply", a, integers(rng, a.shape, -1, 4))
    for i in range(40):
        seq, sep = operands(rng, kind, 2)
        f("join", *((sep, seq) if i % 4 else (seq, sep)))

u, s = np.array(["ab", "c "]), np.array([b"ab", b"c "])
for cmp in ["==", "=", "", "===", "<", "<>", "=<", ">=", "a", "\xe9", "!=", ">"]:
    f("compare_chararrays", u, u[::-1], cmp, True)
    f("compare_chararrays", s, "ab", cmp, False)
    f("compare_chararrays", u, 5, cmp, False)
f("compare_chararrays", u, np.array(["a", "b", "c"]), "==", True)
f("compare_chararrays", u, np.array([u, u]).T, "==", True)
f("compare_chararrays", np.asfortranarray(np.array([u, u, u])), u, "<", True)
f("compare_chararrays", u[:0], u[:0], "<", True)
f("compare_chararrays", ["a", "b"], ["a ", "c"], "<=", True)
f("compare_chararrays", np.array([b"a", b"b"], "V4"), u, "<=", True)
letters = np.array(list("abcabdxay"), "S1")
for shape in [(2, 1, 3), (1, 3, 2), (3, 2, 1), (1, 1, 4), (4, 1), (1, 4), (1, 1), (2, 1, 1, 3)]:
    for axes in [None, range(len(shape))[::-1], (1, 0, *range(2, len(shape)))]:
        x = np.resize(letters, shape).transpose(axes)
        for y in [np.array(b"b"), x[:1].copy(), x[..., :1], np.array([b"a"]), x[::-1]]:
            f("compare_chararrays", x, y, "<", True)
            f("compare_chararrays", y, x, "==", False)
for name in COMPARISONS:
    f(name, u, 3)
    f(name, "a ", "a")
    f(name, b"a ", b"a")
for i in [2, 2.5, "2", True, np.array([1, 2], "u8"), 2**70, [1, 2, 3], -1]:
    f("multiply", u, i)
    f("multiply", s, i)
f("multiply", np.array([1, 2]), 2)
f("partition", u[:0], "a")
f("partition", u, "")
f("partition", u, 5)
f("partition", "a-b-c", "-")
f("rpartition", ["a-b-c", "a"], "-")
f("join", "-", ["abc", "d", ""])
f("join", b"-", ["abc", "d", ""])
f("join", b"-", ["", ""])
f("join", "-", [b"abc"])
f("join", "-", [b"", b""])
f("join", b"-", [b"abc"])
f("join", b"-", [b"a"])
f("join", b"-", [b""])
f("join", ["-", "+"], "abc")
f("join", ["-", "+", "**"], [["abc"], ["de"]])
f("join", ["-", "+", "**"], ["abc", "de"])
f("join", "-", 5)
f("join", "-", np.array([1.5, 2]))
f("join", "-", np.array([True]))
f("join", "-", np.array([], int))
f("join", "-", np.array([], "S4"))
f("join", "-", np.array([], ">U4"))
f("join", 5, "abc")
f("join", "", "abc")
f("join", "-", np.array(["abc"], ">U3"))
f("join", "\xe9", ["ab"])

# --- the class ----------------------------------------------------------------

Char = C.chararray


def plain(x):
    """Results without the subclass. Warnings about it are no part of the port."""
    return x.view(np.ndarray) if isinstance(x, np.ndarray) else x


def new(shape, itemsize, uni, buffer, offset, strides, order):
    kwargs = {"strides": strides} if strides is not None else {}
    memory = buffer
    out = Char(shape, itemsize, uni, memory, offset, order=order, **kwargs)
    out = plain(out)
    if buffer is None:
        out[...] = ""  # NumPy does not initialise it
    return out


MEMORY = np.arange(97, 97 + 24, dtype="u1")
for uni in False, True:
    for shape in (2,), (2, 3), (), (0,), (2, 0):
        for itemsize in 0, 1, 2, -1, 2**29, 2**31:
            if itemsize < 100 or shape in [(0,), (2, 0)]:
                for order in "C", "F":
                    g.case("new", new, shape, itemsize, uni, None, 0, None, order)
                    g.case("new", new, shape, itemsize, uni, "xyz", 0, None, order)
        text = MEMORY if not uni else np.array(list("abcdefgh"), "U1").view("u1").copy()
        for itemsize in 1, 2, 3:
            for offset in 0, 1, 4, 24, 30:
                if offset % 4 == 0 or not uni:
                    g.case("new", new, shape, itemsize, uni, text, offset, None, "CF"[offset % 2])
for strides in [(2, 6), (6, 2), (3, 7), (-2, 6), (6,), (2, 6, 1), (0, 0), (100, 2)]:
    for offset in 0, 2, 14:
        g.case("new", new, (2, 3), 2, False, MEMORY, offset, strides, "C")


def make(name, obj, **kwargs):
    return plain(getattr(C, name)(obj, **kwargs))


OBJECT = Golden("core", "strings_char_objects")


def both(obj, **kwargs):
    golden = OBJECT if type(obj) is list and 2**70 in obj else g
    for name in "array", "asarray":
        try:
            golden.case(name, lambda obj, _name=name, **kw: make(_name, obj, **kw), obj, **kwargs)
        except SystemError:
            pass


OBJECTS = [
    "abcd", b"abcd", "", b"", "a\xe9", b"a\xe9", ["ab", "c"], [b"ab", b"c"], [["ab"], ["\xe9"]], [], [[], []],
    [1, 20], [1.5, 2], [True, False], ["a", b"b"], 5, 2.5, True, np.str_("ab"), np.bytes_(b"ab"), np.float32(0.1),
    np.array("ab"), np.array(b"ab"), np.array(["ab", "c"]), np.array([b"ab", b"c"]), np.array([["ab", "c"], ["d", "\xe9"]]),
    np.array([[b"ab", b"c"], [b"d", b"e"]]), np.array([1, -20]), np.array([[1, 2], [3, 40]], order="F"),
    np.array([0.1, 1e300]), np.array([0.1, 1e10], "f4"), np.array([1 + 2j]), np.array([2**64 - 1], "u8"), np.array(7),
    np.array([], int), np.array([[], []]), np.array([True, False]), np.array([b"ab", b"1"], "V3"), np.array(["ab", "c"], ">U3"),
    np.array([3, 5], ">i2"), np.array([1.5], "g"), [1 + 2j], [2**70, 5], [1, 2.5], np.array([1.5, 2.25], "e"),
]  # fmt: skip
for obj in OBJECTS:
    both(obj)
    for kwargs in [{"itemsize": 1}, {"itemsize": 3}, {"itemsize": 0}, {"itemsize": -1}, {"unicode": True}, {"unicode": False},
                   {"itemsize": 2, "unicode": True}, {"itemsize": 2, "unicode": False}, {"order": "F"}, {"order": "C"}]:
        both(obj, **kwargs)
for a in layouts(np.array([[b"ab", b"c", b"d "], [b"e", b"", b"fg"]])):
    both(a)
    both(a, order="F")
    both(a, order="C", itemsize=2)
    both(a, itemsize=2)
    both(a, unicode=True)
for a in layouts(np.array([["ab", "c", "d "], ["e", "", "fg"]])):
    both(a)
    both(a, order="F", unicode=False)
    both(a, itemsize=8)
    both(a, itemsize=8, unicode=False)
MOMENTS = Golden("core", "strings_char_times")
for a in [
    np.array([0, 90061, -1, NAT := -(2**63)]).view("M8[s]"), np.array([0, 90061, -1, NAT]).view("m8[s]"),
    np.array([1500, -(2**40)]).view("M8[ms]"), np.array([1, 2**40, NAT]).view("m8[D]"), np.array([20000, -(2**40)]).view("M8[D]"),
    np.array([5]).view("M8[ns]"), np.array([5]).view("m8[Y]"), np.array([30, -30]).view("M8[Y]"), np.array([30]).view("M8[M]"),
    np.array([1, -86400000001]).view("m8[us]"), np.array([7, 2]).view("m8[W]"), np.array([5]).view("m8"),
]:  # fmt: skip
    MOMENTS.case("array", lambda obj, **kw: make("array", obj, **kw), a)
    MOMENTS.case("array", lambda obj, **kw: make("array", obj, **kw), a, unicode=True, itemsize=30)
MOMENTS.save()
OBJECT.save()

METHODS_0 = """capitalize expandtabs isalnum isalpha isdigit islower isspace istitle isupper lower lstrip rstrip strip
swapcase title upper isnumeric isdecimal""".split()


def method(name, a, *args):
    return plain(getattr(a.view(Char), name)(*args))



for a in [np.array([[" ab ", "cd"], ["1", "a b\t"]]), np.array([[b" ab ", b"cd"], [b"1", b"a b\t"]])]:
    x = "ab" if a.dtype.char == "U" else b"ab"
    y = "cd" if a.dtype.char == "U" else b"cd"
    star = x[:0] + (b"*" if type(x) is bytes else "*")
    for name in METHODS_0:
        g.case("method", method, name, a)
    for name in "count endswith find rfind startswith __add__ __radd__ join lstrip rstrip strip __eq__ __ne__ __lt__ __le__ __gt__ __ge__ index".split():
        g.case("method", method, name, a, x)
        g.case("method", method, name, a[:, :1].copy(), np.array([[x], [y]]))
    for name in "center ljust rjust".split():
        g.case("method", method, name, a, 6)
        g.case("method", method, name, a, 6, star)
    for name in "partition", "rpartition":
        g.case("method", method, name, a, x[:1])
    for args in [(x[:1], y), (x[:1], y, 0)]:
        g.case("method", method, "replace", a, *args)
    g.case("method", method, "zfill", a, 6)
    for i in [2, np.array([1, 2]), 2.5]:
        g.case("method", method, "__mul__", a, i)
        g.case("method", method, "__rmul__", a, i)
    g.case("method", method, "encode" if type(x) is str else "decode", a)
    g.case("method", method, "__mod__", a, 5)
    g.case("method", method, "__mod__", np.array(["%d ", "a%s"]).astype(a.dtype.char), np.array([5, 6]))


def item(a, *index):
    return a.view(Char)[index]


ITEMS_U = np.array(["ab  ", " a\t\n", "a\0 ", "", "  ", "a\u3000\x1f", "\x1c", "a\u200b"])
ITEMS_S = np.array([b"ab  ", b" a\t\n", b"a\0 ", b"", b"  ", b"a\x1c", b"a\x85", b"\x0b\x0c"])
for a in ITEMS_U, ITEMS_S, ITEMS_U.astype(">U5"), ITEMS_U.reshape(2, 4):
    for i in range(a.shape[0]):
        g.case("item", item, a, *((i,) if a.ndim == 1 else (i, i - 2)))
g.case("item", item, ITEMS_U, 8)


def view(a):
    return plain(a.view(Char))


for dtype in "S2 U1 b B V2 i2 f8 ? O M8[s]".split():
    if dtype != "O":
        g.case("view", view, np.zeros(2, dtype))
g.case("view", view, np.array([(1, 2)], "i1,i1"))

g.save()
