"""Golden cases for the functions of numpy.char whose results are arrays of lists."""

from golden import *  # must come before numpy
import numpy as np
import numpy._core.defchararray as C

from string_arrays import *

g = Golden("core", "strings_lists", duplicates="skip")
rng = g.rng


def f(name, *args, **kwargs):
    g.case(name, lambda *args, **kw: plain(getattr(C, name)(*args, **kw)), *args, **kwargs)


def plain(a):
    """Python can return a string that needs no change itself, an instance of `np.str_` here."""
    out = np.empty(a.shape, object)
    for i, items in enumerate(a.flat):
        out.flat[i] = [str(x) if isinstance(x, str) else bytes(x) for x in items]
    return out


WHITE = {"S": " \t\n\x0b\x0c\r\x1c\x85a", "U": " \t\n\x1c\x1f\x85\xa0\u2003\u3000\u200bab"}
LINES = {"S": "\n\r\x0b\x0c\x1c\x85ab", "U": "\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\u2028\u2029a"}
for kind in "SU":
    for i in range(60):
        (a,) = operands(rng, kind, 1, WHITE[kind])
        for name in "split", "rsplit":
            f(name, a)
            f(name, a, maxsplit=int(rng.integers(-1, 4)))
        (a,) = operands(rng, kind, 1, LINES[kind])
        f("splitlines", a)
        f("splitlines", a, i % 2 == 0)
        a, sep = operands(rng, kind, 2, "ab"[: 1 + i % 2])
        for name in "split", "rsplit":
            f(name, a, sep)
            f(name, a, sep, integers(rng, a.shape, -1, 3))
            f(name, a, "a" if kind == "U" else b"a", 1)

u, s = np.array(["a b", "\tab  c d "]), np.array([b"a b", b"\tab  c d "])
for name in "split", "rsplit":
    for a in u, s, u.astype(">U9"), u.reshape(2, 1), u[:0], "a b", b"a b", ["a b"]:
        f(name, a)
        f(name, a, None, 1)
        f(name, a, " ", 2)
        f(name, a, b" ", 2)
        f(name, a, "")
        f(name, a, 5)
        f(name, a, maxsplit=[1, 0])
        f(name, a, maxsplit=np.array([1, 0, 1]))
        f(name, a, maxsplit=[[0], [5]])
        for i in 1.5, "1", True, 2**70, -(2**70), 2**63 - 1, -(2**63), 0, np.uint64(2**64 - 1), 1j:
            f(name, a, None, i)
        f(name, a, ["a", "b", "c"], 1)
    f(name, 5)
    f(name, np.array([1, 2]), " ")
for a in "a\r\nb\n\r\n", b"a\r\nb\n\r\n", np.array(["a\nb", "\n", ""]), u[:0]:
    for keep in True, False, 0, 2, 0.0, 0.5, "", "x", b"", [True, False, True], [True, False], np.array([[0], [1]]), 1j, 0j:
        f("splitlines", a, keep)
        f("splitlines", a, keepends=keep)
f("splitlines", 5)
f("splitlines", np.array([1.5]), True)

# --- arguments that are objects ----------------------------------------------

objects = Golden("core", "strings_objects")
O = lambda *items: np.array(items, object)
pair = np.empty(2, object)
pair[:] = [("x", 1), (2.5, "y")]
for a, x in (np.array(["%s", "%r|"]), "b a"), (np.array([b"%a", b"%s|"]), b"b a"):
    for values in O(1, 2.5), O(None, True), O(2**70, "\xe9"), O("ab", "c"), O(b"ab", 1j), O(1, 2, 3), O([1], [2, "a"]), O():
        objects.case("mod", np.strings.mod, a, values)
    objects.case("mod", np.strings.mod, np.array(["%s+%s", "%s-%s"]).astype(a.dtype.char), pair)
    objects.case("mod", np.strings.mod, np.array(["%s", "%s-%s"]).astype(a.dtype.char), pair)
    for na in None, np.nan:
        values = np.array(["a", na], np.dtypes.StringDType(na_object=na))
        objects.case("mod", np.strings.mod, a, values)
    for sep in O(None, x[1:2]), O(x[:1], None), O(x[:1], 5), O([x[:1]] * 3):
        f("split", np.array([x, x]), sep)
        f("rsplit", np.array([x, x]), sep, 1)
    f("split", np.array([x, x]), None, O(0, 1))
    f("split", np.array([x, x]), None, O(0, 1.5))
    f("splitlines", np.array([x, x]), O(None, 1))
    for seq in O([x, x], [x]), O(x, [x, 5]), O(5, x):
        g.case("join", C.join, x[1:2], seq)

g.save()
objects.save()
