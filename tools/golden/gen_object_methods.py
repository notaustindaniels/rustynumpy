"""Methods of `str` and `bytes` that `numpy.char` calls for operands that are objects."""

import datetime as dt

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "object_methods", duplicates="skip")
rng = g.rng

TEXTS = ["", "a", "a b", " a  b\tc \n", "aXbXXc", "XaX", "aaaa", "\u2003\u00e9\u00a0\U0001f600\x1cz", "\udc80 b", "a\0b"]
BYTES = [b"", b"a", b"a b", b" a  b\tc \n", b"aXbXXc", b"XaX", b"aaaa", b"\xff\x1c\xa0 \x0bz", b"a\0b"]
OTHERS = [None, True, 0, 1, -1, 2, 2**63, -(2**70), 1.5, 1j, "", " ", "X", "aa", "\u00e9", "\udc80", b"", b" ", b"X", b"aa",
          (), ("a",), ["a", "b"], [b"a", b"b", b""], ["a", b"b"], [b"a", "b"], ["a", 1], [1], [None, "a"], ["\udc80", "\u00e9"],
          dt.date(2020, 1, 2), np.dtype("i4"),
          np.int8(1), np.uint64(2**63), np.float64(2), np.bool(True), np.str_("X"), np.str_(" "), np.bytes_(b"X"),
          np.datetime64("2020-01-01"),
          np.array(1), np.array(1.5), np.array("X"), np.array(["a", "b"]), np.array([b"X", b"bc"]), np.array([1, 2]),
          np.array([["a", "b"]]), np.array(["a", "b"], object), np.array([], "U1"), np.array([1, 88], "u1"),
          np.array(b"X"), np.array(("a", "b"), "U1,U2")[()], np.array(("a", 1), "S1,i4")[()], np.void(b"X"), [np.str_("a"), np.bytes_(b"b")],
          [np.bytes_(b"a"), np.int16(97)]]
NOT_TEXTS = [None, 1, 1.5, (), ["a"], dt.date(2020, 1, 2), np.int8(1), np.array(["a b"]), np.dtype("i4")]


def box(value):
    a = np.empty(1, object)
    a[0] = value
    return a


def shows_addresses(value):
    """The memory of an array of objects, as `bytes` sees it."""
    return isinstance(value, np.ndarray) and value.dtype.hasobject


def method(name, *args):
    if name != "join" and isinstance(args[0], bytes) and any(map(shows_addresses, args[1:2])):
        return
    def f(*args):
        text, *args = [a[0] for a in args]
        return box(getattr(text, name)(*args))
    try:
        g.case(name, f, *map(box, args))
    except Unencodable as e:
        if "cannot record" not in str(e):
            raise


for texts in (TEXTS, BYTES):
    for text in [*texts, type(np.array(texts[:1])[0])(texts[2])]:
        for name in ["split", "rsplit"]:
            method(name, text)
            for sep in OTHERS:
                method(name, text, sep)
            for limit in OTHERS:
                method(name, text, None, limit)
            for sep in ["X", "a", "aa", " ", "Xb", 5]:
                sep = sep.encode() if isinstance(sep, str) and isinstance(text, bytes) else sep
                for limit in [-1, 0, 1, 2, 3, 100, np.int64(1), 1.5]:
                    method(name, text, sep, limit)
            method(name, text, None, 1, 1)
        for items in OTHERS:
            method("join", text, items)
        method("join", text)
        method("join", text, [], [])
for value in NOT_TEXTS:
    for name in ["split", "rsplit", "join"]:
        method(name, value, "a")

g.save()
