"""Golden data for numpy.lib.recfunctions."""

import warnings

import golden  # noqa: F401  (before numpy)
import numpy as np
from gen_mrecords import ABC, GAPS, NESTED, SHAPED, TEXTS, TITLED, X, filled, mask_of
from numpy import ma
from numpy.lib import recfunctions as rfn
from record_values import M, Records, build, describe_masked

# Conversions between times and everything else.
times = Records("ma", "recfunctions_time_casts", duplicates="skip")


def leaves(dt):
    """The kinds of all values in an element."""
    dt = dt.base
    return set(dt.kind) if dt.names is None else set().union(*(leaves(dt[name]) for name in dt.names))


class Functions(Records):
    def case(self, op, fn, /, *args, **kwargs):
        dtypes = [getattr(v, "dtype", v) for v in (*args, *kwargs.values())]
        kinds = set().union(*(leaves(dt) for dt in dtypes if isinstance(dt, np.dtype)))
        to = times if op.endswith("structured") and "M" in kinds and len(kinds) > 1 else super()
        return to.case(op, fn, *args, **kwargs)


g = Functions("ma", "recfunctions", duplicates="skip")
rng = g.rng
DEEP = np.dtype([("a", "i8"), ("b", [("ba", "f8"), ("bb", [("bba", "i4"), ("bbb", "S2")])]), ("c", "?")])
EMPTY_INSIDE = np.dtype([("a", "i4"), ("b", [])])
MATRIX = np.dtype([("a", "i4", (2, 2)), ("b", [("x", "i4"), ("y", "i4")], (2,))])
SAME = np.dtype([("x", "i4"), ("y", "i4"), ("z", "i4")])
OFFSETS = np.dtype({"names": ["q", "p"], "formats": ["f4", "i2"], "offsets": [8, 2], "itemsize": 16})
NONE = np.dtype([])
KINDS = [ABC, TEXTS, NESTED, SHAPED, TITLED, GAPS, DEEP, EMPTY_INSIDE, MATRIX, SAME, OFFSETS, NONE]


def out(x):
    return describe_masked(x, raw=False)


def forms(dt, shape=3):
    """Plain, record, masked and masked record arrays."""
    a = filled(shape, dt)
    return [a, {"rec": a}, *([X(dt, shape, records=False), X(dt, shape)] if dt.names else [M(a, rng.random(a.shape) < 0.3)])]


# --- names --------------------------------------------------------------------

TWICE = np.dtype([("a", [("x", "i4"), ("y", "i4")]), ("b", [("x", "i4"), ("z", [("y", "f4")])]), ("x", "i4")])
for dt in (*KINDS, TWICE, np.dtype([("p", DEEP), ("q", TWICE)]), np.dtype("i4"), np.dtype((ABC, 2)), np.dtype("V3")):
    g.case("get_names", rfn.get_names, dt)
    g.case("get_names_flat", rfn.get_names_flat, dt)
    g.case("flatten_descr", rfn.flatten_descr, dt)
    g.case("get_fieldstructure", rfn.get_fieldstructure, dt)
    g.case("get_fieldstructure", rfn.get_fieldstructure, dt, "top")
    g.case("get_fieldstructure", lambda dt, last, given: rfn.get_fieldstructure(dt, last, dict(given)), dt, "top", {"top": ["over"], "q": []})
    for align in (False, True):
        for recurse in (False, True):
            g.case("repack_dtype", rfn.repack_fields, dt, align=align, recurse=recurse)
INNER = np.dtype({"names": ["i"], "formats": [GAPS], "offsets": [4], "itemsize": 32})
for dt in (INNER, np.dtype([("s", GAPS, (2,)), ("t", INNER)], align=True)):
    for align in (False, True):
        for recurse in (False, True):
            g.case("repack_dtype", rfn.repack_fields, dt, align=align, recurse=recurse)

# --- fields -------------------------------------------------------------------


def repack_fields(a, **kwargs):
    return out(rfn.repack_fields(build(a), **kwargs))


def fill(a, b):
    return out(rfn.recursive_fill_fields(build(a), build(b)))


for dt in (*KINDS, INNER, np.dtype("i4")):
    if dt.names is not None and dt is not INNER:
        for a in forms(dt):
            for align in (False, True):
                for recurse in (False, True):
                    g.case("repack_fields", repack_fields, a, align=align, recurse=recurse)
    g.case("repack_view", rfn.repack_fields, filled(2, dt))
for a in (*forms(ABC), *forms(ABC, 4), *forms(DEEP), *forms(SAME, 2), filled((2, 3), ABC), filled((), ABC), np.arange(3)):
    for b in (*forms(ABC), *forms(DEEP, 4), X(DEEP, 2), filled(4, np.dtype("i8,f4")), *forms(TITLED, 3), filled((2, 3), ABC), filled((), ABC), np.arange(3)):
        g.case("recursive_fill_fields", fill, a, b)


def drop_fields(a, names, **kwargs):
    return out(rfn.drop_fields(build(a), names, **kwargs))


def rec_drop_fields(a, names):
    return out(rfn.rec_drop_fields(build(a), names))


def keep_fields(a, names, **kwargs):
    return out(rfn._keep_fields(build(a), names, **kwargs))


for dt in KINDS:
    flat = list(rfn.get_names_flat(dt))
    for a in forms(dt):
        for names in ([], *([n] for n in flat), flat[:2], flat[1:], list(dt.names), ["zz"]):
            g.case("drop_fields", drop_fields, a, names)
            g.case("drop_fields", drop_fields, a, names, usemask=False)
            g.case("drop_fields", drop_fields, a, names, asrecarray=True)
            g.case("rec_drop_fields", rec_drop_fields, a, names)
for a in (filled((2, 2), ABC), filled((), ABC), filled(0, ABC), np.arange(3)):
    g.case("drop_fields", drop_fields, a, ["a"])
    g.case("drop_fields", drop_fields, a, ["a", "b", "c"])


def rename_fields(a, mapping):
    return out(rfn.rename_fields(build(a), dict(mapping)))


for dt in KINDS:
    flat = list(rfn.get_names_flat(dt))
    for a in forms(dt):
        for mapping in ([], [(n, n.upper() + "_") for n in flat], [(n, "same") for n in flat[:2]], [(n, "") for n in flat[:2]], [("zz", "y")],
                        [(flat[-1], "\u00e9")] if flat else []):  # fmt: skip
            g.case("rename_fields", rename_fields, a, mapping)
g.case("rename_fields", rename_fields, np.arange(3), [])


def append(f):
    def run(base, names, data, **kwargs):
        return out(f(build(base), names, build(data), **kwargs))

    return run


append_fields, rec_append_fields = append(rfn.append_fields), append(rfn.rec_append_fields)
D1, D2, D3 = np.array([10, 20, 30]), M(np.array([1.5, 2.5]), np.array([False, True])), np.array(["x", "yy", "zzz", "w"])
for base in (*forms(ABC), *forms(NESTED, 2), *forms(TITLED), filled(3, SHAPED), filled(3, GAPS), np.arange(3), M(np.arange(2), np.array([True, False])),
             filled((2, 2), ABC), filled((), ABC), filled(0, ABC), np.arange(4).reshape(2, 2), filled(1, NONE)):  # fmt: skip
    for names, data in (("n", D1), ("n", D2), ("n", [1, 2, 3]), (["n"], [D1]), (["n", "m"], [D1, D2]), (["n", "m", "o"], [D1, D2, D3]), (["n", "n"], [D1, D1]),
                        (["n"], [D1, D2]), (["a"], [D1]), ("n", D3), (["n", "m"], [[1, 2], [3.5]]), ([], []), ("n", filled(3, ABC)),
                        (["n"], [filled(3, ABC)]), ("n", np.arange(6).reshape(3, 2)), ("", D1)):  # fmt: skip
        g.case("append_fields", append_fields, base, names, data)
        g.case("append_fields", append_fields, base, names, data, usemask=False)
        g.case("rec_append_fields", rec_append_fields, base, names, data)
    for names, data in (("n", D1), (["n", "m"], [D1, D2])):
        for kw in ({"fill_value": 7}, {"fill_value": None}, {"fill_value": 7, "usemask": False}, {"asrecarray": True}, {"dtypes": [np.dtype("f4")]},
                   {"dtypes": [np.dtype("f4"), np.dtype("S3")]}, {"dtypes": [np.dtype("i4")] * 3}, {"dtypes": []}):  # fmt: skip
            if base is not None:
                g.case("append_fields", append_fields, base, names, data, **kw)
        g.case("rec_append_fields", rec_append_fields, base, names, data, dtypes=[np.dtype("f4")] * len(data))

VARIABLE = np.array(["a", "b", "c"], np.dtypes.StringDType())
g.case("append_fields", append_fields, filled(3, ABC), "n", VARIABLE)

# --- by name ------------------------------------------------------------------


def assign(dst, src, **kwargs):
    dst = build(dst)
    rfn.assign_fields_by_name(dst, build(src), **kwargs)
    return out(dst)


BY_NAME = [ABC, np.dtype([("c", "S2"), ("a", "f4")]), NESTED, np.dtype([("n", [("q", "i8"), ("r", "i4")]), ("a", "?")]), SHAPED, SAME,
           np.dtype([("m", "i4", (2,))]), np.dtype([("m", "i4", (3,))]), np.dtype([("n", "i4")]), NONE]  # fmt: skip
for dt in BY_NAME:
    for src in BY_NAME:
        for zero in (True, False):
            g.case("assign_fields_by_name", assign, filled(3, dt), filled(3, src)[::-1], zero_unassigned=zero)
        g.case("assign_fields_by_name", assign, X(dt), X(src))
        g.case("require_fields", lambda a, dt: out(rfn.require_fields(build(a), dt)), filled(3, dt), src)
for dst, src in ((np.arange(3), np.array(5)), (np.array(3), np.array(0)), (np.arange(3), np.arange(2)), (np.arange(3), filled(3, ABC)), (filled(3, ABC), np.arange(3)),
                 (filled(3, ABC), filled(1, ABC)), (filled(3, ABC), filled(2, ABC)), (filled((2, 3), SAME), filled(3, SAME)), (filled((), SAME), filled((), ABC)),
                 (M(np.arange(3), None), M(np.arange(3), np.array([True, False, True])))):  # fmt: skip
    g.case("assign_fields_by_name", assign, dst, src)
    g.case("assign_fields_by_name", assign, dst, src, zero_unassigned=False)
for a in forms(ABC):
    g.case("require_fields", lambda a, dt: out(rfn.require_fields(build(a), dt)), a, SAME)
    g.case("require_fields", lambda a, dt: out(rfn.require_fields(build(a), dt)), a, np.dtype("i4"))
g.case("require_fields", lambda a, dt: out(rfn.require_fields(build(a), dt)), np.arange(3), np.dtype("f4"))

# --- merge --------------------------------------------------------------------


def merge_arrays(arrays, **kwargs):
    return out(rfn.merge_arrays(build(arrays), **kwargs))


def merge_one(array, **kwargs):
    return out(rfn.merge_arrays(build(array), **kwargs))


I2, I3 = np.array([1, 2]), np.array([10, 20, 30])
M3 = M(np.array([1, 2, 3]), np.array([True, False, False]))
ONE = np.dtype([("o", "f4")])
CASES = [
    [I2], [I2, I3], [I3, I2], [I2, M3], [M3, I2], [M3], [M(np.arange(2), None), I2], [X(ABC, records=False)], [X(ABC)], [{"rec": filled(3, ABC)}, I2],
    [filled(2, ABC), I3], [I2, filled(3, NESTED)], [filled(2, NESTED), filled(3, ABC)], [filled(2, DEEP), I2], [X(DEEP, records=False), I2],
    [filled(2, SAME), filled(2, SAME)], [filled(2, SHAPED), I2], [filled(2, ONE), I3], [filled(2, np.dtype([("o", ONE)])), I3], [I2, np.array(["a", "bb"])],
    [I2, np.array([1.5, 2.5, 3.5]), np.array([True])], [np.array(5), I2], [np.array(5), np.array(6)], [filled((), ABC)], [filled((), ABC), np.array(1)],
    [np.arange(4).reshape(2, 2), I2], [filled((2, 2), ABC), I2], [[1, 2, 3], [4.5, 5.5]], [], [1, 2], [np.zeros(0), I2], [np.zeros(0)], [filled(2, NONE), I2],
    [filled(2, EMPTY_INSIDE), I2], [filled(2, TITLED), I3], [filled(3, GAPS), I2], [np.array(["a", "bb"]), np.array(["c", "d"])],
    [np.array(["a", "bb", "c"]), I2], [np.array([1 + 2j, 3]), I2], [I2, X(NESTED, records=False)], [X(SAME, 2), X(ONE, 4)], [I3, I2, I2, M3],
    [filled(2, MATRIX), I2], [np.array([b"x", b"y"]), I2], [np.array([b"x", b"y"])],
]  # fmt: skip
for arrays in CASES:
    for flatten in (False, True):
        for usemask in (False, True):
            for asrecarray in (False, True):
                kw = {"flatten": flatten, "usemask": usemask, "asrecarray": asrecarray}
                g.case("merge_arrays", merge_arrays, arrays, **kw)
                if len(arrays) == 1 and build(arrays[0]).ndim:
                    g.case("merge_one", merge_one, arrays[0], **kw)
        for fill_value in (7, None, 2.5, "n", (1, 2)):
            for usemask in (False, True):
                g.case("merge_arrays", merge_arrays, arrays, flatten=flatten, usemask=usemask, fill_value=fill_value)

# --- stack --------------------------------------------------------------------


def stack_arrays(arrays, defaults=None, **kwargs):
    return out(rfn.stack_arrays(build(arrays), None if defaults is None else dict(defaults), **kwargs))


Z = filled(2, np.dtype([("A", "S3"), ("B", "f8")]))
ZZ = filled(3, np.dtype([("A", "S3"), ("B", "f8"), ("C", "f8")]))
WIDE = filled(2, np.dtype([("A", "S5"), ("B", "i4")]))
STACKS = [
    [I2], [I2, I2], [I2, I3], [I2, Z], [Z, I2], [Z, Z, I2], [Z, ZZ], [Z, ZZ, I2], [ZZ, Z], [Z, WIDE], [WIDE, Z], [I2, np.array([1.5])], [np.array([1.5]), I2],
    [M3, I2], [M3, np.array(["a", "bb"])], [X(ABC, records=False), filled(2, ABC)], [filled(2, ABC), X(ABC)], [filled(2, NESTED), filled(3, NESTED)],
    [filled(2, NESTED), filled(2, SAME)], [filled(2, SHAPED), Z], [filled(2, TITLED), filled(1, TITLED)], [X(TITLED, records=False), I2],
    [filled(2, TITLED), filled(2, np.dtype([("a", "f8")]))], [filled(2, ABC), filled(2, np.dtype([("a", "f8"), ("c", "i4")]))], [], [filled((2, 2), ABC), I2],
    [filled((2, 2), ABC), filled((2, 2), ABC)], [np.arange(4).reshape(2, 2), I2], [filled((), ABC), filled(2, ABC)], [filled(0, ABC), Z], [Z, filled(2, NONE)],
    [filled(2, GAPS), filled(2, SAME)], [filled(2, SHAPED), filled(2, np.dtype([("m", "f8", (3,))]))], [filled(2, SHAPED), filled(2, np.dtype([("m", "f8", (1,))]))],
    [filled(2, NESTED), filled(2, np.dtype([("n", "i4")]))], [filled(2, np.dtype([("f1", "i4")])), I2, I2], [I2, filled(2, np.dtype([("f0", "i4")]))],
    [I2, I3, filled(2, np.dtype([("f1", "i4"), ("f0", "i4")]))], [np.array(["a", "bb"]), np.array(["cccc"])], [[1, 2], [3.5]], [{"rec": Z}, ZZ],
    [np.array([True, False]), I2, np.array([1.5])], [np.zeros(2, "M8[D]"), I2],
]  # fmt: skip
for arrays in STACKS:
    g.case("stack_arrays", stack_arrays, arrays)
    for usemask in (False, True):
        for asrecarray in (False, True):
            g.case("stack_arrays", stack_arrays, arrays, usemask=usemask, asrecarray=asrecarray, autoconvert=True)
        for defaults in ([("A", "???"), ("B", -999.0), ("C", -9999.0), ("D", 1), ("a", 5), ("f0", 77), ("f1", 78)], [("B", "x")], [("n", (1, 2.5)), ("m", 4)]):
            g.case("stack_arrays", stack_arrays, arrays, defaults, usemask=usemask)
g.case("stack_one", lambda a: out(rfn.stack_arrays(build(a))), X(ABC))
g.case("stack_one", lambda a: out(rfn.stack_arrays(build(a))), I2)

# --- duplicates ---------------------------------------------------------------


def find_duplicates(a, **kwargs):
    found = rfn.find_duplicates(build(a), **kwargs)
    return (out(found[0]), found[1]) if kwargs.get("return_index") else out(found)


def some(dt, n, p, records=False):
    """An array with few different elements."""
    a = filled(3, dt)[rng.integers(0, 3, n)]
    for name in dt.names:
        a[name] = filled(3, dt)[name][rng.integers(0, 2, n)]
    return M(a, mask_of(a, p), None, records)


for dt in (ABC, NESTED, DEEP, SAME, TITLED, ONE, SHAPED, GAPS):
    arrays = [some(dt, 8, 0), some(dt, 8, 0.3), some(dt, 12, 0.6), some(dt, 8, 0.2, records=True), some(dt, 0, 0), some(dt, 1, 0)]
    arrays += [filled(3, dt)[[0, 1, 0, 2, 2]], {"rec": filled(3, dt)[[0, 1, 0, 2, 2]]}, filled((2, 2), dt)]
    for a in arrays:
        for key in (None, "", *rfn.get_names_flat(dt), "zz"):
            for ignoremask in (True, False):
                for index in (True, False):
                    g.case("find_duplicates", find_duplicates, a, key=key, ignoremask=ignoremask, return_index=index)
for a in (np.array([1, 1, 2]), M(np.array([1, 1, 2]), np.array([True, False, False])), filled(3, NONE)):
    g.case("find_duplicates", find_duplicates, a)

# --- join ---------------------------------------------------------------------


def join_by(key, r1, r2, defaults=None, **kwargs):
    if defaults is not None:
        kwargs["defaults"] = dict(defaults)
    return out(rfn.join_by(key, build(r1), build(r2), **kwargs))


def rec_join(key, r1, r2, **kwargs):
    if "defaults" in kwargs:
        kwargs["defaults"] = dict(kwargs["defaults"])
    return out(rfn.rec_join(key, build(r1), build(r2), **kwargs))


def table(spec, n, keys, start=0):
    a = np.zeros(n, spec)
    for i, name in enumerate(a.dtype.names):
        v = np.arange(n) + start + 10 * i
        a[name] = np.array(keys) if i == 0 else v.reshape((n,) + (1,) * (a[name].ndim - 1)) % 100
    return a


LEFT = [("k", "i4"), ("a", "f8"), ("b", "i2")]
RIGHT = [("k", "i4"), ("a", "f4"), ("c", "S3")]
PAIRS = [
    (table(LEFT, 5, [1, 2, 3, 4, 5]), table(RIGHT, 4, [4, 2, 9, 1])),
    (table(LEFT, 5, [5, 1, 3, 2, 4]), table([("k", "i8"), ("a", "f8")], 3, [7, 3, 5])),
    (table(LEFT, 3, [1, 1, 2]), table(RIGHT, 2, [1, 2])),
    (table(LEFT, 3, [1, 2, 3]), table(RIGHT, 4, [2, 2, 3, 3])),
    (table(LEFT, 2, [1, 2]), table(RIGHT, 2, [3, 4])),
    (table(LEFT, 0, []), table(RIGHT, 2, [1, 2])),
    (table(LEFT, 2, [1, 2]), table(RIGHT, 0, [])),
    (table([("k", "S5"), ("v", "f4")], 2, ["Sara", "John"]), table([("k", "S10"), ("v", "f8")], 2, ["Sara", "Bo"])),
    (table([("k", "i4"), ("m", "i2", (2,))], 3, [1, 2, 3]), table([("k", "i4"), ("m", "f4", (2,)), ("n", [("x", "i4")])], 3, [3, 2, 0])),
    (table(np.dtype([("k", "i1"), ("a", "f8")], align=True), 3, [3, 1, 2]), table(np.dtype([("k", "i1"), ("a", "f8")], align=True), 3, [1, 2, 4])),
    (table([(("K", "k"), "i4"), ("a", "f8")], 3, [3, 1, 2]), table([(("K", "k"), "i4"), ("c", "f8")], 3, [1, 2, 4])),
    (table([("k", "i4"), ("a1", "i4"), ("a", "i4")], 2, [1, 2]), table([("k", "i4"), ("a", "i4")], 2, [1, 2])),
    (table([("k", "i4"), ("a", "i4")], 2, [1, 2]), table([("a", "i4"), ("k", "i4")], 2, [11, 12])),
    (table([("k", "U3"), ("a", "i4")], 2, ["a", "b"]), table([("k", "i4"), ("c", "i4")], 2, [1, 2])),
]  # fmt: skip


def masked(a, p=0.3, records=False):
    return M(a, mask_of(a, p), None, records)


for r1, r2 in PAIRS:
    for a, b in ((r1, r2), (r2, r1), (masked(r1), r2), (r1, masked(r2)), (masked(r1, records=True), masked(r2)), ({"rec": r1}, {"rec": r2})):
        for jointype in ("inner", "outer", "leftouter"):
            g.case("join_by", join_by, "k", a, b, jointype=jointype)
            g.case("join_by", join_by, ["a"], a, b, jointype=jointype)
            for usemask in (False, True):
                for asrecarray in (False, True):
                    g.case("join_by", join_by, ["k"], a, b, jointype=jointype, usemask=usemask, asrecarray=asrecarray)
            g.case("rec_join", rec_join, "k", a, b, jointype=jointype)
    for jointype in ("inner", "outer", "leftouter"):
        for one, two in (("", "2"), ("1", ""), ("", ""), ("_l", "_r"), ("x", "x"), ("1", "1")):
            g.case("join_by", join_by, "k", r1, r2, jointype=jointype, r1postfix=one, r2postfix=two)
        for defaults in ([("a", 5), ("a1", 6), ("b", 7), ("c", "u"), ("zz", 1)], [("b", "text")]):
            g.case("join_by", join_by, "k", r1, r2, defaults, jointype=jointype, usemask=False)
            g.case("join_by", join_by, "k", r1, r2, defaults, jointype=jointype)
            g.case("rec_join", rec_join, "k", r1, r2, defaults=defaults, jointype=jointype, r1postfix="L", r2postfix="R")
        g.case("join_by", join_by, ["k", "a"], r1, r2, jointype=jointype)
        g.case("join_by", join_by, ["a", "k"], r1, r2, jointype=jointype)
r1, r2 = PAIRS[0]
for key in ("zz", "b", "c", [], ["k", "k"], ["k", "zz"], ["k", "b"], ""):
    g.case("join_by", join_by, key, r1, r2)
g.case("join_by", join_by, "k", r1, r2, jointype="cross")
g.case("join_by", join_by, "k", r1.reshape(1, 5), r2)
g.case("join_by", join_by, "k", r1, r2[:1].reshape(()))
g.case("join_by", join_by, "k", np.arange(3), r2)
g.case("join_by", join_by, "k", r1, np.arange(3))
POS = [("pos", "i8", (3,)), ("f", "f4")]
p1 = np.array([([1, 1, 1], 3.5), ([1, 2, 3], 0.0)], POS)
p2 = np.array([([1, 1, 1], 3), ([3, 2, 1], 0.0)], [("pos", "i8", (3,)), ("g", "f4")])
n1 = np.array([((1, 2), 3), ((1, 3), 4), ((0, 9), 5)], [("n", [("x", "i4"), ("y", "i4")]), ("v", "i4")])
n2 = np.array([((1, 3), 7), ((0, 9), 8), ((2, 2), 9)], [("n", [("x", "i4"), ("y", "i4")]), ("w", "i4")])
for jointype in ("inner", "outer", "leftouter"):
    g.case("join_by", join_by, "pos", p1, p2, jointype=jointype)
    g.case("join_by", join_by, "n", n1, n2, jointype=jointype)
for n in (12, 40):
    a = table([("k", "i4"), ("l", "i4"), ("a", "f8"), ("b", "i8")], n, rng.permutation(n) // 2)
    b = table([("k", "i4"), ("l", "i4"), ("a", "f8"), ("c", "i8")], n, rng.permutation(n) // 2)
    a["l"], b["l"] = rng.integers(0, 3, n), rng.integers(0, 3, n)
    for jointype in ("inner", "outer", "leftouter"):
        g.case("join_by", join_by, ["k", "l"], a, b, jointype=jointype)
        g.case("join_by", join_by, ["k"], a, b, jointype=jointype)

# --- unstructured -------------------------------------------------------------

# These get plain arrays and return the array itself, so that the shared memory counts.
UNIFORM = [SAME, np.dtype([("x0", "i4"), ("x1", "i4", (2,)), ("x2", "i4", (2, 2))]), MATRIX, np.dtype([("a", SAME), ("b", SAME)]), np.dtype([("x", "i4")]),
           np.dtype([("s", np.dtype([("p", "i4"), ("q", "i4")]), (3,))]), np.dtype([("x", ">i4"), ("y", ">i4")]), np.dtype([("x", ">i4"), ("y", "<i4")]),
           np.dtype({"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 8]}), np.dtype({"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [8, 4], "itemsize": 16}),
           np.dtype({"names": ["a", "b", "c"], "formats": ["i4"] * 3, "offsets": [0, 4, 12]}), np.dtype({"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [4, 4]}),
           np.dtype({"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 2]}), np.dtype({"names": ["a", "b"], "formats": ["i4", ("i4", (2,))], "offsets": [8, 0]}),
           np.dtype({"names": ["a", "b"], "formats": ["i4", ("i4", (2,))], "offsets": [0, 8]}), np.dtype([("a", "i4", (0,))]), np.dtype([("a", "i4", (1,)), ("b", "i4", (1, 1))]),
           np.dtype([("a", "S3"), ("b", "S3")]), np.dtype([("a", "S3"), ("b", "S4")]), np.dtype([("a", "U1"), ("b", "i4")]), np.dtype([("a", "V4"), ("b", "V4")]),
           np.dtype([("a", "M8[s]"), ("b", "M8[s]")]), np.dtype([("a", "?"), ("b", "?")]), np.dtype([("a", "?"), ("b", "i2")]), np.dtype([("a", "c16"), ("b", "f4")])]  # fmt: skip


def content(shape, dt):
    try:
        return filled(shape, dt)
    except (TypeError, ValueError):
        return np.zeros(shape, dt)


for dt in (*KINDS, *UNIFORM, TWICE):
    for a in (content(3, dt), content((2, 3), dt), content(4, dt)[::-2], content((2, 3), dt).T, content((), dt), content(0, dt)):
        g.case("structured_to_unstructured", rfn.structured_to_unstructured, a)
        g.case("structured_to_unstructured", rfn.structured_to_unstructured, a, copy=True)
        g.case("structured_to_unstructured", rfn.structured_to_unstructured, a, dtype=np.dtype("f8"))
    for dtype in ("i4", ">i4", "S4", "c8", "?"):
        for casting in ("no", "equiv", "safe", "same_kind", "unsafe"):
            g.case("structured_to_unstructured", rfn.structured_to_unstructured, content(3, dt), dtype=np.dtype(dtype), casting=casting)
    a = content(3, dt)
    for x in ({"rec": a}, M(a, None), M(a, None, None, True)):
        g.case("structured_to_unstructured_of", lambda x, **kw: out(rfn.structured_to_unstructured(build(x), **kw)), x)
        g.case("structured_to_unstructured_of", lambda x, **kw: out(rfn.structured_to_unstructured(build(x), **kw)), x, copy=True)
    if dt.names:
        g.case("structured_to_unstructured_of", lambda x, **kw: out(rfn.structured_to_unstructured(build(x), **kw)), M(a, mask_of(a)))
g.case("structured_to_unstructured", rfn.structured_to_unstructured, np.arange(3))

for dt in (*KINDS, *UNIFORM, TWICE, np.dtype("i4")):
    fields = [] if dt.names is None else rfn._get_fields_and_offsets(dt)
    n = sum(count for _, count, _ in fields)
    for m in {n, n + 1, 3}:
        for base in ("i4", "f8", "S2", ">i4"):
            values = filled((2, m), base)
            g.case("unstructured_to_structured", rfn.unstructured_to_structured, values, dt)
            g.case("unstructured_to_structured", rfn.unstructured_to_structured, values, dt, copy=True)
            if m == n and base in ("i4", "f8"):
                g.case("unstructured_to_structured", rfn.unstructured_to_structured, values[:, ::-1], dt)
                g.case("unstructured_to_structured", rfn.unstructured_to_structured, values[0], dt)
                for casting in ("no", "equiv", "safe", "same_kind"):
                    g.case("unstructured_to_structured", rfn.unstructured_to_structured, values, dt, casting=casting)
    g.case("unstructured_to_structured", rfn.unstructured_to_structured, filled((2, 3), "i4"), dt, names=["a"])
    g.case("unstructured_to_structured", rfn.unstructured_to_structured, filled((2, 3), "i4"), dt, align=True)
for a in (filled((2, 3), "i4"), filled((2, 2), "f8"), filled(3, "i2"), filled((2, 0), "i4"), np.array(5), filled((2, 3), "i4").T, filled((0, 2), "i4")):
    for names in (None, ["x", "y"], ["x", "y", "z"], ["x", "x"], [], ["x", "", "z"]):
        for align in (False, True):
            g.case("unstructured_to_structured", rfn.unstructured_to_structured, a, names=names, align=align)
    g.case("unstructured_to_structured", rfn.unstructured_to_structured, a, names=["x", "y", "z"], casting="no")
g.case("unstructured_to_structured", rfn.unstructured_to_structured, filled((2, 3), SAME), names=["x", "y", "z"])

FUNCS = {"mean": np.mean, "sum": np.sum, "max": np.max, "cumsum": np.cumsum, "sort": np.sort}


def apply_along_fields(name, a):
    return out(rfn.apply_along_fields(FUNCS[name], build(a)))


for name in FUNCS:
    for dt in (SAME, GAPS, np.dtype([("x", "f4"), ("y", "f8", (2,))])):
        g.case("apply_along_fields", apply_along_fields, name, filled(3, dt))
        g.case("apply_along_fields", apply_along_fields, name, filled((2, 3), dt))
g.case("apply_along_fields", apply_along_fields, "sum", np.arange(3))
g.case("apply_along_fields", apply_along_fields, "sum", filled(3, NONE))

if __name__ == "__main__":
    warnings.simplefilter("default")
    g.save()
    times.save()
