"""numpy.rec, numpy.ma.mrecords and numpy.lib.recfunctions with fields of objects and times."""

import sys
import warnings

import golden  # noqa: F401  (before numpy)
import numpy as np
from numpy import rec
from numpy.lib import recfunctions as rfn
from numpy.ma import mrecords as mrec
from record_values import M, Records, build, describe, describe_masked, steps

# Values for one field each: the first ones have the dtype, the other ones are converted.
KINDS = {
    "objects": [np.array([1, "two", None], "O"), np.array([2.5, (1, 2), b"x"], "O")],
    "times": [np.array(["2003", "NaT", "1969-12-31"], "M8[s]"), np.array([5, "NaT", -7], "m8[h]")],
}
NUMBERS = np.array([3, 4, 5], "i4")


def table(fields):
    """An array with one field for each array."""
    out = np.zeros(len(fields[0][1]), [(name, a.dtype) for name, a in fields])
    for name, a in fields:
        out[name] = a
    return out


def made(f):
    def run(*args, **kwargs):
        return describe(f(*args, **kwargs))

    return run


def out(x):
    return describe_masked(x, raw=False)


def helper(f, out=out):
    def run(*args, **kwargs):
        return out(f(*(build(a) for a in args), **kwargs))

    return run


def records(g, values):
    first, second = values
    a = table([("a", NUMBERS), ("b", first), ("c", second)])
    dtype = a.dtype
    for todo in (
        [], [("attr", "b")], [("get", "c")], [("get", 0)], [("get", 1), ("attr", "b")], [("get", 1), ("pprint",)], [("get", slice(None, None, 2))],
        [("copy",)], [("get", ["b", "c"])], [("reshape", (3, 1))], [("get", [2, 0])], [("get", np.array([True, False, True]))],
    ):  # fmt: skip
        g.case("steps", steps, a, todo, mutates=(0,))
    for todo in (
        [("set_attr", "b", first[::-1])], [("set_attr", "b", second)], [("set", "b", first[0])], [("set", 0, a[2])], [("set", slice(None), a[::-1])],
        [("get", 0), ("set_attr", "b", first[2])], [("get", 0), ("set", "c", second[1])], [("set_attr", "b", NUMBERS)], [("set_attr", "a", first)],
    ):  # fmt: skip
        g.case("steps", steps, a.copy(), todo, mutates=(0,))
    arrays = [NUMBERS, first, second]
    fromarrays, fromrecords, array = made(rec.fromarrays), made(rec.fromrecords), made(rec.array)
    g.case("fromarrays", fromarrays, arrays)
    g.case("fromarrays", fromarrays, arrays, dtype=dtype)
    g.case("fromarrays", fromarrays, arrays, names="x,y,z", titles=["X"])
    g.case("fromarrays", fromarrays, [first.reshape(3, 1), second.reshape(3, 1)])
    g.case("fromarrays", fromarrays, [first.tolist(), NUMBERS]) if first.dtype.char == "O" else None
    rows = [tuple(row) for row in zip(NUMBERS.tolist(), first.tolist(), second.tolist())]
    if first.dtype.kind != "M":  # datetime objects
        g.case("fromrecords", fromrecords, rows, dtype=dtype)
        g.case("fromrecords", fromrecords, rows, names="x,y,z")
        g.case("array", array, rows, dtype=dtype)
        g.case("fromrecords", fromrecords, [list(row) for row in rows], dtype=dtype)
    g.case("fromrecords", fromrecords, a)
    g.case("array", array, a)
    g.case("array", array, a, dtype=np.dtype([("x", dtype["b"]), ("y", dtype["c"]), ("z", "i8")])) if first.dtype.char == "O" else None
    g.case("array", array, a[1])
    g.case("array", array, a[0], dtype=dtype)
    g.case("array", array, bytes(99), dtype=dtype, shape=1)
    for f in ("fromstring", "fromarrays"):
        g.case(f, made(getattr(rec, f)), bytes(99) if f == "fromstring" else [first], formats=[dtype["b"]], shape=1)
    if first.dtype.char == "M":
        years = np.array((1, 2.0, "2003"), "<i4,<f8,<M8[Y]")
        g.case("array", array, years)
        g.case("array", array, (1, 2.0, "2003"), dtype=years.dtype)
        g.case("steps", steps, years, [("get", ())])
        g.case("steps", steps, years.reshape(1), [("get", 0), ("pprint",)])


def variable_strings(g):
    """Fields cannot have this dtype, but it can be converted."""
    variable = np.array(["a", "b", "c"], np.dtypes.StringDType())
    if g.topic.startswith("recfunctions"):
        g.case("append_fields", lambda x, *args, **kw: out(rfn.append_fields(x, *args, **kw)), np.arange(3), "n", variable, dtypes=[np.dtype("U1")])
    else:
        g.case("fromarrays", made(rec.fromarrays), [variable, NUMBERS], formats=["U1", "f4"])


def masked_records(g, values):
    first, second = values
    a = table([("a", NUMBERS), ("b", first), ("c", second)])
    mask = np.array([(0, 1, 0), (0, 0, 0), (1, 1, 1)], "?,?,?").astype([("a", "?"), ("b", "?"), ("c", "?")])
    from gen_mrecords import MASKED
    from gen_mrecords import steps as masked_steps

    x = M(a, mask, None, True)
    for todo in (
        [("attr", "b")], [("get", "c")], [("get", 0)], [("get", 1), ("attr", "b")], [("get", 0), ("attr", "b")], [("copy",)], [("filled",)],
        [("set", 0, a[1])], [("set", slice(None), a[::-1])], [("set_attr", "b", first[::-1])], [("set_attr", "c", MASKED)], [("set", "b", MASKED)],
        [("set", 1, MASKED)], [("set_attr", "b", M(first, np.array([True, False, False])))], [("get", 0), ("set_attr", "b", first[1])],
    ):  # fmt: skip
        g.case("steps", masked_steps, x, todo)
    b = M(first, np.array([True, False, True]))
    g.case("fromarrays", helper(mrec.fromarrays, describe_masked), [NUMBERS, b, second])
    g.case("fromarrays", helper(mrec.fromarrays, describe_masked), [NUMBERS, b, second], dtype=a.dtype)
    g.case("fromrecords", helper(mrec.fromrecords, describe_masked), a)
    g.case("fromrecords", helper(mrec.fromrecords, describe_masked), a, mask=mask)
    g.case("addfield", helper(mrec.addfield, describe_masked), M(rfn.drop_fields(a, "b"), None, None, True), b, "new")
    # Nobody knows the type of a column until it is converted.
    for text in (b"a,b\n2003,x\n2004,y\n", b"a,b\nx,2003-01-02\ny,2004-01-02\n"):
        vartypes = [a.dtype["b"], np.dtype("U10")]

        def fromtextfile(data, **kwargs):
            import io

            return describe_masked(mrec.fromtextfile(io.StringIO(data.decode()), **kwargs))

        g.case("fromtextfile", fromtextfile, text, delimiter=",", vartypes=vartypes)
        g.case("fromtextfile", fromtextfile, text, delimiter=",", vartypes=vartypes[::-1])


def functions(g, values):
    first, second = values
    a = table([("k", NUMBERS), ("b", first), ("c", second)])
    other = table([("k", np.array([5, 3])), ("b", first[:2]), ("d", second[1:])])
    mask = np.array([(0, 1, 0), (0, 0, 0), (0, 1, 1)], "?,?,?").astype([("k", "?"), ("b", "?"), ("c", "?")])
    masked = M(a, mask)
    nested = np.zeros(2, [("k", "i4"), ("n", [("b", first.dtype), ("c", second.dtype)])])
    nested["n"]["b"], nested["n"]["c"] = first[:2], second[1:]
    for x in (a, masked, {"rec": a}, nested):
        g.case("drop_fields", helper(rfn.drop_fields), x, ["k"])
        g.case("drop_fields", helper(rfn.drop_fields), x, ["b"])
        g.case("rename_fields", lambda x, names: out(rfn.rename_fields(build(x), dict(names))), x, [("b", "new")])
        g.case("repack_fields", helper(rfn.repack_fields), x, align=True)
        g.case("merge_arrays", helper(rfn.merge_arrays), [x, NUMBERS], flatten=True)
        g.case("merge_arrays", helper(rfn.merge_arrays), [x, NUMBERS], flatten=False, usemask=True)
        g.case("merge_arrays", helper(rfn.merge_arrays), [x, np.arange(5)], flatten=True, usemask=True)
        g.case("append_fields", lambda x, *args, **kw: out(rfn.append_fields(build(x), *(build(v) for v in args), **kw)), x, "new", NUMBERS)
        g.case("append_fields", lambda x, *args, **kw: out(rfn.append_fields(build(x), *(build(v) for v in args), **kw)), x, "new", first, usemask=False)
        g.case("stack_arrays", helper(rfn.stack_arrays), [x, a], usemask=False)
        g.case("stack_arrays", helper(rfn.stack_arrays), [x, other])
        for key in ("k", "b", None):
            g.case("find_duplicates", lambda x, **kw: out(rfn.find_duplicates(build(x), **kw)), x, key=key)
    for jointype in ("inner", "outer", "leftouter"):
        for usemask in (False, True):
            g.case("join_by", helper(rfn.join_by), "k", a, other, jointype=jointype, usemask=usemask)
        g.case("join_by", helper(rfn.join_by), "b", a, other, jointype=jointype)
    types = {"q": a.dtype["b"], "k": a.dtype["c"], "b": np.dtype("i4")}
    for dt in (np.dtype([("c", second.dtype), ("k", "f8")]), np.dtype([("b", first.dtype), ("q", "i4")]), np.dtype(list(types.items()))):
        g.case("require_fields", helper(rfn.require_fields), a, dt)
    same = np.array([(first[0], first[1]), (first[1], first[2])], [("x", first.dtype), ("y", first.dtype)])
    unstructured = rfn.structured_to_unstructured
    g.case("structured_to_unstructured", unstructured, same)
    g.case("structured_to_unstructured", unstructured, same, copy=True)
    g.case("structured_to_unstructured", unstructured, a)
    g.case("structured_to_unstructured", unstructured, a, dtype=np.dtype("O")) if first.dtype.char == "O" else None
    g.case("unstructured_to_structured", rfn.unstructured_to_structured, np.array([[first[0], first[1]]], first.dtype), names=["x", "y"])
    g.case("unstructured_to_structured", rfn.unstructured_to_structured, np.array([[1, 2], [3, 4]]), same.dtype)


if __name__ == "__main__":
    warnings.simplefilter("default")
    for kind, values in KINDS.items():
        for package, topic, make in (("lib", "rec", records), ("ma", "mrecords", masked_records), ("ma", "recfunctions", functions)):
            if not sys.argv[1:] or f"{topic}_{kind}" in sys.argv[1:]:
                g = Records(package, f"{topic}_{kind}", duplicates="skip")
                make(g, values)
                g.save()
    for package, topic in (("lib", "rec_strings"), ("ma", "recfunctions_strings")):
        if not sys.argv[1:] or topic in sys.argv[1:]:
            g = Records(package, topic)
            variable_strings(g)
            g.save()
