"""Golden data for numpy.ma.mrecords."""

import io
import os
import re
import sys
import tempfile
import warnings

import golden
import numpy as np
from numpy import ma
from numpy.ma import mrecords as mrec
from record_values import M, Records, build, describe_masked, plain, plain_dtype

rng = np.random.default_rng(20)
MASKED = {"masked": None}
ABC = np.dtype([("a", "i4"), ("b", "f8"), ("c", "S3")])
TEXTS = np.dtype([("n", "U4"), ("x", "f4")])
NESTED = np.dtype([("a", "i4"), ("n", [("p", "i2"), ("q", "f4")])])
SHAPED = np.dtype([("a", "i4"), ("m", "f8", (2,))])
TITLED = np.dtype([(("A", "a"), "i4"), (("B", "b"), "f8")])
GAPS = np.dtype([("a", "i1"), ("b", "i4"), ("c", "i1")], align=True)
BIG = np.dtype([("a", ">i4"), ("b", ">f8")])
ONE = np.dtype([("a", "i8")])
NONE = np.dtype([])
KINDS = [ABC, TEXTS, NESTED, SHAPED, TITLED, GAPS, BIG, ONE]


def filled(shape, dtype):
    """Small different values."""
    dtype, n = np.dtype(dtype), int(np.prod(shape))

    def value(dt, i):
        if dt.subdtype:
            base, sh = dt.subdtype
            return np.array([value(base, i + k) for k in range(int(np.prod(sh)))], base).reshape(sh)
        if dt.names is not None:
            return tuple(value(dt[k], 3 * i + j) for j, k in enumerate(dt.names))
        if dt.kind in "SU":
            return "abcdefghij"[i % 10] * (1 + i % 3)
        if dt.kind == "V":
            return bytes([i % 200, 7]) + bytes(dt.itemsize - 2)
        return i % 100 + (0.5 if dt.kind in "fc" else 0)

    a = np.zeros(n, dtype)
    for i in range(n):
        a[i] = value(dtype, i + 1)
    return a.reshape(shape)


def mask_of(a, p=0.3):
    dt = ma.make_mask_descr(a.dtype)
    m = np.zeros(a.shape, dt)
    m.view("?")[...] = rng.random(m.view("?").shape) < p
    return m


def X(dtype, shape=3, fill=None, p=0.3, records=True):
    a = filled(shape, dtype)
    return M(a, mask_of(a, p) if a.ndim else None, fill, records)


# --- steps on records ---------------------------------------------------------


def step(x, op, *args):
    args = [build(a) for a in args]
    if op == "attr":
        value = getattr(x, args[0])
        # A single valid element comes as a Python object.
        dtype = x.dtype.fields[args[0]][0]
        return value if isinstance(value, np.ndarray) or dtype.kind == "V" else np.array(value, dtype)
    if op == "set_attr":
        setattr(x, *args)
        return x
    if op == "get":
        return x[args[0]]
    if op == "set":
        x[args[0]] = args[1]
        return x
    if op == "view":
        return x.view(*args)
    if op == "copy":
        return x.copy()
    if op == "harden":
        x.harden_mask()
        return x
    if op == "soften":
        x.soften_mask()
        return x
    if op == "set_mask":
        x.mask = args[0]
        return x
    if op == "set_fieldmask":
        x.fieldmask = args[0]
        return x
    if op == "set_fill_value":
        x.fill_value = args[0]
        return x
    if op == "attr_set":  # a field shares its mask with the records
        getattr(x, args[0])[args[1]] = args[2]
        return x
    if op == "field_set":
        x[args[0]][args[1]] = args[2]
        return x
    if op == "attr_set_mask":
        getattr(x, args[0]).mask = args[1]
        return x
    if op == "field_set_mask":
        x[args[0]].mask = args[1]
        return x
    if op == "recordmask":
        return np.asarray(x.recordmask)
    if op == "len":
        return len(x)
    if op == "records":
        return x._data
    if op == "fieldmask":
        return plain(x._fieldmask)
    if op == "hard":
        return int(x._hardmask)
    if op == "filled":
        return plain(x.filled(*args))
    if op in ("str", "repr", "tolist"):
        return {"str": str, "repr": repr, "tolist": lambda x, *a: x.tolist(*a)}[op](x, *args)
    raise ValueError(op)


def steps(x, todo):
    """The result of every step, which the next one starts from, and what it did to `x`."""
    x = current = build(x)
    out = []
    for op, *args in todo:
        try:
            current = step(current, op, *args)
            result = describe_masked(current) if op != "tolist" else current
        except Exception as e:
            name = golden._exception_name(e)
            if name is None:
                raise
            result = ("error", name, str(e.args[0] if isinstance(e, KeyError) else e))
        out.append((result, describe_masked(x)))
        if not isinstance(current, mrec.MaskedRecords) and op not in ("str", "repr"):
            break
    return out


def main(g):
    def run(x, *todo):
        fields = x["data"].dtype.fields
        if not any(op == "set_attr" and args[0] not in fields for op, *args in todo):
            # Python objects get a new attribute for other names.
            g.case("steps", steps, x, [tuple(t) for t in todo])

    indices = [0, -1, 5, slice(1, None), slice(None, None, -1), slice(3, 3), [2, 0], np.array([True, False, True]), Ellipsis, None,
               ["a", "b"], ["b"], (0,), (0, 0), ()]  # fmt: skip
    for dt in KINDS:
        names = list(dt.names)
        titles = [dt.fields[n][2] for n in names if len(dt.fields[n]) == 3]
        for fill in (None, tuple(filled(1, dt)[0])):
            if dt in (NESTED, SHAPED) and fill is not None:
                fill = None if dt is SHAPED else (7, (8, 9.5))
            x = X(dt, fill=fill)
            for name in [*names, *titles, "zz"]:
                run(x, ("attr", name))
                run(x, ("get", name))
                for i in (0, 1, 2, -1):
                    run(x, ("get", i), ("attr", name))
                    run(x, ("get", i), ("get", name))
                run(x, ("set_attr", name, MASKED))
                run(x, ("set", name, MASKED), ("set", name, MASKED), ("attr", name))
                run(x, ("get", 1), ("set_attr", name, MASKED), ("attr", name))
                run(x, ("get", 1), ("set", name, MASKED), ("get", name))
                for value in (1, 2.5, "7", [1, 2, 3], [1, 2], M(np.array([1, 2, 3]), np.array([True, False, True])),
                              M(np.array([1, 2, 3]), None), np.array([4.5, 5.5, 6.5]), (1, 2)):  # fmt: skip
                    run(x, ("set_attr", name, value))
                    run(x, ("set", name, value))
                run(x, ("harden",), ("set_attr", name, 1), ("set", name, 1))
            for i in indices:
                run(x, ("get", i))
                run(x, ("set", i, MASKED), ("copy",))
                run(x, ("get", i), ("set", (), MASKED))
            for value in (0, tuple(filled(3, dt)[2]), X(dt), filled(3, dt), [tuple(filled(3, dt)[2])] * 3, M(filled((), dt), None)):
                if dt is SHAPED and isinstance(value, (tuple, list)):
                    continue
                for i in (0, slice(1, None), slice(None), [0, 2]):
                    run(x, ("set", i, value))
            run(x, ("harden",), ("hard",))
            run(x, ("harden",), ("copy",), ("hard",))
            run(x, ("harden",), ("view",), ("hard",))
            run(x, ("harden",), ("get", slice(1, None)), ("hard",))
            run(x, ("harden",), ("soften",), ("hard",))
            run(x, ("harden",), ("set", 0, MASKED), ("set", 1, tuple(filled(3, dt)[2])))
            run(x, ("harden",), ("set_mask", True), ("soften",), ("set_mask", False))
            for op in ("copy", "view", "len", "records", "fieldmask", "filled"):
                run(x, (op,))
                run(x, ("get", 1), (op,))
                run(x, ("get", slice(1, 1)), (op,))
            run(x, ("filled", 3))
            for m in (True, False, [1, 0, 1], [0, 1], mask_of(filled(3, dt)), np.array(1), [tuple([True] * len(names))] * 3, MASKED):
                if dt in (NESTED, SHAPED) and isinstance(m, list) and isinstance(m[0], tuple):
                    continue
                run(x, ("set_mask", m))
                run(x, ("set_fieldmask", m), ("copy",))
            run(x, ("set_fill_value", 3), ("get", names[0]))
            run(x, ("set_fill_value", 3), ("attr", names[-1]))
            run(x, ("set_fill_value", 3), ("copy",))
            run(x, ("set_fill_value", 3), ("view",), ("set_fill_value", 4))
            other = np.dtype([(n + "_", plain_dtype(dt.fields[n][0])) for n in names])
            for view in (other, np.dtype(f"V{dt.itemsize}"), np.dtype("i1"), np.dtype([("z", "i1")]), np.dtype([("z", f"V{dt.itemsize}")])):
                run(x, ("view", view))
    for shape in ((2, 3), (), (0,), (2, 0)):
        x = X(ABC, shape)
        for todo in ("a", 0, (0, 1), slice(1), (slice(None), 1), ()):
            run(x, ("get", todo))
        for name in "abc":
            run(x, ("attr", name))
            run(x, ("set_attr", name, 5))
            run(x, ("set_attr", name, MASKED))
        run(x, ("len",))
        run(x, ("copy",))

    # --- constructor ----------------------------------------------------------
    def new(shape, mask=ma.nomask, **kwargs):
        x = mrec.MaskedRecords(shape, mask=build(mask), **kwargs)
        # Without a mask and with keep_mask=False, NumPy leaves a tuple there.
        if isinstance(x._mask, tuple):
            x._mask = np.zeros(x.shape, ma.make_mask_descr(x.dtype))
        return describe_masked(x) | {"flags": (x._hardmask, x._sharedmask, x._fill_value is None)}

    buf = filled(12, "i4").tobytes()
    two = np.dtype("i4,f4")
    masks = [ma.nomask, 1, True, [1, 0], np.array([1, 0]), np.array([True, False, True]), np.array(True), np.array([1]), np.array([]), [],
             np.array([(1, 0), (0, 1)], "?,?"), np.array([[(1, 0), (0, 1)]], "?,?"), np.array([[1, 0]]), np.array([[1, 0], [0, 1]]),
             np.array([(1, 0), (0, 1)], "i4,i4"), np.array([(1, 0)], "?,?"), M(np.array([1, 0]), np.array([True, True]))]  # fmt: skip
    for shape in (2, (2,), (1, 2), (2, 1), ()):
        for mask in masks:
            for kw in ({}, {"copy": True}, {"keep_mask": False}, {"keep_mask": False, "copy": True}):
                kw = kw | ({} if mask is ma.nomask else {"mask": mask})
                g.case("new", new, shape, dtype=two, buf=buf, **kw)
    g.case("new", new, 2, formats="i2,i4", names="a,b", titles=["A"], byteorder=">", aligned=True, buf=buf, offset=4)
    g.case("new", new, 2, dtype=two, buf=buf, strides=(16,), hard_mask=True, fill_value=(1, 2))
    g.case("new", new, 2, dtype=two, buf=buf, fill_value=(1, 2), mask=np.array([1, 0]))
    g.case("new", new, 20, dtype=two, buf=buf)
    g.case("new", new, 2, buf=buf)
    g.case("new", new, 3, dtype=np.dtype("i4"), buf=buf)
    g.case("new", new, 3, dtype=np.dtype("i4"), buf=buf, mask=np.array([1, 0, 1]), keep_mask=False)

    # --- views of other arrays --------------------------------------------------
    def view(x):
        x = build(x)
        y = x.view(mrec.MaskedRecords)
        return describe_masked(y), y._fill_value is None

    for dt in KINDS:
        g.case("view", view, filled(3, dt))
        g.case("view", view, X(dt, records=False))
        g.case("view", view, {"rec": filled(3, dt)})

    for dt in (ABC, TEXTS, TITLED, SHAPED, NESTED, GAPS):
        x = X(dt)
        run(x, ("recordmask",))
        run(x, ("get", slice(1, None)), ("recordmask",))
        run(x, ("get", 1), ("recordmask",))
        run(x, ("harden",), ("recordmask",))
        for name in dt.names:
            for way in ("attr", "field"):
                if way == "attr" and dt[name].names:
                    continue
                for i, value in ((0, MASKED), (0, 1), (slice(None), MASKED), (slice(1, None), 7), ([0, 2], M(np.array([1, 2]), np.array([True, False])))):
                    run(x, (way + "_set", name, i, value))
                    run(x, ("harden",), (way + "_set", name, i, value))
                    run(x, ("get", slice(None, None, 2)), (way + "_set", name, i, value))
                for m in (True, False, [1, 0, 1], MASKED, np.array([False, True, False])):
                    run(x, (way + "_set_mask", name, m))
                    run(x, ("harden",), (way + "_set_mask", name, m))

    # --- fromarrays -------------------------------------------------------------
    def fromarrays(arrays, **kwargs):
        try:
            return describe_masked(mrec.fromarrays(build(arrays), **kwargs))
        except TypeError as e:
            if not any(isinstance(a, dict) and a.get("records") for a in arrays):
                raise
            # Masked records are not marked as such in this message.
            raise TypeError(re.sub(r"dtype\(\(numpy.record, (.*?)\)\) to", r"dtype(\1) to", str(e))) from None

    x1 = M(np.array([1, 2, 3]), np.array([True, False, False]))
    x2 = M(np.array([1.5, 2.5, 3.5]), np.array([False, True, True]), 7.5)
    x3 = np.array(["a", "bb", "ccc"])
    two_d = M(np.arange(4).reshape(2, 2), np.array([[True, False], [False, True]]))
    lists = [[x1, x2, x3], (x1, x3), [x1, [1, 2, 3], x3], [x1, M(np.array([1, 2]), None)], [two_d, two_d], [two_d, x3[:2]], [], [x1],
             [X(ABC), x1], [X(ABC, records=False), np.arange(3)], [M(np.array(5), np.array(True)), np.array(6)], [np.array(1), np.array(2)],
             [M(np.zeros(0), None), np.zeros(0, "i4")], [X(NESTED)], [{"rec": filled(3, ABC)}, x1], [MASKED, 1], [[MASKED], [1]],
             [np.zeros((3, 0)), np.zeros((3, 0))], [M(np.arange(6).reshape(3, 2), np.array([[1, 0], [0, 1], [1, 1]], "?")), np.arange(3)]]  # fmt: skip
    for arrays in lists:
        for kw in ({}, {"names": "x,y"}, {"fill_value": (1, 2, "z")}, {"formats": "f4,U3,S2"}, {"dtype": np.dtype("i4,f8")}, {"shape": (3,)},
                   {"formats": "2i8,i4"}, {"dtype": np.dtype("i8,f8,U3"), "fill_value": (9, 9.5, "n/a")}, {"titles": ["T"], "aligned": True, "byteorder": ">"}):  # fmt: skip
            g.case("fromarrays", fromarrays, arrays, **kw)

    # --- fromrecords ------------------------------------------------------------
    def fromrecords(records, **kwargs):
        kwargs["mask"] = build(kwargs.get("mask", ma.nomask))
        if kwargs["mask"] is None:
            del kwargs["mask"]
        return describe_masked(mrec.fromrecords(build(records), **kwargs))

    rows = [(1, 2.5, "a"), (3, 4.5, "bb"), (5, 6.5, "c")]
    sources = [rows, [list(r) for r in rows], filled(3, ABC), {"rec": filled(3, ABC)}, X(ABC), X(ABC, records=False), X(ABC, fill=(9, 9.5, "zz")), X(NESTED),
               X(TITLED, records=False), X(TEXTS), filled((2, 3), ABC), X(ABC, (2, 3)), [], filled(0, ABC), filled((), ABC), [(1, 2.5, "a")],
               np.arange(3), M(np.arange(3), np.array([True, False, False])), M(np.arange(3), None), np.arange(6).reshape(2, 3)]  # fmt: skip
    masks = [None, True, [True, False, True], [(1, 0, 1), (0, 0, 0), (1, 1, 1)], np.array([(1, 0, 1), (0, 0, 0), (1, 1, 1)], "?,?,?"),
             [[1, 0, 1], [0, 0, 0], [1, 1, 1]], [1, 0], np.array([[1, 0], [0, 1]]), np.array([(1, 0)], "?,?"), [], MASKED]  # fmt: skip
    for records in sources:
        for mask in masks:
            g.case("fromrecords", fromrecords, records, **({} if mask is None else {"mask": mask}))
        for kw in ({"names": "x,y,z"}, {"formats": "f4,i8,U3"}, {"dtype": np.dtype("f8,f4,S1")}, {"fill_value": (1, 2, "x")}, {"fill_value": 4},
                   {"dtype": np.dtype("i4,f8,S2"), "mask": [1, 0, 1], "fill_value": (1, 2.5, "x")}, {"shape": (3, 1)}, {"byteorder": ">", "aligned": True},
                   {"titles": ["X", "Y", "Z"]}):  # fmt: skip
            g.case("fromrecords", fromrecords, records, **kw)

    # --- addfield ---------------------------------------------------------------
    def addfield(x, new, *name):
        return describe_masked(mrec.addfield(build(x), build(new), *name))

    for dt in (ABC, TEXTS, TITLED, BIG, ONE):
        for fill in (None, tuple(filled(1, dt)[0])):
            x = X(dt, fill=fill)
            for new in (x1, x2, x3, [1, 2, 3], 5, [1, 2], MASKED, X(ABC), M(np.arange(3), None), np.arange(6).reshape(3, 2), two_d):
                for name in ((), ("new",), ("a",), ("_mask",), ("f1",), ("",), (None,)):
                    g.case("addfield", addfield, x, new, *name)
    for shape in ((2, 3), (), (0,)):
        g.case("addfield", addfield, X(ABC, shape), 5, "new")
        g.case("addfield", addfield, X(ABC, shape), [1, 2, 3], "new")

    # The masks of such fields go wrong in NumPy.
    def addfield_data(x, new):
        out = mrec.addfield(build(x), new)._data
        for dt, offset, *_ in out.dtype.fields.values():
            if dt.char == "V" and dt.names is None and dt.subdtype is None:
                out.getfield(dt, offset)[...] = np.zeros((), dt)  # padding, which is not initialised
        return describe_masked(out)

    for dt in (SHAPED, NESTED, GAPS):
        for new in (np.arange(3), np.array(["a", "b", "c"]), filled(3, ABC)):
            g.case("addfield_data", addfield_data, X(dt), new)

    # --- fromtextfile -----------------------------------------------------------
    def fromtextfile(data, **kwargs):
        # Files by name give the same as this.
        file = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8")
        return describe_masked(mrec.fromtextfile(file, **kwargs))

    texts = [
        "\n#\n'One (S)','Two (I)','Three (F)','Four (M)','Five (-)','Six (C)'\n'strings',1,1.0,'mixed column',,1\n"
        "'with embedded \"double quotes\"',2,2.0,1.0,,1\n'strings',3,3.0E5,3,,1\n'strings',4,-1e-10,,,1\n",
        "a b c\n1 2.5 x\n3 4.5 y\n", "a,b,c\n1,2.5,x\n3,4.5,y\n", "a,b,c\n1,2.5,x\n3,4.5", "a,b,c # names\n1,2.5,x\n", "a,b\n",
        "a,b\n1,2\n\n3,4\n", "a,b\r\n1,2\r\n3,4\r\n", "a,b\r1,2\r3,4\r", "a,b\n1,2\n# 5,6\n3,4\n", "a,b\n1_000,1+2j\n5,3j\n", "a,b,c\n1,-99,3\n-99,5,6\n",
        "a,b,c\n,2,3\n4,,6\n", "a,b\n1,2,3\n4,5,6\n", "a,b,c\n1,2\n3,4\n", "a,a\n1,2\n", "a,b\n\u0663,inf\n4,nan\n", "\u00e9,\u4e2d\n1,x\u4e2d\n", "x\ny\na;b\n1;2\n",
        "% c\na;b\n1;2\n% d\n3;4\n", "a,b\n x , 2 \n y ,3\n", "a,b\n0x10,1e5\n", "a,b\n  \n1,2\n", "a b\n  \n", "a\tb\n1\t2\n", "a::b\n1::2\n3::4\n", "a,b\n1,2\n3",
        "#,a\nb,c\n1,2\n", "a,,b\n1,2,3\n", "a,b\n99999999999999999999,1\n2,3\n", "a,b\n1.5,x\ny,z\n",
    ]  # fmt: skip
    options = [
        {}, {"delimiter": ","}, {"delimiter": ";"}, {"delimiter": ",", "missingchar": "-99"}, {"delimiter": ",", "varnames": ["u", "v", "w"]},
        {"delimiter": ",", "vartypes": ["f8", "f8", "U5"]}, {"delimiter": ",", "vartypes": ["f8", "U3"]}, {"delimiter": ",", "vartypes": ["i1", "c8", "S2"]},
        {"delimiter": ";", "commentchar": "%"}, {"delimiter": "::"}, {"delimiter": ""}, {"delimiter": ",", "varnames": ["u"]}, {"delimiter": ",", "missingchar": "x"},
        {"delimiter": ",", "commentchar": "%%"},
    ]  # fmt: skip
    for text in texts:
        for kw in options:
            if not_endless(text, kw):
                kw = {k: [np.dtype(t) for t in v] if k == "vartypes" else v for k, v in kw.items()}
                g.case("fromtextfile", fromtextfile, text.encode(), **kw)
    for data in (b"a,b\n1,\xff\n", b"a,b\n1,\xe4\xb8\n", b"a,b\n1,\xe4\xb8", b"a,b\n\xed\xa0\x80,1\n", b"\xf5a,b\n", b"a,b\n1,\xc3"):
        g.case("fromtextfile", fromtextfile, data, delimiter=",")

    def openfile(data):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
        try:
            with mrec.openfile(f.name) as file:
                return file.read()
        finally:
            os.unlink(f.name)

    for data in (b"\\x00\n", b"abc\nd", b"", b"\\", b"\\y", b"x\\x", b"\\\nx"):
        g.case("openfile", openfile, data)


def not_endless(text, kw):
    """NumPy reads the end of the file again and again if no line has several names."""
    comment, delimiter = kw.get("commentchar", "#"), kw.get("delimiter")
    if delimiter == "":
        return True
    return any(len(line[: line.find(comment)].strip().split(delimiter)) > 1 for line in io.StringIO(text, newline=None))


def texts(g):
    def run(x, *todo):
        g.case("steps", steps, x, [tuple(t) for t in todo])

    for dt in KINDS:
        for shape in (3, 1, 0, (), (2, 3), (1, 1)):
            for fill in (None, 3):
                x = X(dt, shape, fill)
                run(x, ("str",))
                run(x, ("repr",))
                run(x, ("tolist",))
                run(x, ("tolist", 3))
        for i in range(3):
            for op in ("str", "repr", "tolist"):
                run(x := X(dt), ("get", i), (op,))
    wide = np.dtype([("name", "U3"), ("long_field_name", "f8"), ("t", "?"), ("z", "c16"), ("half", "f2"), ("u", "u1"), ("v", "V2"), ("s", "S2")])
    for n in (1, 2, 3, 1100):
        a = filled(n, wide)
        if n < 10:
            a["long_field_name"][:1] = 1e20
            a["half"][-1] = np.nan
        for p in (0, 0.5, 1):
            x = M(a, mask_of(a, p), None, True)
            run(x, ("str",))
            run(x, ("repr",))
            if n < 10:
                run(x, ("tolist",))
                run(x, ("get", 0), ("str",))
                run(x, ("get", 0), ("repr",))


if __name__ == "__main__":
    np.set_printoptions(legacy=False)
    warnings.simplefilter("default")
    for topic, make in (("mrecords", main), ("mrecords_text", texts)):
        if not sys.argv[1:] or topic in sys.argv[1:]:
            g = Records("ma", topic, duplicates="skip")
            make(g)
            g.save()
