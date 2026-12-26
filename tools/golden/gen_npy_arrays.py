"""`.npy` files of all dtypes, layouts and format versions, written by NumPy, and what NumPy
reads from them and from damaged copies of them.
"""

import io
import os
import tempfile

import golden
from golden import *
import numpy as np
from numpy.lib import format as fmt

g = Golden("core", "npy_arrays", duplicates="skip")
WORK = tempfile.TemporaryDirectory()


def save(a):
    f = io.BytesIO()
    np.save(f, a)
    return f.getvalue()


def write(a, version):
    f = io.BytesIO()
    fmt.write_array(f, a, version)
    return f.getvalue()


def load(data):
    return np.load(io.BytesIO(data))


def load_file(data):
    """The same out of a real file, where some messages differ."""
    path = os.path.join(WORK.name, "x.npy")
    with open(path, "wb") as f:
        f.write(data)
    return np.load(path)


def both(data):
    g.case("load", load, data)
    g.case("load_file", load_file, data)


plain = [d for d in ALL_DTYPES if not d.hasobject]
fields = np.dtype
extra = [
    fields("S0"), fields("U0"), fields("V0"), fields("S1"), fields("V1"), fields(">U2"),
    fields([]),
    fields([("a", "i1")]),
    fields([("a", "i1"), ("b", "f8")], align=True),
    fields([("a", "i1"), ("b", "f8"), ("c", "u1")], align=True),
    fields({"names": ["a", "b"], "formats": ["<i2", ">f4"], "offsets": [3, 9], "itemsize": 17}),
    fields([(("a title", "a"), "i4"), ("b", "S3", (2, 1)), (("another", "c"), "U1")]),
    fields([("n", [("x", "f4"), ("m", [("y", "i1"), ("z", ">M8[D]")], (2,))]), ("o", "?")]),
    fields([("a", "V3"), ("b", "i2")]),
    fields([("", "i2"), ("x", "i2")]),
    fields([("name with space", "i2"), ("it's", "i2"), ('say "hi"', "i2"), ("tab\t", "i2")]),
    fields([("\u00e9", "i2")]),
    fields([("\u65e5\u672c", "i2"), ("\U0001f600", "u1")]),
    fields([("a", [], (2,)), ("b", "S0")]),
]
shapes = [(), (3,), (0,), (2, 3), (3, 1, 2), (2, 0, 3), (1, 1), (2, 1)]
for dtype in plain + extra:
    try:
        make = sample(dtype, (2, 3), g.rng) if dtype.itemsize else None
    except TypeError:
        make = None
    for shape in shapes:
        a = np.zeros(shape, dtype) if make is None else sample(dtype, shape, g.rng)
        if not dtype.itemsize:
            a = np.ndarray(shape, dtype)
        kinds = ["C", "F", "strided", "reversed", "transposed", "readonly"]
        if dtype.itemsize == 0 or dtype.names is not None:
            kinds = ["C", "F", "strided"]
        if dtype.itemsize == 17:
            kinds = ["C", "F"]  # else NumPy writes uninitialised memory between the fields
        if dtype.itemsize == 0:
            kinds = ["C"]
        for x in layouts(a, only=kinds):
            data = g.case("save", save, x)
            if data is not None and shape != (3, 1, 2):
                g.case("load", load, data)
    if dtype.itemsize:
        both(save(special(dtype).reshape(-1)))

# Overlapping and unordered fields cannot be described.
for d in [{"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [4, 0]},
          {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 2]}]:
    g.case("save", save, np.zeros(2, d))

# Object arrays: only the header is ours.
for a in [np.array([None]), np.zeros((2, 3), "O", order="F"), np.array([(1, None)], "i4,O")]:
    g.case("save_objects", lambda a: save(a)[:128], a)
    g.case("load", load, save(a))
for a in [np.array(["a", "bc"], StringDType()), np.zeros((2, 2), StringDType(na_object=None))]:
    g.case("save_objects", lambda a: save(a)[:128], a)

# Every version, asked for and chosen.
long = [(f"field_{i:04}_{'x' * 40}", "<f4") for i in range(1200)]
versions = [
    np.arange(6.0).reshape(2, 3),
    np.zeros((2, 2), [("\u00e9", "i2")]),
    np.zeros(2, [("\u65e5", "i2"), ("b", "S1")]),
    np.zeros(1, [("\u65e5\u672c", "i2"), ("a", "u1"), ("\u0101b", "i1")]),
]
for a in versions:
    for version in [None, (1, 0), (2, 0), (3, 0), (0, 0), (1, 1), (4, 0), (2, 1), (255, 255)]:
        data = g.case("write", write, a, version)
        if data is not None:
            both(data)
for names in [long, long[:-1] + [("\u65e5", "<f4")]]:
    a = np.zeros(1, names)
    for version in [None, (1, 0), (2, 0)]:
        g.case("write", write, a, version)

# The space for a longer axis.
for shape in [(1,), (10,), (12345678,), (0, 10**12), (10**12, 0), (3, 10**15, 0)]:
    for order in "CF":
        a = np.ndarray(shape, "S0" if 0 not in shape else "i4", order=order)
        g.case("write", write, a, None)

# Damaged files: shapes against data. Written with the shape as text.
def file(descr, shape, fortran=False, data=bytes(range(48))):
    head = f"{{'descr': {descr}, 'fortran_order': {fortran}, 'shape': {shape}, }}\n"
    return b"\x93NUMPY\x01\x00" + len(head).to_bytes(2, "little") + head.encode() + data


big = 2**63
many = [
    "(3,)", "(2,3)", "(-1,)", "(-1,-2)", "(-1,-1)", "(-3,)", "(100,)", "(2,-12)", "(24,)", "(25,)",
    f"({big - 1},)", f"({big},)", f"({big + 5},)", f"({2 * big},)", f"({2 * big},2)", f"({big},2)",
    f"({big},3)", f"({-big},)", f"({-big - 1},)", f"({2**32},{2**32})", f"(0,{2 * big})", "(0,-1)",
    "(-1,0)", "(0,-3)", f"({2**50},)", f"({2**62},)", f"(0,{2**62},8)", f"({2**62},0)", "(True,2)",
    "(True,)", "(False,)", "()", "(0,)", "(1,-1,24)", "(-24,-1)", f"({2**64 // 3 + 1},3)",
    "(True,-2)", "(True,-1,True)", "(False,3)", f"(True,{big})", f"(True,{big},0)", f"({big},True)",
    "(True,100)", f"(-1,{big - 1},{big})", f"({big - 1},{big})", f"(1024,{big})",
    "(" + "1," * 64 + ")", "(" + "1," * 65 + ")", "(" + "0," * 65 + ")",
]
for shape in many:
    for fortran in (False, True):
        both(file("'<i2'", shape, fortran))
for descr, shape in [
    ("'S0'", "(3,)"), ("'V0'", "(3,)"), ("'S'", "(2,2)"), ("'<U'", "()"), ("[]", "(3,)"),
    ("'V0'", "(0,)"), ("'V0'", f"({2**50},)"), ("('<i2',(2,))", "(3,)"), ("('<i2',(1,))", "(3,)"),
    ("('<i2',())", "(3,)"), ("('<i2',(0,))", "(0,)"), ("('<i2',(2,3))", "(0,)"), ("'O'", "(3,)"),
    ("'T'", "(3,)"), ("'S7'", "(100,)"), ("'S40'", "(2,)"), ("'S300000'", "(2,)"),
    ("('<i2',(2,))", "(300,)"), ("[('a','<i2',(2,)),('','|V2')]", "(8,)"), ("'<f8'", f"({2**50},)"),
    ("[('a','<i2',(2,)),('','|V2')]", "(9,)"), ("'?'", "(48,)"), ("'<M8[3ns]'", "(6,)"),
]:
    if shape == f"({2**50},)" and descr == "'V0'":
        g.case("load_shape", lambda d: load(d).shape, file(descr, shape))
        continue
    both(file(descr, shape))
good = save(np.arange(5, dtype="<i4"))
for n in [0, 3, 6, 7, 8, 9, 10, 50, 127, 128, 129, 131, 132, 147, 148]:
    both(good[:n])
both(good + b"more")
for change in [b"\x92NUMPY", b"\x93NUMPX", b"PK\x03\x04", b"PK\x05\x06"]:
    both(change + good[6:])

# Files of older versions of NumPy and Python, out of its test suite.
DATA = os.path.join(os.path.dirname(np.lib.__file__), "tests", "data")
for name in ["win64python2.npy", "python3.npy", "py2-objarr.npy", "py2-np0-objarr.npy",
             "py3-objarr.npy"]:
    with open(os.path.join(DATA, name), "rb") as f:
        both(f.read())

g.save()
