"""Memory maps: which array they give, and what is in the file afterwards."""

import io
import os
import tempfile

import golden
from golden import *
import numpy as np
from numpy.lib import format as fmt

g = Golden("core", "npy_memmap", duplicates="skip")
WORK = tempfile.TemporaryDirectory()
PATH = os.path.join(WORK.name, "x.bin")


def before(content):
    if os.path.exists(PATH):
        os.remove(PATH)
    if content is not None:
        with open(PATH, "wb") as f:
            f.write(content)


def after(m, write):
    """The map as an array, its strides, attributes, and the file once values are written."""
    if write is not None:
        m[...] = np.frombuffer(bytes([write]) * m.dtype.itemsize, m.dtype)[0]
    m.flush()
    a = np.array(m, order="K")
    with open(PATH, "rb") as f:
        data = f.read()
    # The kernel fills the last page with zeros, so only the end is of interest.
    return [a, list(m.strides), m.flags.writeable, m.offset, m.mode, len(data), data[-1000:]]


def with_path(fn):
    try:
        return fn()
    except OSError as e:
        raise type(e)(str(e).replace(PATH, "FILE")) from None


def memmap(content, dtype, mode, offset, shape, order, write):
    before(content)
    return with_path(lambda: after(np.memmap(PATH, dtype, mode, offset, shape, order), write))


def open_memmap(content, mode, dtype, shape, fortran_order, version, write):
    before(content)
    return with_path(lambda: after(
        fmt.open_memmap(PATH, mode, dtype, shape, fortran_order, version), write))


def load(content, mode):
    before(content)
    return with_path(lambda: after(np.load(PATH, mmap_mode=mode), None))


FILE = bytes(range(48))
PAGE = os.sysconf("SC_PAGE_SIZE")
LONG = bytes(i * 7 % 251 for i in range(2 * PAGE + 40))
for mode in ["r", "c", "r+", "w+", "readonly", "copyonwrite", "readwrite", "write"]:
    write = None if mode.startswith("r") and "w" not in mode and "+" not in mode else 7
    for shape in [None, 6, (6,), (2, 3), (0,), (0, 4), (), (3, 0, 2), (1, 1, 1)]:
        for order in "CF":
            for dtype in ["<i4", "u1"]:
                g.case("memmap", memmap, FILE, np.dtype(dtype), mode, 0, shape, order, write)
                if mode in ["r", "c", "r+", "w+"]:
                    g.case("memmap", memmap, FILE, np.dtype(dtype), mode, 8, shape, order, write)
    for content in [None, b"", b"a"]:
        for shape in [None, 0, 1, (0, 4), 3]:
            g.case("memmap", memmap, content, np.dtype("u1"), mode, 0, shape, "C", write)
for mode in ["r", "c", "r+", "w+"]:
    write = None if mode == "r" else 9
    for dtype in [">f8", "S5", "<U3", "M8[s]", "?", "<c16", "V6", "S0", "V0"]:
        for shape in [None, 2]:
            g.case("memmap", memmap, FILE, np.dtype(dtype), mode, 0, shape, "C", None)
    for dtype in [[("a", "<i2"), ("b", ">f4")], [("a", "<i2", (2,)), ("b", "S4")]]:
        for shape in [None, 2, (2, 2)]:
            g.case("memmap", memmap, FILE, np.dtype(dtype), mode, 0, shape, "F", write)
    for dtype in ["(2,)i2", "(2,3)u1"]:
        for shape in [None, 3, (2, 2)]:
            for order in "CF":
                g.case("memmap", memmap, FILE, np.dtype(dtype), mode, 0, shape, order, None)
    for offset in [0, 1, 3, 47, 48, 49, 100, PAGE - 1, PAGE, PAGE + 1, 2 * PAGE, 2 * PAGE + 40,
                   3 * PAGE, 3 * PAGE + 5]:
        for content in [FILE, LONG]:
            for shape in [None, 0, 1, 40, PAGE]:
                g.case("memmap", memmap, content, np.dtype("u1"), mode, offset, shape, "C", write)
    for shape in [(2**62, 8), (2**33, 2**33), (2**62,), (2**60, 0), (2**62, 2**62, 0)]:
        if mode in "rc":
            g.case("memmap", memmap, FILE, np.dtype("u1"), mode, 0, shape, "C", None)
    g.case("memmap", memmap, FILE, np.dtype("u1"), mode, 0, (1,) * 64, "C", None)
    g.case("memmap", memmap, FILE, np.dtype("(2,)u1"), mode, 0, (1,) * 64, "C", None)
    g.case("memmap", memmap, FILE, np.dtype("<i4"), mode, 3, None, "C", None)
    for dtype in [StringDType(), StringDType(coerce=False)]:
        for shape in [None, 1]:
            g.case("memmap", memmap, FILE, dtype, mode, 0, shape, "C", None)
for mode in ["x", "", "w", "rb", "R", "r'"]:
    g.case("memmap", memmap, FILE, np.dtype("u1"), mode, 0, None, "C", None)


def npy(a, version=None):
    f = io.BytesIO()
    fmt.write_array(f, a, version)
    return f.getvalue()


a = np.arange(6, dtype="<i4").reshape(2, 3)
files = [npy(a), npy(np.asfortranarray(a)), npy(a, (2, 0)), npy(a, (3, 0)), npy(a[:0]),
         npy(np.zeros((), ">f8")), npy(np.zeros(3, [("a", "i1"), ("b", "<f4")])), b"", b"abc",
         npy(a)[:-1], npy(a)[:-24], npy(a)[:60], b"\x93NUMPY\x01\x01" + npy(a)[8:],
         npy(np.zeros(1000, "u1")), npy(a) + b"more"]
# NumPy passes other names of modes on to `open` first, which only takes "readonly".
modes = ["r", "c", "r+", "readonly", "x"]
for content in files + [None]:
    for mode in modes:
        write = 5 if mode in ("c", "r+") else None
        if mode == "x" and content != files[0]:
            continue  # the port has no such value, so it cannot find other errors first
        g.case("open_memmap", open_memmap, content, mode, None, None, False, None, write)
        if content != b"abc":
            g.case("load", load, content, mode)


def shaped(descr, shape):
    head = f"{{'descr': {descr}, 'fortran_order': False, 'shape': {shape}, }}\n"
    return b"\x93NUMPY\x01\x00" + len(head).to_bytes(2, "little") + head.encode() + FILE


for descr, shape in [("('<i2',(2,))", "(3,)"), ("('<i2',(1,))", "(3,)"), ("('<i2',())", "(3,)"),
                     ("'O'", "(3,)"), ("'T'", "(3,)"), ("'S0'", "(3,)"), ("'<i2'", "(-1,)"),
                     ("'<i2'", "(-1,-2)"), ("'<i2'", "(100,)"), ("'<i2'", "()"), ("'S16'", "(3,)"),
                     ("'<i2'", "(" + "1," * 65 + ")"), ("'<i2'", "(" + "1," * 64 + ")")]:
    for mode in ["r", "r+", "c"]:
        g.case("open_memmap", open_memmap, shaped(descr, shape), mode, None, None, False, None, None)

for dtype in ["<f8", ">i2", "S3", "V0", "S0", [("a", "<i2"), ("b", "S1")]]:
    for shape in [(3,), (2, 2), (), (0,)]:
        for fortran in (False, True):
            g.case("open_memmap", open_memmap, None, "w+", np.dtype(dtype), shape, fortran, None,
                   3 if np.dtype(dtype).itemsize else None)
for version in [(1, 0), (2, 0), (3, 0), (9, 9)]:
    g.case("open_memmap", open_memmap, FILE, "w+", np.dtype("<f8"), (3,), False, version, 1)
g.case("open_memmap", open_memmap, None, "w+", np.dtype([("\u65e5", "i2")]), (3,), False, None, 1)
g.case("open_memmap", open_memmap, None, "w+", None, (3,), False, None, None)
g.save()
