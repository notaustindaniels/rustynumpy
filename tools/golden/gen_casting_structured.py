"""Golden files for casts of structured, subarray and void dtypes
(crates/core/tests/casting/structured.rs)."""

import itertools

from golden import GAP, Golden

import numpy as np

# Pairs of dtypes whose elements are filled with small numbers.
PAIRS = [
    # Same fields, other layout, order of names, titles.
    ("i4,f8", "i4,f8"),
    ("i4,f8", "i8,f4"),
    ("i4,f8", "f8,i4"),
    ("i4,f8", ">i4,>f8"),
    ("i4,f8", [("b", "i4"), ("a", "f8")]),
    ([("a", "i4"), ("b", "f8")], [("b", "i4"), ("a", "f8")]),
    ([(("t", "a"), "i4"), ("b", "u1")], [(("u", "a"), "i4"), ("b", "u1")]),
    ([("a", "u1"), ("b", "i4")], np.dtype([("a", "u1"), ("b", "i4")], align=True)),
    (np.dtype([("a", "u1"), ("b", "i4")], align=True), [("a", "u1"), ("b", "i4")]),
    (np.dtype([("a", "u1"), ("b", "i4")], align=True), np.dtype([("a", "u1"), ("b", "i4")], align=True)),
    (np.dtype([("a", "u1"), ("b", "i4")], align=True), np.dtype([("x", "u1"), ("y", "f4")], align=True)),
    ({"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [4, 0]}, "i4,i4"),
    ({"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 0]}, "i4,i4"),
    ("i4,i4", {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [2, 9], "itemsize": 16}),
    ("i4,i4", {"names": ["a", "b"], "formats": ["i4", "i2"], "offsets": [0, 1]}),
    ("S3,U2,V3", "S5,U1,V1"),
    ("S3,U2,V3", "U4,S2,V6"),
    ("?,c8,f2", "u1,c16,f8"),
    # One value into all fields and back.
    ("i4", "f8,S3,?"),
    ("i4", [("a", "f4"), ("b", [("c", "i2"), ("d", "c8", (2,))])]),
    ("c8", "c16,>c8"),
    ("U3", "S5,V4,U1"),
    ("V3", "V3,V5,V1"),
    ("i4", []),
    ([("a", ">i4")], "f8"),
    ([("a", [("b", [("c", "u2")])])], "i8"),
    ({"names": ["a"], "formats": ["i4"], "offsets": [3], "itemsize": 9}, "S4"),
    ([("a", "i4")], "V4"),
    ([("a", "i4")], "V2"),
    ([("a", "V4")], "V8"),
    ("V4", [("a", "V4")]),
    ([], []),
    ([("a", "i4"), ("b", "i4", (0,))], [("a", "i4"), ("b", "i8", (0,))]),
    # Subarrays.
    *[
        ([("a", "i2", s)], [("a", "f4", t)])
        for s, t in [
            ((3,), (3,)),
            ((1,), (3,)),
            ((1, 1), (2, 2)),
            ((3,), (1,)),
            ((3,), (2,)),
            ((3,), (5,)),
            ((2, 3), (3, 2)),
            ((3, 2), (2, 3)),
            ((2, 3), (2, 2, 3)),
            ((1, 3), (2, 3)),
            ((2, 1), (2, 3)),
            ((2, 1), (3, 3)),
            ((3,), (2, 3)),
            ((3,), (2, 4)),
            ((2, 3), (3,)),
            ((2, 3), (4,)),
            ((6,), (2, 3)),
            ((2, 3), (6,)),
            ((0,), (2,)),
            ((1,), (0,)),
            ((2, 0), (2, 0)),
            # NumPy writes past a buffer for ((2, 0), (0, 2)).
            ((4, 1, 2), (3, 1)),
        ]
    ],
    ([("a", "i2", (2, 3))], [("a", "i2", (2, 3))]),
    ([("a", "i2", (2, 3))], [("b", ">i2", (2, 3))]),
    ([("a", "i4", (2,))], [("a", "S2", (2,))]),
    ([("a", "i4", (2,))], [("a", "f8")]),
    ([("a", "i4")], [("a", "f8", (2, 2))]),
    ([("a", "i4", (2,))], "f8"),
    ("i4", [("a", "f8", (2, 2))]),
    ([("a", "i4,f4", (3,))], [("a", "f8,i2", (3,))]),
    ([("a", "i4,f4", (3,))], [("a", "f8,i2", (2, 2))]),
    ([("a", "i4", (1,))], [("a", "V4")]),
    ([("a", "V4")], [("a", "i4", (0,))]),
    # Not possible.
    ("i4,i4", "i4,i4,i4"),
    ("i4,i4", "i4"),
    ("i4,i4", "V8"),
    ([], "i4"),
    ("i4,i4", [("a", "i4,i4")]),
    ([("a", "i4,i4")], "i4,i4"),
    ([("a", "i4,i4,i4")], [("a", "i4,i4")]),
]

VOIDS = [b"12", b"-1", b"300", b"1+2j", b"1e40", b"1e400", b"9" * 20, b" 7 ", b"\0", b"0", b"1_0", b"\xff", b"1e-400",
         b"0x10", b"nan", b"12\0", b"1.5", b"'"]


def element(dtype, counter):
    """A nested list or tuple of small numbers."""
    if dtype.subdtype:
        base, shape = dtype.subdtype
        out = np.zeros(shape, object)
        for i in np.ndindex(*shape):
            out[i] = element(base, counter)
        return out.tolist() if all(shape) else np.zeros(shape, base)
    if dtype.names is not None:
        return tuple(element(dtype[n], counter) for n in dtype.names)
    v = next(counter)
    if dtype.kind == "V":
        return bytes((v + i) % 256 for i in range(dtype.itemsize))
    return dtype.type(str(v)) if dtype.kind in "SU" else v


def array(dtype, n):
    counter = itertools.cycle(range(1, 100))
    out = gaps(n, dtype)
    if out.dtype.names != ():
        for i in range(n):
            out[i] = element(out.dtype, counter)
    return out


def gaps(n, dtype):
    out = np.zeros(n, dtype)
    if out.itemsize:
        out.view(f"V{out.itemsize}")[...] = bytes([GAP]) * out.itemsize
    return out


def copyto(dst, src):
    """Bytes that belong to no field stay as they are, unless both dtypes are the same."""
    np.copyto(dst, src, casting="unsafe")


def astype(src, dtype):
    return src.astype(dtype)


def possible(src, dtype):
    return np.can_cast(src.dtype, dtype, casting="unsafe")


def main():
    g = Golden("core", "casting_structured", duplicates="skip")
    for a, b in PAIRS:
        for n in (3, 130):
            src = array(a, n)
            if not possible(src, b):
                g.case("possible", possible, src, np.dtype(b))
                break
            if n > 3 and src.itemsize > 16:
                continue
            g.case("copyto", copyto, gaps(n, b), src, mutates=0)
        else:
            g.case("copyto", copyto, gaps(6, b)[::-2], array(a, 3)[::-1], mutates=0)

    # Plain bytes.
    for data in VOIDS:
        src = np.frombuffer(data, f"V{len(data)}")
        for t in ("?", "i1", "u4", "L", "Q", "f2", ">f4", "f8", "c8", "c16", "S", "U", "S2", "U2", "V", "V1", "V30"):
            g.case("astype", astype, src, np.dtype(t))
    for t in ("?", "i4", "f8", "S", "U", "V", "V2"):
        g.case("astype", astype, np.zeros(2, "V0"), np.dtype(t))
        g.case("astype", astype, np.zeros(0, "V3"), np.dtype(t))
    numbers = ["i4", ">i4", "f2", ">f8", "c8", ">c16", "?", "S3", "U2", ">U2"]
    for t in numbers:
        src = np.array([0, 1, 2, 3]).astype(t)
        if t == "?":
            src = np.array([0, 1, 2, 255], "u1").view("?")
        for v in ("V", "V1", "V3", "V12", "V40"):
            g.case("astype", astype, src, np.dtype(v))
        g.case("astype", astype, src[::-3], np.dtype("V7"))

    # Errors and warnings of fields.
    for src, t in [
        (np.array([(1, "x")], "i4,S1"), "f8,i4"),
        (np.array([(1, "x"), (2, "3")], "i4,S1"), "S4,S4"),
        (np.array([(1e300, 1j)], "f8,c16"), "f4,f8"),
        (np.array([(1e300, 1j, 1j)], "f8,c16,c16"), "f8,f8,f4"),
        (np.array([1j]), "f8,f4"),
        (np.array([(np.nan,)], [("a", "f8")]), "i4"),
        (np.array(["1", "a"]), "i4,f4"),
    ]:
        g.case("astype", astype, src, np.dtype(t))
    g.save()


if __name__ == "__main__":
    main()
