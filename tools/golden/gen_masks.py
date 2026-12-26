"""Functions on masks and fill values of numpy.ma that take no masked array, or give none."""

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, describe, describe_mask, resolve
from numpy import ma

g = golden.Golden("ma", "masks", duplicates="skip")
AB = np.dtype([("a", "i4"), ("b", "f8")])
NESTED = np.dtype([("a", "i2"), ("n", [("x", "f4"), ("y", "S2")]), ("s", "f8", (2,))])
TITLES = np.dtype({"names": ["a", "b"], "formats": ["i4", "f8"], "titles": ["A", None], "offsets": [3, 9]})
DTYPES = [np.dtype(d) for d in "?bBhHiIlLqQefdgFDGSUV"] + [
    np.dtype(d)
    for d in (
        "S3", "U2", "V5", ">i4", ">c8", "M8[ns]", "m8[D]", "M8[10s]", "M8", "m8", ">M8[us]", "m8[as]", "O",
        AB, NESTED, TITLES, (AB, (2,)), ("i4", (2, 3)), [("u", "U2"), ("v", "?"), ("w", "u1"), ("f", "f2")],
[("n", NESTED, (2,)), ("c", ">c8")], [("q", "S1", (3,))],
    )  # fmt: skip
]
# NumPy fills these with a part of the address of an object.
VOIDS = [np.dtype("V3"), np.dtype([("v", "V3"), ("i", "i4")])]


def mask_or_self(a):
    return ma.mask_or(a, a)


MASKS = (ma.getmask, ma.make_mask, ma.mask_or, mask_or_self)

REGS = {
    "x": ma.array([1.5, 2, 3], mask=[1, 0, 0]),
    "none": ma.array([0, 5]),
    "false": ma.array([0, 5], mask=[0, 0]),
    "ab": ma.array(np.array([(1, 2.5), (0, 0)], AB), mask=[(1, 0), (0, 0)]),
    "b": ma.array([True, False, False], mask=[0, 1, 0]),
    "one": ma.array(3, mask=True),
}


def call(f):
    """The arguments name the arrays of REGS, of which the test has copies."""

    def run(*args, **kwargs):
        args = [resolve(REGS, a) for a in args]
        kwargs = {k: resolve(REGS, v) for k, v in kwargs.items()}
        result = f(*args, **kwargs)
        return describe_mask(result) if f in MASKS else describe(result)

    return run


def case(name, f, *args, **kwargs):
    g.case(name, call(f), *args, **kwargs)


for d in DTYPES:
    case("make_mask_descr", ma.make_mask_descr, d)
    if not any(v == d for v in VOIDS):
        case("default_fill_value", ma.default_fill_value, d)
        if d.subdtype is None or d.subdtype[0].names is None:
            case("minimum_fill_value", ma.minimum_fill_value, d)
            case("maximum_fill_value", ma.maximum_fill_value, d)
case("default_fill_value", ma.default_fill_value, np.dtype([("t", "M8[D]"), ("d", "m8[s]")]))
case("minimum_fill_value", ma.minimum_fill_value, np.dtype([("d", "m8[s]")]))
for x in (np.zeros(2, "i2"), R("x"), R("ab"), MASKED, 5, 2.5, "text", np.float32(1)):
    case("default_fill_value", ma.default_fill_value, x)
    case("minimum_fill_value", ma.minimum_fill_value, x)
    case("maximum_fill_value", ma.maximum_fill_value, x)

F = np.asfortranarray(np.array([[1, 0, 0], [0, 0, 1]], bool))
BITS = np.array([(1, 0), (0, 0)], "?,?")
BITS_AB = ma.make_mask_none(2, AB)
INPUTS = [
    True, False, 0, 3, 2.5, 1j, "a", b"", NOMASK, MASKED, R("x"), R("none"), R("false"), R("ab"), R("b"), R("one"),
    [0, 1], [0, 0], [], [[1, 0], [0, 0]], L(0, MASKED), L(R("x"), [1, 2, 3]), np.array([1.5, 0]), np.array([0, 0], bool),
    np.array([1, 0], bool), np.zeros((2, 0), bool), F, F[:, ::2], BITS, BITS_AB, np.bool(True), np.bool(False),
    np.int8(0), np.array(True), np.zeros(3, AB), MASK("x"), MASK("ab"), DATA("x"), ["a", ""], (0, 1), np.array([b"", b"x"]),
]  # fmt: skip
for x in INPUTS:
    for name in ("getmask", "getmaskarray", "is_mask", "is_masked", "getdata"):
        case(name, getattr(ma, name), x)
    # NumPy takes text apart, without an end.
    text = type(x) not in (dict, tuple) and np.asarray(x).dtype.kind in "SU"
    if x is not NOMASK and not text:
        case("flatten_mask", ma.flatten_mask, x)
    for kwargs in ({}, {"copy": True}, {"dtype": np.dtype("f8")}, {"dtype": AB}, {"dtype": np.dtype("?,?")}):
        case("make_mask", ma.make_mask, x, **kwargs)
        case("make_mask", ma.make_mask, x, shrink=False, **kwargs)
# Pairs of masks with equal and with different shapes and dtypes.
MORE = [
    np.array([1, 1, 0], bool), np.array([[1], [0]], bool), np.zeros((2, 2), "?,?"), np.array([0, 0, 1]), np.zeros(3, bool),
    np.array([(1, (0, 1), (1, 0)), (0, (0, 0), (0, 1))], ma.make_mask_descr(NESTED)),
    np.array([(0, (1, 1), (1, 1)), (0, (0, 0), (0, 1))], ma.make_mask_descr(NESTED)),
]
for a in INPUTS + MORE:
    for b in INPUTS + MORE:
        # Without a dtype on either side there is nothing to compare: a few such pairs are enough.
        plain = [v for v in (a, b) if type(v) not in (dict, np.ndarray, np.bool)]
        if len(plain) == 2 and not all(type(v) in (list, bool) for v in plain):
            continue
        twice = a is MASKED and isinstance(b, dict) and "list" in b  # the list is converted twice
        if not twice and not (a is b and type(a) is dict):  # the latter gives the masked array itself
            case("mask_or", ma.mask_or, a, b)
for a in (F, BITS, NOMASK, np.zeros(2, bool)):
    for b in (F, F.copy(), F * False, BITS, NOMASK, False, np.zeros(2, bool)):
        for kwargs in ({"shrink": False}, {"copy": True}, {"copy": True, "shrink": False}):
            case("mask_or", ma.mask_or, a, b, **kwargs)
for a in (np.zeros(2, bool), np.array([1, 0], bool), BITS):
    case("mask_or", mask_or_self, a)
for shape in ((), 3, (2, 3), (0, 2)):
    case("make_mask_none", ma.make_mask_none, shape)
    for d in (np.dtype("f8"), AB, NESTED):
        case("make_mask_none", ma.make_mask_none, shape, d)
for d in (NESTED, np.dtype([("n", NESTED, (2,)), ("c", "?")]), np.dtype([("e", [])])):
    m = np.zeros((2, 2), ma.make_mask_descr(d))
    if d.names[0] == "a":
        m["n"]["x"][0] = True
        m["s"][1, :, 0] = True
    case("flatten_mask", ma.flatten_mask, m)
    case("flatten_mask", ma.flatten_mask, m[0, 0:1])
for m in (NOMASK, F, np.ones((2, 1, 3), bool)):
    for axis in (None, 0, -1, 1, 3, (0, 1), ()):
        for keepdims in (False, True):
            if m is not NOMASK:
                case("check_mask_axis", ma.core._check_mask_axis, m, axis, keepdims=keepdims)

g.save()
