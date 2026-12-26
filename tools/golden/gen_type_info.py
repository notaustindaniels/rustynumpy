"""Golden data for `rustynumpy_core::dtype::info`: scalar types, finfo, iinfo and others."""

import itertools

from golden import *  # must come before numpy
import numpy as np
from numpy._core.numerictypes import issctype, sctype2char
from numpy.dtypes import StringDType

g = Golden("core", "type_info", duplicates="skip")
d = np.dtype

ABSTRACT = [
    np.generic,
    np.number,
    np.integer,
    np.signedinteger,
    np.unsignedinteger,
    np.inexact,
    np.floating,
    np.complexfloating,
    np.flexible,
    np.character,
]
DTYPES = [d(c) for c in "?bBhHiIlLqQefdgFDGSUVOMm"]
MORE = [d(s) for s in (">i2", ">c16", "S3", ">U4", "V7", "M8[s]", ">m8[3D]", "i4,f4", "(2,)f8")]
TYPES = ABSTRACT + [t.type for t in DTYPES]

# --- issubdtype, isdtype ---------------------------------------------------------------------

SECOND = TYPES + MORE[2:4] + [StringDType()]
for a, b in itertools.product(TYPES + MORE + [StringDType()], SECOND):
    g.case("issubdtype", np.issubdtype, a, b)

KINDS = [
    "bool",
    "signed integer",
    "unsigned integer",
    "integral",
    "real floating",
    "complex floating",
    "numeric",
]
for dtype in DTYPES + MORE + [StringDType()]:
    for kind in KINDS + ABSTRACT + DTYPES + [StringDType(na_object=None), d("i4,i4"), d(">f4")]:
        g.case("isdtype", np.isdtype, dtype, kind)
    for n in g.rng.integers(0, 4, size=12):
        pool = KINDS + DTYPES + [StringDType(), np.integer]
        kinds = tuple(pool[i] for i in g.rng.integers(len(pool), size=n))
        g.case("isdtype", np.isdtype, dtype, kinds)
for bad in ["", "int", "Bool", "bool ", "fo'o", "\"'", "\u00e9\n", "signed_integer"]:
    g.case("isdtype", np.isdtype, d("f4"), bad)
    g.case("isdtype", np.isdtype, d("f4"), ("numeric", bad))
    g.case("isdtype", np.isdtype, d("f4"), (bad, "numeric", "no"))

for dtype in DTYPES + MORE + [StringDType()]:
    g.case("sctype2char", sctype2char, dtype)
    g.case("issctype", issctype, dtype)

# --- tables ----------------------------------------------------------------------------------
# A longdouble has 64 bits in the port, where NumPy does not have the names with 128 and 256.


WIDE = ("float128", "complex256")


def sctype_dict():
    return tuple((k, d(v)) for k, v in np.sctypeDict.items() if k not in WIDE)


def scalar_types():
    python = [t.__name__ for t in np.ScalarType if t.__module__ == "builtins"]
    return tuple(python), tuple(d(t) for t in np.ScalarType[len(python) :])


g.case("sctypeDict", sctype_dict)
g.case("typecodes", lambda: tuple(np.typecodes.items()))
g.case("ScalarType", scalar_types)
groups = [(k, tuple(map(d, v))) for k, v in np._core.sctypes.items() if k != "others"]
g.case("sctypes", lambda: tuple(groups))
for t in ABSTRACT:
    g.case("repr", repr, t)

# --- finfo and iinfo -------------------------------------------------------------------------

FLOATS = "eps epsneg max min tiny smallest_normal smallest_subnormal resolution".split()
INTS = "bits machep negep minexp maxexp nexp iexp nmant precision".split()


def finfo(dtype):
    """Limits. A long double of 64 bits is called float64, too."""
    wide = {"g": "d", "G": "D"}.get(dtype.char)
    info = np.finfo(wide or dtype)
    out = {"dtype": d("g") if wide else info.dtype, "str": str(info), "repr": repr(info)}
    out |= {k: float(getattr(info, k)) for k in FLOATS}
    return out | {k: int(getattr(info, k)) for k in INTS}


def iinfo(dtype):
    info = np.iinfo(dtype)
    out = {"dtype": info.dtype, "str": str(info), "repr": repr(info), "key": info.key}
    return out | {k: getattr(info, k) for k in ("kind", "bits", "min", "max")}


for dtype in DTYPES + [d(s) for s in (">f2", ">f4", ">f8", ">c8", ">u8")] + MORE + [StringDType()]:
    # These need texts of dtypes other than the name of a number type.
    late = " repr" if dtype.char in "qQgGSUVOMmT" else ""
    g.case("finfo" + late, finfo, dtype)
    g.case("iinfo" + late, iinfo, dtype)

# --- type checks -----------------------------------------------------------------------------

ARRAYS = [np.zeros(2, t) for t in DTYPES if t.char != "O"] + [np.zeros(0, ">f4"), np.float32(1)]
VALUES = [1, 1.5, 2j, True]


def common_type(*arrays):
    return d(np.common_type(*arrays))


g.case("common_type", common_type)
for a in ARRAYS:
    g.case("common_type", common_type, a)
    g.case("iscomplexobj", np.iscomplexobj, a)
    g.case("isrealobj", np.isrealobj, a)
for x in VALUES:
    g.case("iscomplexobj", np.iscomplexobj, x)
    g.case("isrealobj", np.isrealobj, x)
for n in g.rng.integers(2, 5, size=200):
    g.case("common_type", common_type, *(ARRAYS[i] for i in g.rng.integers(len(ARRAYS), size=n)))

CODES = "?bBhHiIlLqQefdgFDGSUVOMm"
for chars in ["", *CODES, *"1csuw", *itertools.product("lfdFDg", repeat=3)]:
    g.case("mintypecode", np.mintypecode, tuple(chars))
for n in g.rng.integers(0, 5, size=400):
    lengths = g.rng.choice([1, 1, 1, 1, 2, 0], n)
    chars = tuple("".join(g.rng.choice(list(CODES + "Sx"), k)) for k in lengths)
    typeset = "".join(g.rng.choice(list(CODES), g.rng.integers(0, 12)))
    g.case("mintypecode", np.mintypecode, chars, typeset, "default")
    g.case("mintypecode", np.mintypecode, chars, "GDFgdf" + typeset)
for char in ["S1", *CODES, "e", "x", "", "S2", "c", "it's", "p"]:
    g.case("typename", np.typename, char)

# --- the array API namespace -------------------------------------------------------------------

api = np.__array_namespace_info__()


def namespace_dtypes(**kwargs):
    # For bools NumPy returns the scalar type.
    return {k: d(v) for k, v in api.dtypes(**kwargs).items()}


g.case("capabilities", lambda: {k.replace(" ", "-"): v for k, v in api.capabilities().items()})
g.case("devices", lambda: (api.default_device(), api.devices()))
for device in (None, "cpu", "gpu", "CPU"):
    g.case("default_dtypes", api.default_dtypes, device=device)
    g.case("dtypes", namespace_dtypes, device=device)
    g.case("dtypes", namespace_dtypes, device=device, kind="integral")
for kind in [*KINDS, "x", "o'k", ()]:
    g.case("dtypes", namespace_dtypes, kind=kind)
for n in g.rng.integers(1, 5, size=30):
    kinds = [str(k) for k in g.rng.choice([*KINDS, "bool", "integral", "nope"], n)]
    g.case("dtypes", namespace_dtypes, kind=tuple(kinds))

g.save()
