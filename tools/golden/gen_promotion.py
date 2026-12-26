"""Golden data for dtype promotion and cast questions.

`promotion_tables`: `np.promote_types` and `np.can_cast` for all pairs of `DTYPES`, promotion of
classes, dtypes with metadata and user defined dtypes.
`promotion`: calls of `np.result_type`, `np.min_scalar_type`, `np.can_cast` and others.
"""

import itertools
import warnings

from golden import *  # must come before numpy
from golden import encode_dtype, write_records
import numpy as np
from numpy._core._rational_tests import rational, rational2
from numpy.dtypes import StringDType

d = np.dtype
RULES = ["no", "equiv", "safe", "same_kind", "unsafe"]


def renamed(dtype, *names):
    """A structured dtype with names that np.dtype() would not accept."""
    dtype.names = names
    return dtype


def spread(names, formats, offsets, size, **kw):
    return d({"names": names, "formats": formats, "offsets": offsets, "itemsize": size, **kw})


STRUCTS = [
    d([]),
    d([("a", "i4")]),
    d([("a", ">i4")]),
    d([("a", "i8")]),
    d([("a", "u8")]),
    d([("b", "i4")]),
    d([("a", "O")]),
    d([("a", "V3")]),
    d([("a", "V4")]),
    d([("a", "i1"), ("b", "f8")]),
    d([("a", "i1"), ("b", "f8")], align=True),
    d([("a", "i4"), ("b", "f4")]),
    d([("b", "i4"), ("a", "f4")]),
    d([("a", "f4"), ("b", ">c8")], align=True),
    spread(["a", "b"], ["i1", "f8"], [0, 16], 32),
    spread(["a", "b"], ["i1", "f8"], [9, 0], 10),
    spread(["a", "b"], ["i4", "i2"], [0, 0], 4),
    spread(["a", "b"], ["i4", "i2"], [4, 0], 8, aligned=True),
    d([(("T", "a"), "i4")]),
    d([(("U", "a"), "i4")]),
    d([(("T", "a"), "f4")], align=True),
    d([("a", [("b", "i4")])]),
    d([("a", [("b", "i8"), ("c", "?")])]),
    d([("a", [("b", ">f4"), ("c", "i8")])], align=True),
    d([("a", [("c", "i4")])]),
    d([("a", "i4", (2,))]),
    d([("a", "i8", (2,)), ("b", "i1")]),
    d([("a", ">i2", (2,)), ("b", "f4")]),
    d([("a", "i4", (3,))]),
    # Only this form of np.dtype() accepts StringDType fields.
    d({"names": ["a"], "formats": [StringDType()]}),
    d({"names": ["b"], "formats": [StringDType()]}),
    renamed(d([("x", "i4")]), ""),
    renamed(d([("x", "i4"), ("y", "i4")]), "", "f0"),
    renamed(d([(("T", "x"), "i4")]), ""),
    d([("quo'te", "i4"), ("d\"o'uble", "i4"), ("tab\tünï", "i4")]),
]
SUBARRAYS = [
    d(("i4", (2,))),
    d((">i4", (2,))),
    d(("i8", (2,))),
    d(("i4", (2, 1))),
    d(("f4", (2, 3))),
    d(([("a", "i1"), ("b", "i4")], (2,))),
    d((spread(["a", "b"], ["i1", "i4"], [0, 8], 12), (2,))),
    d(("i4", (0,))),
    d(("S3", (2, 0))),
]
STRINGS = [d(s) for s in ("S", "S1", "S5", "S21", "S64", "U", "U1", "U5", "U21", "U32", ">U5")]
TIMES = [
    d(s)
    for s in (
        "M8 M8[Y] M8[M] M8[D] M8[7D] M8[25s] M8[ns] M8[as] >M8[ms] "
        "m8 m8[Y] m8[M] m8[3M] m8[W] m8[D] m8[25s] m8[ms] m8[as] >m8[us]"
    ).split()
]
TIME_STRUCTS = [
    d([("a", "m8[Y]")]),
    d([("a", "m8[D]")]),
    d([("a", "M8[Y]"), ("b", "i4")]),
    d([("a", "M8[ns]"), ("b", ">m8[s]")]),
    d(("M8[D]", (2,))),
    d(("M8[3h]", (2,))),
]
NUMBERS = [d(c) for c in "?bBhHiIlLqQefdgFDG"] + [d(s) for s in (">i2", ">u8", ">f8", ">c8")]
VSTRINGS = [
    StringDType(),
    StringDType(coerce=False),
    StringDType(na_object=np.nan),
    StringDType(na_object=None),
    StringDType(na_object="x"),
    StringDType(na_object="x", coerce=False),
    StringDType(na_object="y"),
]
DTYPES = (
    NUMBERS
    + [d("O")]
    + STRINGS
    + [d("V"), d("V1"), d("V3"), d("V4"), d("V8")]
    + STRUCTS
    + SUBARRAYS
    + TIMES
    + TIME_STRUCTS
    + VSTRINGS
)


def repaired(dtype):
    """NumPy forgets to adapt the itemsize when it changes the base dtype of a subarray, which
    can write out of bounds. Build the dtype it means."""
    if dtype.subdtype:
        base, shape = dtype.subdtype
        return d((repaired(base), shape))
    if dtype.names:
        fields = []
        for name in dtype.names:
            field, _, *title = dtype.fields[name]
            fields.append(((title[0], name) if title else name, repaired(field)))
        return d(fields, align=dtype.isalignedstruct)
    return dtype


def broken(dtype):
    if dtype.subdtype:
        base, shape = dtype.subdtype
        return base.itemsize * int(np.prod(shape)) != dtype.itemsize or broken(base)
    return dtype.names is not None and any(broken(dtype.fields[n][0]) for n in dtype.names)


def fixed(dtype):
    return repaired(dtype) if broken(dtype) else dtype


def error(e):
    # KeyError shows the repr of its argument.
    assert e.__cause__ is None
    return [type(e).__name__, str(e)]


def outcome(fn, *args):
    try:
        return {"dtype": encode_dtype(fixed(fn(*args)))}
    except Exception as e:
        return {"error": error(e)}


def can_cast(a, b, rule):
    """The port has 8-byte long doubles, like NumPy on some platforms, so that they are cast like
    doubles. But as strings they are longer everywhere."""
    if a.char not in "SU" and b.char not in "SU":
        a, b = (d({"g": "f8", "G": "c16"}.get(x.char, x)) for x in (a, b))
    return np.can_cast(a, b, rule)


def mixes_long_double(*args):
    """Is the result different with 8-byte long doubles? Then `complex128` holds all values."""
    dtypes = [d("D") if type(x) is complex else getattr(x, "dtype", x) for x in args]
    chars = [getattr(x, "char", "") for x in dtypes]
    return "g" in chars and "G" not in chars and not {"F", "D"}.isdisjoint(chars)


def promoted(a, b):
    return d("c16") if mixes_long_double(a, b) else np.promote_types(a, b)


def pair_tables():
    yield {"table": "dtypes", "dtypes": [encode_dtype(x) for x in DTYPES]}
    for i, a in enumerate(DTYPES):
        yield {
            "table": "pairs",
            "from": i,
            "promoted": [outcome(promoted, a, b) for b in DTYPES],
            "casts": [
                "".join("01"[can_cast(a, b, rule)] for rule in RULES)
                for b in DTYPES
            ],
            "canonical": outcome(np.result_type, a),
        }


CLASSES = {c: d(c) for c in "?bBhHiIlLqQefdgFDGOSUVMm"}
CLASSES |= {"T": StringDType(), "int": 1, "float": 1.0, "complex": 1j}


def class_outcome(names):
    try:
        # The order of the arguments shows in messages: dtypes come first.
        result = np.result_type(*(CLASSES[n] for n in names))
        return {"names": names, "class": str(type(result))}
    except np.exceptions.DTypePromotionError as e:
        return {"names": names, "error": error(e)}


def class_records(rng):
    keys = list(CLASSES)
    weak = {"int", "float", "complex"}
    seen = set()
    lists = [list(p) for p in itertools.product(keys, repeat=2)]
    lists += [list(rng.choice(keys, n)) for n in [3, 3, 4, 5, 6] * 800]
    # Classes that occur again after others: NumPy asks some of them about themselves.
    for few in (["U", "T", "S"], ["U", "T", "b"], ["M", "m", "b"], ["M", "m", "int", "B"]) * 60:
        lists.append(list(rng.choice(few, rng.integers(5, 12))))
    for few in (["b", "float", "int"], ["f", "complex", "float"], ["V", "O"], ["i", "V"]) * 15:
        lists.append(list(rng.choice(few, rng.integers(5, 12))))
    for names in lists:
        # Dtypes before numbers, as np.result_type reorders its arguments.
        names = sorted(map(str, names), key=lambda n: n in weak)
        long_double = mixes_long_double(*(CLASSES[n] for n in names))
        if weak.issuperset(names) or tuple(names) in seen or long_double:
            continue
        seen.add(tuple(names))
        yield {"table": "classes", **class_outcome(names)}


def metadata_records():
    """Which metadata do results have? 1 and 2 are those of the arguments, 0 is none."""
    for text in ["f8", ">f8", "S3", "U3", ">U3", "V4", "O", "M8[s]", "i4,i4", ">i4,i4", "2i4"]:
        plain = d(text)
        a = d(plain, metadata={"n": 1})
        b = d(plain, metadata={"n": 2})

        def number(dtype):
            return dtype.metadata["n"] if dtype.metadata else 0

        yield {
            "table": "metadata",
            "dtype": encode_dtype(plain),
            "same": number(np.promote_types(a, a)),
            "different": number(np.promote_types(a, b)),
            "first": number(np.promote_types(a, plain)),
            "second": number(np.promote_types(plain, b)),
            "single": number(np.result_type(a)),
            "both": number(np.result_type(a, b)),
            "number": number(np.result_type(a, 1)) if plain.kind == "f" else None,
        }
    base = d("i4", metadata={"n": 1})
    for name, a in {
        "field": d([("a", base)]),
        "aligned field": d([("a", base)], align=True),
        "loose field": spread(["a"], [base], [4], 8),
        "subarray": d((base, (2,))),
    }.items():
        r = np.promote_types(a, a)
        inner = r.subdtype[0] if r.subdtype else r["a"]
        yield {"table": "inner metadata", "name": name, "n": 1 if inner.metadata else 0}


def user_records():
    others = {c: d(c) for c in "?bBhHiIlLqQefdgFDGOSUV"} | {"M": d("M8[s]"), "m": d("m8[s]")}
    others |= {"T": StringDType()}
    numbers = {"int": 1, "float": 1.0, "complex": 1j}
    for name, user in {"rational": d(rational), "rational2": d(rational2)}.items():

        def result(fn, *args):
            try:
                return str(fn(*args))
            except np.exceptions.DTypePromotionError as e:
                return error(e)

        yield {
            "table": "user",
            "name": name,
            "class": str(type(user))[8:-2],
            "from": "".join(k for k, v in others.items() if np.can_cast(v, user)),
            "to": "".join(k for k, v in others.items() if np.can_cast(user, v)),
            "promoted": {k: result(np.promote_types, v, user) for k, v in others.items()},
            "swapped": {k: result(np.promote_types, user, v) for k, v in others.items()},
            "numbers": {k: result(np.result_type, v, user) for k, v in numbers.items()},
            "three": {
                f"{j} {k}": result(np.result_type, others[j], user, v)
                for j in "?lDO"
                for k, v in numbers.items()
            },
        }


def tables():
    rng = np.random.default_rng(1)
    yield from pair_tables()
    yield from class_records(rng)
    yield from metadata_records()
    yield from user_records()


write_records("core", "promotion_tables", tables())

g = Golden("core", "promotion", duplicates="skip")

# --- result_type ----------------------------------------------------------------------------

g.case("result_type numbers", np.result_type)
WEAK = [0, -1, 7, 2**63 - 1, 2**63, 2**64 - 1, 2**64, -(2**63), -(2**63) - 1, 10**30]
WEAK += [0.0, 1.5, 1e300, float("nan"), 0j, 1 + 2j]
for x in WEAK + NUMBERS + [d("O")] + STRINGS + STRUCTS + SUBARRAYS + TIMES:
    if not (isinstance(x, d) and broken(np.result_type(x))):
        g.case("result_type numbers", np.result_type, x)
for x, y in itertools.product([1, 2**70, 1.5, 2j], repeat=2):
    g.case("result_type numbers", np.result_type, x, y)
SCALARS = [np.int8(3), np.uint64(2**63), np.float32(1.5), np.float16(1), np.bool(True)]
ARRAYS = [np.zeros(2, "i1"), np.array(300, "u2"), np.zeros((1, 2), ">f4"), np.zeros(0, "c8")]


def pick(rng, pool, n):
    return [pool[i] for i in rng.integers(len(pool), size=n)]


pools = {
    "result_type numbers": NUMBERS * 2 + WEAK + SCALARS + ARRAYS + [d("O")],
    "result_type casts": NUMBERS + STRINGS * 2 + [1, 2.0, 3j] + [np.zeros(2, "S7")],
    "result_type times": TIMES * 3 + [d("?"), d("i4"), d("u8"), d("f4"), d("S3"), 1, 2.0],
}
for op, pool in pools.items():
    for n in g.rng.integers(2, 6, size=2500 if "numbers" in op else 700):
        args = pick(g.rng, pool, n)
        if not mixes_long_double(*args):
            g.case(op, np.result_type, *args)

# --- min_scalar_type ------------------------------------------------------------------------

for bits in (7, 8, 15, 16, 31, 32, 63, 64):
    for v in (2**bits - 1, 2**bits, -(2**bits), -(2**bits) - 1):
        g.case("min_scalar_type numbers", np.min_scalar_type, v)
        for c in "bBhHiIlLqQ":
            if np.iinfo(c).min <= v <= np.iinfo(c).max:
                g.case("min_scalar_type numbers", np.min_scalar_type, np.array(v, c))
                g.case("min_scalar_type casts", np.min_scalar_type, np.array(v, ">" + c))
LIMITS = [0.0, -0.0, 1e-300, 64992.0, 65000.0, 65504.0, 3.3e38, 3.4e38, 3.4028234e38, 1e39]
LIMITS += [1.69e308, 1.7e308, np.inf, np.nan]
LIMITS += [np.nextafter(x, s * np.inf).item() for x in (65000.0, 3.4e38, 1.7e308) for s in (1, -1)]
with np.errstate(over="ignore"):
    for v in LIMITS + [-x for x in LIMITS]:
        g.case("min_scalar_type numbers", np.min_scalar_type, v)
        for c in "efdg":
            g.case("min_scalar_type numbers", np.min_scalar_type, np.array(v, c))
            if c != "g":
                a = np.array(v, d(c).newbyteorder())
                g.case("min_scalar_type casts", np.min_scalar_type, a)
        for z in (complex(v, 0), complex(0, v), complex(v, v)):
            g.case("min_scalar_type numbers", np.min_scalar_type, z)
            for c in "FDG":
                g.case("min_scalar_type numbers", np.min_scalar_type, np.array(z, c))
for a in (
    np.zeros(1, "i8"),
    np.zeros(0, ">f8"),
    np.zeros((1, 1), "q"),
    np.array(True),
    np.array(b"abc"),
    np.array("abc"),
    np.array(5, "m8[s]"),
    np.array((1,), "i4,"),
):
    g.case("min_scalar_type numbers", np.min_scalar_type, a)

# --- can_cast -------------------------------------------------------------------------------

for rule in RULES + ["same_value"]:
    g.case("can_cast numbers", np.can_cast, d("i8"), d("f4"), casting=rule)
    g.case("can_cast numbers", np.can_cast, np.array([300]), d("i1"), casting=rule)
    g.case("can_cast numbers", np.can_cast, np.float64(1), d("f4"), casting=rule)
    for x in (1, 1.0, 1j, 2**100):
        g.case("can_cast numbers", np.can_cast, x, d("f8"), casting=rule)


def number_fits(dtype, number, rule):
    """np.can_cast() refuses Python numbers, but joining arrays asks the question."""
    try:
        with warnings.catch_warnings(action="ignore"):
            np.concatenate((number,), axis=None, dtype=dtype, casting=rule)
    except TypeError as e:
        if str(e).startswith("Cannot cast"):
            return False
        # Allowed, and then a value could not be converted.
        assert "cast" not in str(e), e
    except (ValueError, AttributeError) as e:
        assert "casting" not in str(e), e
    return True


GROUPS = dict.fromkeys("SUV", "casts") | {"M": "times", "m": "times", "O": "objects"}
for dtype, number, rule in itertools.product(
    [*NUMBERS, *STRINGS, *TIMES, d("O"), d("V8"), d("i4,i4")],
    [1, 1.0, 1j],
    RULES,
):
    group = GROUPS.get(dtype.char, "numbers")
    g.case(f"can_cast_weak {group}", number_fits, dtype, number, rule)

# --- concatenation --------------------------------------------------------------------------


def joined(dtype, *dtypes):
    with warnings.catch_warnings(action="ignore"):
        arrays = [np.zeros(0, x) for x in dtypes]
        return np.concatenate(arrays, dtype=dtype, casting="unsafe").dtype


for n in g.rng.integers(1, 4, size=100):
    args = pick(g.rng, NUMBERS, n)
    if not mixes_long_double(*args):
        g.case("concatenation_dtype numbers", joined, None, *args)
    g.case("concatenation_dtype numbers", joined, d("f4"), *pick(g.rng, NUMBERS + TIMES, n))
    for text in "SU":
        args = pick(g.rng, NUMBERS + STRINGS[1:5], n)
        g.case("concatenation_dtype casts", joined, d(text), *args)
    pool = [t for t in TIMES if t.kind == "M"]
    g.case("concatenation_dtype numbers", joined, d("M8"), *pick(g.rng, pool, n))
    g.case("concatenation_dtype times", joined, d("m8"), *pick(g.rng, NUMBERS + TIMES[9:], n))
    g.case("concatenation_dtype times", joined, d("M8"), *pick(g.rng, STRINGS[1:5] + pool, n))
g.case("concatenation_dtype repr", joined, d(("i4", (2,))), d("i4"))

g.save()
