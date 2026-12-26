"""Golden files for the safety of casts (crates/core/tests/casting/info.rs)."""

import warnings

from golden import ALL_NUMERIC, LONGDOUBLES, LONGLONGS, Golden

import numpy as np
from numpy._core._multiarray_tests import get_all_cast_information
from numpy._core._multiarray_umath import _get_castingimpl

OBJECTS = ["O", "O,i4", "i4,O", [("a", "O")], [("b", "O"), ("a", "f4")], ("O", (2,)), ("O", (1,))]
DATETIMES = ["M8", "m8", "M8[s]", "m8[s]", "M8[25s]", "m8[ms]", "M8[Y]", "m8[M]", ">M8[s]", ">m8[s]", [("a", "M8[s]")], ("m8[s]", (2,))]
RULES = ["no", "equiv", "safe", "same_kind", "unsafe"]
SWAPPED = [np.dtype(t) for t in (">i2", ">u4", ">i8", ">f2", ">f8", ">c8", ">c16")]
STRINGS = ["S0", "S1", "S3", "S5", "S21", "S32", "S64", "S96", "U0", "U1", "U3", "U5", "U21", "U64", ">U3", ">U5"]
VOIDS = [
    "V0", "V1", "V3", "V4", "V8", "V10", "i4,i4", "i4,f8", "i4,i4,i4", [], [("a", "i4")], [("a", ">i4")],
    [("a", "i4"), ("b", "i4")], [("b", "i4"), ("a", "i4")], [(("t", "a"), "i4"), ("b", "i4")],
    [(("b", "a"), "i4")], [(("a", "b"), "i4")],
    {"names": ["a"], "formats": ["i4"], "offsets": [2]},
    {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [2, 6]},
    {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 4], "itemsize": 12},
    {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [4, 0]},
    {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 0]},
    {"names": ["a", "b"], "formats": ["u1", "i4"], "offsets": [0, 4], "itemsize": 8},
    "u1,i4", [("a", "i4,i4")], [("a", "i4", (2,))], [("a", "f4", (2,))], [("a", "i4", (1,))],
    [("a", "S3"), ("b", "U2")], [("a", "S2"), ("b", "U1")],
]  # fmt: skip
SUBARRAYS = [
    ("i4", (2,)), ("i4", (1,)), ("i4", (1, 1)), ("i4", (2, 3)), ("i4", (3, 2)), ("i4", (0,)), (">i4", (2,)),
    ("f4", (2,)), ("i8", (1,)), ("V4", (1,)), ("V4", (2,)), ("S3", (2,)), ("i4,i4", (2,)),
]  # fmt: skip


def cast_info(a, b):
    """Safety, support of same_value, and the offset of a view if there is one."""
    # A field tells all about its conversion, and takes "S0" and (base, shape) literally.
    a1, b1 = np.dtype([("a", a)]), np.dtype([("a", b)])
    level, _, view = _get_castingimpl(type(a1), type(b1))._resolve_descriptors((a1, b1))
    if level < 0:
        return None
    return RULES[level], same_value(np.dtype(a), np.dtype(b)), view


def same_value(a, b):
    if a.subdtype or b.subdtype:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.zeros(0, a).astype(b, casting="same_value")
    except TypeError:
        return False
    return True


def cast_info_to_class(a, b):
    """The same for the shortest S, U or V, or the default dtype of a class."""
    a, b = np.dtype(a), type(np.dtype(b))
    level, dtypes, view = _get_castingimpl(type(a), b)._resolve_descriptors((a, None))
    return None if level < 0 else (RULES[level & 63], dtypes[1], view)


def comparable(a, b):
    """In the port, long double is a double, which shows in its relations to double and to raw memory."""
    return a.char not in "gG" and b.char not in "gG" or not {a.char, b.char} & {"d", "D", "V"}


def record(topic, some, others):
    """Conversions among `some` and between them and `others`."""
    g = Golden("core", topic, duplicates="skip")
    for a in some:
        for b in some:
            if comparable(a, b):
                g.case("cast_info", cast_info, a, b)
        for b in others:
            g.case("cast_info", cast_info, a, b)
            g.case("cast_info", cast_info, b, a)
        # The size of the text of objects depends on the values.
        for t in ("i4", "f8", "D") if a.hasobject else ("S", "U", "V", "i4", "f8", "D"):
            if a.char != t and comparable(a, np.dtype(t)):
                g.case("cast_info_to_class", cast_info_to_class, a, np.dtype(t))
    g.save()


def main():
    numbers = ALL_NUMERIC + LONGLONGS + LONGDOUBLES + SWAPPED
    record("casting_info", [np.dtype(t) for t in numbers + STRINGS + VOIDS + SUBARRAYS], [])
    # These belong to other modules.
    few = [np.dtype(t) for t in ("?", "i4", "L", "f4", ">f8", "c8", "S3", "S30", "U3", "U30", "V3", "V8", "V16", "i4,i4", "u1,i4", [("a", "i8")], ("i8", (2,)))]
    record("casting_info_object", [np.dtype(t) for t in OBJECTS], few)
    record("casting_info_datetime", [np.dtype(t) for t in DATETIMES], few)

    tables = {name: Golden("core", "casting_table" + name) for name in ("", "_object", "_datetime", "_vstring")}
    # Short targets show the level that the class of conversions is declared to have. NumPy
    # lists casts from direct subclasses of np.dtype only, and only those that were used.
    targets = [np.dtype(c) for c in "?bBhHiIlLqQefdgFDGOMm"] + [np.dtype(t) for t in ("S1", "U1", "V1")]
    targets += [np.dtypes.StringDType()]
    for a in ("?", "S8", "U8", "V8", "O", "M8", "m8", np.dtypes.StringDType()):
        a = np.dtype(a)
        for b in targets:
            _get_castingimpl(type(a), type(b))
            chars = a.char + b.char
            owner = (
                "_object" if "O" in chars
                else "_vstring" if "T" in chars
                else "_datetime" if "m" in chars.lower() and "V" not in chars
                else ""
            )  # fmt: skip
            g = tables[owner]
            for row in get_all_cast_information():
                if (row["from"], row["to"]) != (type(a), type(b)) or type(a) is type(b):
                    continue
                g.case("exists", lambda a, b: True, a, b)
                level = row["casting"]
                # Where the level of the class differs from the one of its dtypes, `cast_info` has the latter.
                if level >= 0 and chars not in ("?T", "T?", "TV"):  # else it depends on the dtypes
                    g.case("declared", lambda a, b: (RULES[level & 63], level >= 64), a, b)
                if row["no_floatingpoint_errors"]:
                    g.case("no_floatingpoint_errors", lambda a, b: True, a, b)
    for g in tables.values():
        g.save()

    # The message for conversions that a rule does not allow.
    g = Golden("core", "casting_errors")
    for a, b, rule in [
        ("f8", "i4", "safe"), ("f8", "i4", "same_kind"), (">f8", "f8", "no"), ("c16", ">f4", "equiv"),
        ("L", "l", "safe"), ("?", "f2", "no"),
    ]:  # fmt: skip
        g.case("astype", astype, np.zeros(2, a), np.dtype(b), rule)
        g.case("copyto", copyto, np.zeros((), b), np.zeros((), a), rule)
    g.save()
    g = Golden("core", "casting_errors_dtypes")
    for a, b, rule in [
        ("i4", "S3", "safe"), ("U3", "S3", "same_kind"), ("S3", ">U2", "safe"), ("i4,i4", "i4,i4,i4", "unsafe"),
        ("i4,i4", "i4", "unsafe"), ("V8", [("a", "i4", (2,))], "safe"), ("f8", "V3", "same_kind"),
        ([], "i4", "unsafe"), ([("a", "f8")], [("b", "f4")], "safe"),
    ]:  # fmt: skip
        g.case("astype", astype, np.zeros(2, a), np.dtype(b), rule)
    g.case("astype", astype, np.zeros(2), np.dtype("S3"), "same_value")
    g.case("astype", astype, np.zeros(2, "i4,i4"), np.dtype("i4,i4"), "same_value")
    g.save()


def astype(a, dtype, casting):
    return a.astype(dtype, casting=casting)


def copyto(dst, src, casting):
    np.copyto(dst, src, casting=casting)


if __name__ == "__main__":
    main()
