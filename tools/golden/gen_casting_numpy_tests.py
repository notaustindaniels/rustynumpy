"""Golden files for conversions that NumPy's own tests check (crates/core/tests/casting/numpy_tests.rs):
test_casting_floatingpoint_errors.py, test_api.py, test_multiarray.py, test_regression.py."""

import warnings

from golden import Golden

import numpy as np


def astype(src, dtype, rule):
    return src.astype(dtype, casting=rule)


def raising(src, dtype):
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        return src.astype(dtype)


def main():
    g = Golden("core", "casting_numpy_tests", duplicates="skip")

    # test_floatingpoint_errors_casting
    errors = [(70000, "f2"), ("70000", "f2"), (70000.0, "f2"), (np.float32(70000), "f2"), (1e100, "f4"),
              (2e300, "c8"), (2e300 + 0j, "c8"), (2e300j, "c8")]  # fmt: skip
    for value in np.inf, np.nan:
        for f in "efdFD":
            errors += [(np.dtype(f).type(value), t) for t in np.typecodes["AllInteger"]]
    for value, t in errors:
        three = np.array([value] * 3)
        cube = np.full((5, 5, 5), value)[:, ::2, :]
        for src in three, cube:
            for swapped in src, src.astype(src.dtype.newbyteorder()):
                if three.dtype.kind != "c" or np.dtype(t).kind == "c":
                    g.case("astype", astype, swapped, np.dtype(t), "unsafe")
                g.case("raising", raising, swapped, np.dtype(t))

    # test_array_astype, test_array_astype_to_void, test_array_astype_warning
    a = np.arange(6, dtype="f4").reshape(2, 3)
    for t, rule in ("i4", "unsafe"), ("c8", "safe"), ("i4", "safe"), ("f4", "no"):
        g.case("astype", astype, a, np.dtype(t), rule)
        g.case("astype", astype, a.T, np.dtype(t), rule)
    for t in "d", "f", "S13", "U32":
        g.case("astype", astype, np.array([], t), np.dtype("V"), "unsafe")
    for t in "BHILbhilefd":
        g.case("astype", astype, np.array(10 + 0j), np.dtype(t), "unsafe")
    # test_string_to_boolean_cast
    text = ["10", "10\0\0\0", "0\0\0", "0", "False", " ", "", "\0"]
    for f, t in ("S", "?"), ("U", "?"), ("S10,S9", "?,?"), ("S7,U9", "?,?"):
        g.case("astype", astype, np.array(text, dtype=f), np.dtype(t), "unsafe")
    # test_string_to_complex_cast
    for f in "S", "U":
        for t in "c8", "c16":
            g.case("astype", astype, np.array("1+3j", f), np.dtype(t), "unsafe")

    # TestStructured.test_casting
    fields = lambda a, b: np.dtype([("a", a), ("b", b)])  # noqa: E731
    a = np.array([(5, 42), (10, 1)], fields(">i4", "<f8"))
    for t, rule in [
        (fields("<i4", ">f8"), "equiv"), (fields("<i8", ">f8"), "safe"), (fields("<i4", ">f4"), "same_kind"),
        (fields("<i4", ">f8"), "safe"),
    ]:  # fmt: skip
        g.case("astype", astype, a, t, rule)
    g.case("astype", astype, np.array([(1,)], [("a", "<i4")]), np.dtype([("a", ">i4")]), "unsafe")
    # test_structured_cast_promotion_fieldorder
    ab = np.array([(1, 2)], [("a", "<i8"), ("b", ">i8")])
    g.case("astype", astype, ab, np.dtype([("b", ">i8"), ("a", "<i8")]), "safe")

    # test_string_astype, test_complex_boolean_cast, test_structured_count_nonzero, test_cast_to_string,
    # test_uint_int_conversion, _test_cast_from_flexible
    g.case("astype", astype, np.array([[b"black"], [b"white"], [b"other"]]), np.dtype("S0"), "unsafe")
    for t in "FD":
        g.case("astype", astype, np.array([0, 0.5j, 0.5], t), np.dtype("?"), "unsafe")
    g.case("astype", astype, np.array([0, 1]), np.dtype("i4,2i4"), "unsafe")
    g.case("astype", astype, np.array(["1.12345678901234567890"], "f8"), np.dtype("S20"), "unsafe")
    g.case("astype", astype, np.array(2**64 - 1), np.dtype("i8"), "unsafe")
    for kind in "S", "U", "V":
        for n in range(4):
            for value in b"", b"a", b"0", b" ":
                g.case("astype", astype, np.array(value, f"{kind}{n}"), np.dtype("?"), "unsafe")
    # test_ticket_1539
    for t in "bBhHiIlLefdFDSUV":
        g.case("astype", astype, np.array([], "?"), np.dtype(t), "unsafe")
    g.save()


if __name__ == "__main__":
    main()
