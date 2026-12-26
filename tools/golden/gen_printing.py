"""Options, dtypes, layouts and legacy modes of array printing, one by one (crates/core/tests/printing.rs)."""

import golden
import numpy as np
import printing_calls as calls

LEGACY = ["1.13", "1.21", "1.25", "2.1", "2.2", False]
MODES = ["fixed", "unique", "maxprec", "maxprec_equal"]

g = golden.Golden("core", "printing", duplicates="skip")
vstrings = golden.Golden("core", "printing_vstring")


def show(a, **scope):
    """`repr` and `str`"""
    scope = {"scope": scope} if scope else {}
    if a.dtype.char not in "gG":  # Rust's long doubles have the names of doubles.
        g.case("array_repr", calls.array_repr, a, **scope)
    g.case("array_str", calls.array_str, a, **scope)


def scalars(a, **scope):
    g.case("scalars", calls.scalars, a, **({"scope": scope} if scope else {}))


def a2s(a, **opts):
    g.case("array2string", calls.array2string, a, **opts)


def exact(dtype):
    """Values whose digits do not depend on the size of a long double."""
    values = [0.0, -0.0, 1.0, 0.5, -2.25, 1234.0, np.inf, -np.inf, np.nan, 2.0**20, 0.375]
    if np.dtype(dtype).kind == "c":
        return np.array([complex(x, y) for x in values[::2] for y in values], dtype)
    return np.array(values, dtype)


def dtypes():
    """All dtypes in every legacy mode."""
    all_dtypes = [d for d in golden.ALL_DTYPES if not d.hasobject or d.char == "T"]
    all_dtypes += [np.dtype(t) for t in ["g", "G", ">f2", ">c8", ">u4", ">M8[us]", ">m8[h]", "M8[25s]",
                                         "M8[Y]", "M8[W]", "M8[as]", "m8", "m8[7Y]", "V0", "S0", "U0"]]  # fmt: skip
    all_dtypes += [np.dtypes.StringDType(na_object=None), np.dtypes.StringDType(na_object="??")]
    for d in all_dtypes:
        if d.char == "M" and np.datetime_data(d)[0] == "generic":
            a = np.array(["NaT", "NaT"], d)
        elif d.char in "gG":
            a = exact(d)
        elif d.itemsize == 0:
            a = np.zeros(3, d)
        else:
            a = golden.special(d)
        for legacy in LEGACY:
            show(a[:12], legacy=legacy)
            for item in a[0], a[-1], a[len(a) // 2]:
                show(np.array(item, d), legacy=legacy)
            if d.char != "T":  # its scalars are Python strings
                scalars(a, legacy=legacy)
        show(a)
        show(a[:0])
        show(a[:2].reshape(1, 2)[:, :0])
        if d.kind in "biufcMmSUT" and d.char not in "gG":
            g.case("dtype_text", calls.dtype_text, d)


def times():
    """Units of times, and the Python objects of version 1.13."""
    for unit in ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as", "3D", "5ms"]:
        ticks = np.array([0, 1, -1, 1500000, 86400, -1234567890123, 10**17, 1000001, 2**40, -(2**63)])
        for kind in "Mm":
            a = ticks.view(f"{kind}8[{unit}]")
            for legacy in "1.13", False:
                scalars(a, legacy=legacy)
            for x in a:
                show(np.array(x), legacy="1.13")
            show(a[:4])
            show(a)
            show(a.reshape(5, 2), legacy="1.13")
    generic = np.array([5, 0]).view("M8")
    show(generic)
    a2s(generic, legacy="1.13")
    scalars(np.array([-(2**63)]).view("M8"))


def floats():
    """Modes, precisions and signs, with ordinary, large and tiny numbers."""
    arrays = [
        [0.0, 1.0, 2.5, -3.125], [0.1, 0.2, 1 / 3], [1e-5, 1.0], [1e-3, 999.0], [1e-3, 1.0, 1000.5],
        [1e8, 1.0], [99999999.0], [100000000.0], [0.0001, 0.05], [0.00009999], [1e-300, 1e300],
        [np.nan, 1.5], [np.inf, -np.inf], [np.nan], [-np.inf, 1.25], [np.inf, 123456.0], [0.0, -0.0],
        [0.0], [-0.0], [5e-324, 1.7976931348623157e308], [1.5, np.nan, -1e10], [-1.5, -2.5], [1e22, 1e23],
        [999.99999999, 0.5], [0.123456789012, 12.3456789012], [1e-8, 5e-9, 1.0], [123456789.123, np.inf],
    ]  # fmt: skip
    halves = [[0.1, 1000.0], [999.0], [0.0001, 0.05], [0.0001001, 0.1], [65504.0, 1.0], [6e-8], [1023.5, 1.0]]
    singles = [[1e6], [999999.0, 0.1], [0.1, 0.0001], [1e7, 1.0], [3.4028235e38, 1e-45], [16777216.0, 0.5]]
    todo = [(a, "f8") for a in arrays] + [(a, "f2") for a in halves] + [(a, "f4") for a in singles]
    for values, d in todo:
        a = np.array(values, d)
        for legacy in LEGACY:
            for mode in MODES:
                a2s(a, floatmode=mode, legacy=legacy)
            a2s(a, precision=3, legacy=legacy)
            a2s(a, suppress_small=True, legacy=legacy)
            a2s(a[0:1].reshape(()), legacy=legacy)
        for mode in MODES:
            for precision in 0, 2, 17:
                a2s(a, floatmode=mode, precision=precision)
            for sign in "+", " ":
                a2s(a, floatmode=mode, sign=sign)
        for sign in "+", " ":
            a2s(a, sign=sign, legacy="1.13", floatmode="fixed", precision=2)
            a2s(a[0:1].reshape(()), sign=sign)
        scalars(a)
        scalars(a, legacy="2.2")
        scalars(a, legacy="1.13")
        show(a, nanstr="NAN IS LONG", infstr="", sign="+")
        show(a, nanstr="", infstr="\N{INFINITY}finite  ")
        with np.errstate(all="ignore"):
            c = np.empty(a.size, "c16" if d == "f8" else "c8")
            c.real, c.imag = a, a[::-1]
        for legacy in "1.13", "2.2", False:
            a2s(c, legacy=legacy)
            a2s(c, legacy=legacy, sign=" ", precision=2, floatmode="fixed")
            scalars(c, legacy=legacy)
        show(c, nanstr="NAN IS LONG", infstr="i  ")


def layout():
    """Lines, separators and summaries."""
    a = np.arange(24).reshape(2, 3, 4) * 7 - 11
    texts = [", ", "", ",", " \n", "\n", "||", " ", "日 ", "\u3000"]
    for legacy in "1.13", "2.2", False:
        for separator in texts:
            for width in 75, 12, 9:
                a2s(a, separator=separator, max_line_width=width, legacy=legacy)
                a2s(a[0], separator=separator, max_line_width=width, legacy=legacy, threshold=3, edgeitems=1)
        for prefix, suffix in ("x = ", ";"), ("日本", "語語語"), ("", "  )"):
            a2s(a, prefix=prefix, suffix=suffix, max_line_width=20, legacy=legacy)
        for edge in 0, 1, 2, 3, -1, -2, -5, 100:
            for shape in (24,), (4, 6), (2, 3, 4), (1, 24):
                for d in "i8", "f8", "M8[s]", "m8[s]", "c8", "?", "S3":
                    a2s(a.reshape(shape).astype(d), edgeitems=edge, threshold=5, legacy=legacy)
        for width in -5, 0, 1, 1000:
            a2s(a, max_line_width=width, legacy=legacy)
        for width in range(18, 40, 3):
            show(np.arange(9) / 4, linewidth=width, legacy=legacy)
            show(np.array([["ab", "c"], ["d", "efg"]]), linewidth=width, legacy=legacy)
            show(np.arange(5, dtype="i2"), linewidth=width, legacy=legacy)
        for shape in (2000,), (3, 700), (40, 50), (10, 10, 20), (1, 1, 1001):
            for d in "i4", "f8", "U2":
                show(np.broadcast_to(np.arange(shape[-1]).astype(d), shape), legacy=legacy)
        for threshold in 5, 6, 5.5, np.inf, 0, -1:
            a2s(np.arange(6.0), threshold=threshold, edgeitems=1, legacy=legacy)
            show(np.arange(6.0), threshold=threshold, edgeitems=1, legacy=legacy)
        for shape in (0,), (0, 3), (3, 0), (2, 0, 2), (1,), (1, 1), (1, 1, 1, 1), (2, 1, 2, 1):
            for d in "f8", "i4", "U3", "?":
                show(np.ones(shape, d), legacy=legacy)
    # Orders of memory make no difference.
    b = np.arange(60.0).reshape(3, 4, 5)
    for view in b.T, b[::-1, ::2, ::-1], np.asfortranarray(b), b[1:2], b[..., 0]:
        show(view)
        show(view, threshold=4, edgeitems=1)
    # Extremes are taken from what is shown only.
    c = np.zeros((30, 40))
    c[15, 20] = 1e200
    show(c, threshold=100)
    c[0, 0] = 1e200
    show(c, threshold=100)


def integers():
    for d in np.typecodes["AllInteger"]:
        info = np.iinfo(d)
        for values in [info.min, info.max], [0], [1, 10, 100], [info.max], [info.min]:
            for sign in "-", "+", " ":
                a2s(np.array(values, d), sign=sign)
                a2s(np.array(values[0], d), sign=sign)


def structures():
    nested = np.dtype([("x", "f4"), ("y", [("p", "i2", (2,)), ("q", "?")]), ("s", "S3")])
    several = [
        "i4,f8", "f8", [], [("a", "f8")], [("a", "f8", (3,))], [("a", "i4", (2, 0)), ("b", "?")],
        [("a", "?"), ("b", "?", (2,))], [("a", "c8"), ("b", "f2")], [("a", ">f4"), ("b", ">i8")],
        [("t", "M8[D]"), ("d", "m8[s]")], [("s", "U3"), ("b", "S2"), ("v", "V2")], nested,
        [("n", nested, (2,))], [("a", "f8", (2, 3, 8))], [("i", "i8", (12,))],
        {"names": ["a", "b"], "formats": ["i2", "f8"], "offsets": [4, 8], "itemsize": 24},
        {"names": ["it's"], "formats": [">i2"], "titles": ["title"]},
        np.dtype("i1,f8", align=True), [("a", "i4"), ("b", "f4")],
        [("empty", []), ("x", "i1")],
    ]  # fmt: skip
    for spec in several:
        d = np.dtype(spec)
        a = golden.sample(d, (4,), g.rng) if d.names else np.zeros(4, d)
        if d.names:
            for name in d.names:  # times, nans and infinities, too
                if a[name].dtype.kind in "fcMm" and a[name].size:
                    a[name].reshape(-1)[0:1] = "NaT" if a[name].dtype.kind in "Mm" else np.nan
        for legacy in LEGACY:
            show(a, legacy=legacy)
            show(a[1:2].reshape(()), legacy=legacy)
            scalars(a[:2], legacy=legacy)
            a2s(a.reshape(2, 2), legacy=legacy, threshold=3, edgeitems=1, precision=3)
        for opts in {"sign": "+"}, {"sign": " ", "floatmode": "fixed", "precision": 2}, {"suppress": True}:
            show(a, **opts)
            scalars(a, **opts)
        show(a, threshold=0, edgeitems=1)
        scalars(a, threshold=0, edgeitems=2)
        g.case("dtype_text", calls.dtype_text, d)
        g.case("dtype_text", calls.dtype_text, d, scope={"legacy": "1.21"})
        for key in "float_kind", "float", "all", "int", "void", "complex_kind", "str_kind":
            f = {key: "repr"}
            a2s(a, formatter=f)
            scalars(a[:2], formatter=f)
            show(a, formatter=f)
    records = np.array([(1, 2.5), (3, 1e10)], "i4,f4")
    for legacy in LEGACY:
        g.case("array_repr", calls.array_repr, records, scope={"legacy": legacy}, record=True)
        g.case("scalars", calls.scalars, records, scope={"legacy": legacy}, record=True)
        for d in nested, [("s", "S3"), ("e", [])], [("t", "M8[D]")]:
            a = golden.sample(d, 2, g.rng)
            g.case("scalars", calls.scalars, a, scope={"legacy": legacy}, record=True)


def formatters():
    keys = ["bool", "int", "timedelta", "datetime", "float", "longfloat", "complexfloat",
            "longcomplexfloat", "numpystr", "object", "void", "all", "int_kind", "float_kind",
            "complex_kind", "str_kind", "unknown"]  # fmt: skip
    arrays = [np.array([0, 2, 15]).astype(d) for d in "?iBefdgFGSUTMm" if d not in "Mm"]
    arrays += [np.array([5, 60]).view("m8[s]"), np.array([5, 60]).view("M8[s]"), np.array([b"ab", b"c"], "V2")]
    for a in arrays:
        for key in keys:
            a2s(a, formatter={key: "angle"})
        a2s(a, formatter={"all": "angle", "float_kind": "repr", "int_kind": "repr", "str_kind": "dots"})
        a2s(a, formatter={"float": "dots", "float_kind": "repr", "int": "dots", "int_kind": "repr"})
        show(a, formatter={"all": "repr"})
    a = np.arange(8)
    for name in calls.FORMATTERS:
        for legacy in "1.13", False:
            for width in 75, 20:
                f = {"all": name}
                a2s(a, formatter=f, legacy=legacy, max_line_width=width)
                a2s(a.reshape(2, 2, 2), formatter=f, legacy=legacy, max_line_width=width)
                a2s(a, formatter=f, legacy=legacy, max_line_width=width, threshold=4, edgeitems=2)
            show(a[:1].reshape(()), formatter=f, legacy=legacy)
            show(a, formatter=f, legacy=legacy)
    # Formatters of the active options stay active, new ones replace them all.
    scope = {"formatter": {"int": "angle", "float": "angle"}}
    a2s(a, scope=scope)
    a2s(a, scope=scope, formatter={"float": "repr"})


def errors():
    a, i = np.arange(3.0) / 2, np.arange(3)
    for opts in [{"precision": -1}, {"precision": 2**31}, {"precision": 20000, "floatmode": "fixed"},
                 {"precision": -1, "floatmode": "unique"}, {"floatmode": "foo"}, {"sign": "x"},
                 {"legacy": "foo"}, {"legacy": "2.3"}, {"threshold": np.nan},
                 {"floatmode": "unique", "legacy": "1.13"}]:  # fmt: skip
        for x in a, i, a * 1e10, a[1:2].reshape(()), a.astype("c8"), np.array(["x"]), np.array([np.nan]):
            a2s(x, **opts)
            if "legacy" not in opts:
                show(x, **opts)


def options():
    updates = [
        [], [{"precision": 3}], [{"legacy": "1.13"}], [{"legacy": "1.13", "sign": "+"}],
        [{"legacy": "1.13"}, {"sign": " "}], [{"legacy": "1.13"}, {"legacy": False, "sign": " "}],
        [{"formatter": {"int": "repr"}}, {"precision": 2}], [{"formatter": {"int": "repr", "all": "dots"}}],
        [{"threshold": np.inf, "edgeitems": 0}, {"suppress": True, "nanstr": "N", "infstr": "I"}],
        [{"linewidth": 20, "floatmode": "unique"}, {"linewidth": 30}], [{"threshold": np.nan}],
        [{"sign": "bad"}], [{"floatmode": "bad"}], [{"legacy": "2.2"}, {"precision": 1}],
        [{"legacy": "1.21"}], [{"legacy": "1.25"}], [{"legacy": "2.1"}],
    ]  # fmt: skip
    for u in updates:
        g.case("get_options", calls.get_options, *u)


def specs():
    """`format`"""
    several = {
        "?": ["", "d", ">6", "x", "f"], "i4": ["", "d", "#x", "08d", ",", ".2f", "s", "e", "+", "%"],
        "u1": ["c", "b"], "f8": ["", ".3f", "10.2e", "%", "g", "d", "+.1f", ">12"], "f4": ["", ".3f", "g"],
        "f2": ["", ".9g"], "c8": ["", ".2f", "+.1e", "s"], "c16": ["", "20.3f"], "U3": ["", ">6", "^9", "d"],
        "S3": ["", ">10", "d"], "M8[s]": ["", ">30", "%Y"], "m8[s]": ["", ">30", "d"], "V2": ["", ">12"],
        "i4,f8": ["", ">20", "d"],
    }  # fmt: skip
    for d, texts in several.items():
        a = np.array([1, 65]).view(d) if d[0] in "Mm" else None
        if a is None:
            a = np.array([(1, 65), (2, 3.5)], d) if "," in d else np.array([b"ab", b"c"] if d == "V2" else [1, 65], d)
        for spec in texts:
            g.case("format_all", calls.format_all, a, spec)
            g.case("format_all", calls.format_all, a, spec, scope={"legacy": "1.13"})
            g.case("format_array", calls.format_array, a, spec)
            g.case("format_array", calls.format_array, a[:1].reshape(()), spec)


def digits():
    """format_float_positional and format_float_scientific"""
    values = {
        "f2": [0.0, -0.0, 0.1, 1.0, 65504.0, 6e-8, np.nan, np.inf, -np.inf, 3.14],
        "f4": [0.1, 1.0, 16777216.0, 1e-45, 3.4028235e38, -2.5, 123.456],
        "f8": [0.1, 1.0, -2.5, 1e22, 1e23, 5e-324, 1.7976931348623157e308, 123456.789, 0.5, np.nan],
        "g": [1.0, 0.5, -0.0, 1234.0], "i4": [0, 1, -20], "?": [False, True], "u8": [2**64 - 1],
    }  # fmt: skip
    both = [{}, {"precision": 0}, {"precision": 3}, {"precision": 30}, {"unique": False, "precision": 5},
            {"unique": False, "precision": 0}, {"unique": False}, {"sign": True}, {"pad_left": 10},
            {"min_digits": 5}, {"min_digits": 0}, {"precision": 2, "min_digits": 3}, {"precision": 6, "min_digits": 3},
            {"precision": 0, "min_digits": 3}, {"precision": -1}, {"pad_left": -1}, {"min_digits": -1}, {"trim": "x"},
            {"trim": "abc"}, {"precision": 2**31}, {"pad_left": 2**31}]  # fmt: skip
    for trim in "k.0-":
        both += [{"trim": trim}, {"trim": trim, "precision": 2}, {"trim": trim, "unique": False, "precision": 4},
                 {"trim": trim, "min_digits": 4}]  # fmt: skip
    positional = [{"fractional": False, "precision": p} for p in (0, 1, 3, 25)]
    positional += [{"fractional": False}, {"fractional": False, "min_digits": 6}, {"pad_right": 8}, {"pad_right": -1},
                   {"pad_left": 4, "pad_right": 4, "precision": 2}, {"fractional": False, "unique": False, "precision": 3},
                   {"pad_right": 2**31}, {"pad_left": 20000}, {"unique": False, "precision": 17000}]  # fmt: skip
    scientific = [{"exp_digits": n} for n in (-1, 0, 1, 3, 5, 9, 2**31)]
    for d, v in values.items():
        a = np.array(v, d)
        for opts in both + positional:
            g.case("positional", calls.positional, a, **opts)
        for opts in both + scientific:
            g.case("scientific", calls.scientific, a, **opts)
    others = [np.array([1.5 + 2j, -3j], "F"), np.array([1.5 + 2j]), np.array([1, 2]).view("M8[s]"),
              np.array([1]).view("M8[D]"), np.array([-(2**63)]).view("M8[s]"), np.array([7]).view("M8[ns]"),
              np.array([1]).view("m8[s]"), np.array([3]).view("m8[Y]"), np.array([-(2**63)]).view("m8[s]"),
              np.zeros(1, "i4,i4"), np.array([b"ab"], "V2")]  # fmt: skip
    for a in others:
        g.case("positional", calls.positional, a)


def texts():
    """Casts to strings use `str`, which depends on the mode."""
    for d in "efdFD":
        a = np.array([0.1, 1e10, 123456789.0, 1.0, 1e16, np.nan, 2 / 3], "D").astype(d) * (1 + 1j if d in "FD" else 1)
        for legacy in LEGACY:
            for to in "S", "U":
                g.case("to_text", calls.to_text, a, np.dtype(to), scope={"legacy": legacy})
            vstrings.case("to_text", calls.to_text, a, np.dtype("T"), scope={"legacy": legacy})


def main():
    for part in dtypes, times, floats, layout, integers, structures, formatters, errors, options, specs, digits, texts:
        part()
    g.save()
    vstrings.save()


if __name__ == "__main__":
    with np.errstate(all="ignore"):
        main()
