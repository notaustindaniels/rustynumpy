"""Text of masked arrays: `str`, `repr` and `format`, with all kinds of print options."""

import itertools

import golden
import numpy as np
from ma_scenario import MASKED, R, S, run
from numpy import ma

g = golden.Golden("ma", "masked_print", duplicates="skip")
objects = golden.Golden("ma", "masked_print_objects", duplicates="skip")
times = golden.Golden("ma", "masked_print_times", duplicates="skip")
vstrings = golden.Golden("ma", "masked_print_vstrings", duplicates="skip")
AB = np.dtype([("a", "i4"), ("b", "f8")])
NESTED = np.dtype([("a", "i2"), ("n", [("x", "f4"), ("y", "S2")]), ("s", "f8", (2,))])
LEGACY = ["1.13", "1.21", "1.25", "2.1", "2.2"]


def needs_cast(s):
    """Does a step cast to the dtype of the array?"""
    return "enabled" in s[4] or s[0] in ("set_fill_value", "astype", "format")


def record(op, f, steps, to):
    """Put the steps that cast times or texts of any length into files of their own."""
    dtype = getattr(steps[0][3][0], "dtype", np.dtype("f8"))
    kinds = {d.char for d in ([dtype] if dtype.names is None else [dtype[n] for n in dtype.names])}
    for chars, special in (("Mm", times), ("T", vstrings)):
        if to is g and kinds & set(chars):
            if any(needs_cast(s) or "fill_value" in s[4] for s in steps):
                special.case(op, f, *steps)
            steps = [s for s in steps if not needs_cast(s)]
            if "fill_value" in steps[0][4] or any(s[2] == "y" for s in steps):
                return
    if len(steps) > 1:
        to.case(op, f, *steps)


def scenario(*steps, to=g):
    record("scenario", run, steps, to)


def text_steps(*steps):
    """What the steps after the first one give, without the state of the arrays."""
    return [result for result, _ in run(*steps)[1:]]


def only_texts(*steps, to=g):
    record("texts", text_steps, steps, to)


def new(data, *args, to="x", **kwargs):
    return S("new", data, *args, to=to, on=None, **kwargs)


def texts(*modes, on="x"):
    """`str` and `repr` with each of the options."""
    return [S(op, on=on, **mode) for mode in modes or ({},) for op in ("str", "repr")]


def every(shape):
    """Masks: nothing, a few elements, all."""
    n = int(np.prod(shape))
    return [(np.arange(n) % k == r).reshape(shape) for k, r in ((3, 1), (1, 0), (1, 5))]


OLD = [{"options": {"legacy": v}} for v in LEGACY]
FILLED = {"enabled": False}

# --- dtypes ----------------------------------------------------------------------

skipped = {"O", "g", "G"}  # The port has no `longdouble` that is larger than a double.
for d in [d for d in golden.ALL_DTYPES if d.char not in skipped] + [
    np.dtype(t) for t in (">f2", ">c8", ">u4", "M8[Y]", "M8[us]", "M8[ns]", ">m8[D]", "M8[25s]", "m8", "V3", "S0", "U0")
]:
    a = np.zeros(3, d) if d.itemsize == 0 else golden.special(d)
    a = a[:7]
    if d.char == "T":
        a = a.copy()
    for mask in every(a.shape):
        only_texts(new(a, mask=mask), *texts({}, FILLED, *OLD[:1]))
    only_texts(new(a), *texts({}, FILLED, *OLD[:1]))
    only_texts(new(a, mask=every(a.shape)[0]), *texts(*OLD[1:]))
    only_texts(new(a[:0]), *texts({}, *OLD[:1]))
    only_texts(new(a[:0], mask=np.zeros(0, bool)), *texts())
    for item in a[:3]:
        for mask in (True, False, None):
            kwargs = {} if mask is None else {"mask": mask}
            item = np.array(item, d)
            only_texts(new(item, **kwargs), *texts({}, FILLED, *OLD[:1]), S("format", ""), S("format", "12"))
# `repr` has the name of the dtype, which depends on the size of `long double`.
long_texts = [S("str", **mode) for mode in ({}, FILLED, *OLD)] + texts(*OLD[:1])
long = np.array([1.5, -2.0, 0.0], "g")
only_texts(new(long, mask=[1, 0, 0]), *long_texts)
only_texts(new(long[1:2].reshape(()), mask=False), *long_texts)
only_texts(new(long.astype("G"), mask=[0, 0, 1]), *long_texts)
missing = np.array(["a", None, "b\n", "--"], np.dtypes.StringDType(na_object=None))
only_texts(new(missing, mask=[1, 0, 0, 0]), *texts({}, FILLED))
only_texts(new(np.array(["nan", np.nan], np.dtypes.StringDType(na_object=np.nan)), mask=[0, 0]), *texts())

# --- shapes ------------------------------------------------------------------------

SHAPES = [(1,), (5,), (40,), (1, 1), (1, 4), (4, 1), (1, 40), (3, 2), (1, 1, 3), (1, 2, 3), (2, 1, 3), (0, 3), (2, 0), (1, 1, 1, 2)]
for shape in SHAPES:
    a = np.arange(np.prod(shape)).reshape(shape)
    for data in (a, a / 4, a.astype("S"), a.astype("i4")):
        for mask in every(shape):
            only_texts(new(data, mask=mask), *texts({}, FILLED, {"options": {"linewidth": 30}}, *OLD[:1]))
        only_texts(new(data), *texts({}, *OLD[:1]))
    for name in ("matrix", "a_very_long_name", "m"):
        only_texts(new(a, mask=every(shape)[0]), *texts({"name": name}, {"name": name} | OLD[0]))

# Longer arrays, which `threshold` and the class attributes shorten.
BIG = [np.arange(1001), np.arange(1500.0) / 8, np.arange(1501), np.arange(5000), np.arange(1500).reshape(3, 500),
       np.arange(1200).reshape(300, 4), np.arange(12321).reshape(111, 111), np.arange(2240).reshape(4, 5, 112),
       np.arange(99), np.arange(101).reshape(1, 101), np.arange(2002).reshape(2, 7, 143)]  # fmt: skip
for a in BIG:
    for mask in (np.arange(a.size).reshape(a.shape) % 3 == 0, np.zeros(a.shape, bool)):
        if a.size > 3000:
            mask, a = mask.astype("?"), a.astype("i2")
        steps = texts({}, {"options": {"threshold": 5}}, {"widths": (4, 10)}, {"widths": (5, 11)}, *OLD[:1])
        only_texts(new(a, mask=mask), *steps, *texts({"options": {"edgeitems": 1}, "widths": (3, 3)}, {"widths": (1, 1)}))
    only_texts(new(a), S("repr"), S("str", **FILLED))
only_texts(new(np.arange(120), mask=[1, 0, 0] * 40), *texts({"options": {"threshold": np.inf}}, {"options": {"threshold": 0}}))
only_texts(new(np.arange(12).reshape(3, 4), mask=True), *texts({"widths": (0, 0)}, {"widths": (2, 2)}, {"widths": (3, 0)}))

# --- records -----------------------------------------------------------------------


def records(dtype, n=3):
    out = np.zeros(n, dtype)
    for i, name in enumerate(out.dtype.names):
        field = out[name]
        if field.dtype.names:
            field["x"] = np.arange(n) + 0.5
            field["y"] = [b"p", b"qq", b"r"][:n]
        else:
            field[...] = (np.arange(n) * 2 + i).reshape((n,) + (1,) * (field.ndim - 1))
    return out


TITLES = np.dtype({"names": ["a", "b"], "formats": ["i4", "f8"], "titles": ["A", None], "offsets": [3, 9]})
RECORDS = [records(d) for d in (AB, NESTED, TITLES, [("a", "i4")], [("s", "f8", (2, 2)), ("t", "U2")], [("e", "i4", (0,))])]
RECORDS += [np.zeros(2, [("v", "V3"), ("n", [("m", [("k", "?")]), ("c", "c8")], (2,))]), np.zeros(2, [("l", "u1", (1200,))]),
            np.zeros(2, []), np.zeros((2, 2), "i4,M8[D],m8[s]"), np.zeros(1100, "i2,i2")]  # fmt: skip
for a in RECORDS:
    dtype = ma.make_mask_descr(a.dtype)
    some = np.zeros(a.shape, dtype)
    if dtype.itemsize:
        some = (np.arange(a.size * dtype.itemsize) % 3 == 0).view(dtype).reshape(a.shape)
    first = (0,) * a.ndim
    for mask in (some, True, False) if a.dtype.names else (some,):
        modes = ({}, FILLED, {"display": "N/A"}, {"options": {"threshold": 3, "edgeitems": 1}}, *OLD[:3])
        only_texts(new(a, mask=mask), *texts(*modes), *(S("record_str", first, **mode) for mode in modes))
        only_texts(
            new(a[first], mask=mask if mask is not some else some[first]),
            *texts({}, FILLED, *OLD[:3]),
            S("format", ""),
            S("format", "30"),
            S("format", ".2f"),
        )
    only_texts(new(a), *texts({}, *OLD[:1]), S("record_str", first), S("record_repr", first), S("format_get", first, "9"))
for masked in (True, False):
    void = np.array([b"abc", b"de"], "V3")
    kwargs = {"mask": [1, 0]} if masked else {}
    only_texts(new(void, **kwargs), S("record_str", 1), S("record_repr", 1), S("format_get", 0, ""), S("format_get", 0, "4"))
    only_texts(new(void, **kwargs), *texts({}, FILLED, *OLD))

# --- options ------------------------------------------------------------------------

DATA = [np.array([0.0, 1.0, -2.5, 1 / 3]), np.array([1, 22, 333]), np.array([[1 + 1j, 2]]), np.array([True, False]),
        np.array(["a", "b"]), records(AB), np.array([1.5e10, 1e-10])]  # fmt: skip
KEYS = ["all", "object", "int", "int_kind", "bool", "float_kind", "numpystr"]
for a in DATA:
    mask = ma.make_mask_none(a.shape, a.dtype)
    mask.flat[0] = (True,) * len(a.dtype.names) if a.dtype.names else True
    options = [{"precision": 2}, {"suppress": True}, {"sign": "+"}, {"floatmode": "fixed"}, {"linewidth": 12}, {"nanstr": "?"},
               {"threshold": 1, "edgeitems": 1}, {"threshold": 0, "edgeitems": 0}]  # fmt: skip
    for kwargs in ({"mask": mask}, {}):
        only_texts(new(a, **kwargs), *texts(*({"options": o} for o in options)))
        only_texts(new(a, **kwargs), *texts(*({"display": d} for d in ("", "日本", "a\nb", "masked", "longer than the elements"))))
        only_texts(new(a, fill_value=7, **kwargs), *texts({}, FILLED, FILLED | OLD[0]))
        for key, f in itertools.product(KEYS, ("angle", "fail")):
            mode = {"options": {"formatter": {key: f}}}
            for to, keep in ((g, key not in ("all", "object")), (objects, key in ("all", "object"))):
                if keep:
                    only_texts(new(a, **kwargs), *texts(mode, mode | FILLED), to=to)
only_texts(new([1, 2], mask=[1, 0]), S("format", ""), S("format", "3"), S("str", **FILLED), S("repr", **FILLED))
only_texts(new([1, 2], mask=[1, 0]), *(S("format_get", 0, s, **k) for s in ("", "5", "x") for k in ({}, FILLED, {"display": "?"})))
only_texts(new(np.array(3.14159), mask=True), *(S("format", s) for s in ("", "8.2f", "x", ">12", "e")), S("fill_value"))

# --- fill values --------------------------------------------------------------------

for d, fills in {
    "i8": (0, 999999), "i4": (5,), "u1": (3,), "f4": (0.1,), "f8": (0.1, np.nan), "c16": (1j,), "?": (False,),
    "S3": ("abc", b"x"), "U3": ("abc", "'"), "S1": ("abc",), "M8[D]": (np.datetime64("2001-01-01"),),
    "m8[s]": (np.timedelta64(3, "s"),), "V3": (np.void(b"abc"),), ">i4": (5,),
}.items():  # fmt: skip
    a = np.zeros(2, d)
    for fill in fills:
        scenario(new(a, mask=[1, 0], fill_value=fill), *texts({}, FILLED, *OLD), S("fill_value"))
        scenario(new(a, mask=[1, 0]), S("repr"), S("set_fill_value", fill), S("repr"), S("astype", np.dtype("U7"), to="y"), S("repr", on="y"))
scenario(new(np.zeros(2), mask=[1, 0], fill_value=np.array([1.5, 2])), *texts({}, *OLD[:1]))
scenario(new(np.zeros(2, "S2"), mask=[1, 0], fill_value=np.array([b"a", b"b"])), *texts({}, *OLD[:1]))
scenario(new(records(AB), mask=True, fill_value=(1, 2.5)), *texts({}, FILLED, *OLD[:1]), S("record_str", 0, **FILLED))
scenario(new(np.asfortranarray(np.arange(6).reshape(2, 3)), mask=np.array([[1, 0, 0], [0, 1, 1]])), *texts(), S("T", to="y"), S("repr", on="y"))
# After test_str_repr, test_0d_unicode and test_fancy_printoptions of test_core.py.
scenario(new([0, 1, 2], mask=[False, True, False]), *texts({}, *OLD))
scenario(new(np.arange(2000), mask=False), S("set", slice(1, 50), MASKED), *texts({}, *OLD[:1]))
scenario(new(np.arange(10000), mask=False), S("set", slice(1, 50), MASKED), *texts({}, *OLD[:1]))
scenario(new("café"), *texts({}, *OLD[:1]))
scenario(new(np.array("café"), mask=False), *texts({}, *OLD[:1]))
fancy = np.dtype([("x", int), ("y", [("t", int), ("s", float)])])
fancy = np.array([(1, (2, 3.0)), (4, (5, 6.0))], fancy)
scenario(new(fancy, mask=[(1, (0, 1)), (0, (1, 0))]), *texts({}, {"display": "-X-"}), S("get", 1, to="y"), S("record_str", 0, display="-X-"))
scenario(new(np.array([7, 8]), mask=[0, 1]), S("get", 0, to="y"), *texts(on="y"))

# --- objects --------------------------------------------------------------------------

THINGS = np.empty(8, object)
THINGS[:] = [1, "a'b", None, 2.5, [1, 2], (1, [2]), b"x", 1j]
for a in (THINGS, THINGS[:4].reshape(2, 2), THINGS[4:5], np.array([(1, None), (2, "x")], "i4,O")):
    masks = every(a.shape) if a.dtype == object else [[(1, 0), (0, 1)]]
    for mask in masks:
        scenario(new(a, mask=mask), *texts({}, FILLED, {"display": "?"}, *OLD), to=objects)
    scenario(new(a), *texts({}, FILLED, *OLD), to=objects)
    scenario(new(a, mask=masks[0], fill_value=3), *texts({}, FILLED), to=objects)
for i in range(8):
    for kwargs in ({}, {"mask": True}, {"mask": False}):
        scenario(new(THINGS[i : i + 1].reshape(()), **kwargs), *texts({}, FILLED, *OLD[:1]), to=objects)
        if i not in (4, 5):
            scenario(new(THINGS[i : i + 1], **kwargs), S("format_get", 0, ""), to=objects) if kwargs.get("mask") else None

g.save()
objects.save()
times.save()
vstrings.save()
