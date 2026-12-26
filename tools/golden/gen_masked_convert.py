"""Masked arrays as lists, bytes and structured arrays, `x.flat`, and records (`mvoid`)."""

import warnings

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, T, run
from numpy import ma
from random_index import pick, random_index, relayout, values

g = golden.Golden("ma", "masked_convert", duplicates="skip")
objects = golden.Golden("ma", "masked_convert_objects", duplicates="skip")
times = golden.Golden("ma", "masked_convert_times", duplicates="skip")
AB = np.dtype([("a", "i4"), ("b", "f8")])
NESTED = np.dtype([("a", "i2"), ("n", [("x", "f4"), ("y", "S2")]), ("s", "f8", (2,))])
DEEP = np.dtype([("a", "i2"), ("n", [("x", "f4"), ("m", [("y", "S2"), ("z", "?")])])])


def scenario(*steps, to=g):
    to.case("scenario", run, *steps)


def new(data, *args, to="x", **kwargs):
    return S("new", data, *args, to=to, on=None, **kwargs)


def f(op, *args, to="r", **kwargs):
    return S(op, *args, to=to, on=None, **kwargs)


def some(a, k=3):
    dtype = ma.make_mask_descr(a.dtype)
    n = int(np.prod(a.shape)) * dtype.itemsize
    if n == 0:
        return np.zeros(a.shape, dtype)
    return (np.arange(n) % k == 0).view(dtype).reshape(a.shape)


def records(dtype, n=3):
    dtype = np.dtype(dtype)
    size = n * dtype.itemsize
    a = np.zeros(n, dtype)
    for name in dtype.names or ():
        try:
            a[name] = np.arange(a[name].size).reshape(a[name].shape)
        except (TypeError, ValueError):
            pass
    return a


ARRAYS = [np.arange(4), np.arange(6.0).reshape(2, 3) / 4, np.asfortranarray(np.arange(6, dtype=">i2").reshape(2, 3)), np.array(5),
          np.zeros((2, 0)), np.zeros(0, "i4"), np.array([True, False]), np.array(["ab", "c'"]), np.array([b"a", b""]),
          np.array([1 + 2j, 0], "c8"), np.array([b"abc", b"de"], "V3"), np.arange(8, dtype="u1").reshape(2, 2, 2)[:, :, ::-1],
          np.array([0.1, 2], "f4"), np.array(["2001-02-03", "NaT"], "M8[D]"), np.array([1, 2], "m8[ns]"), np.array(["2001-01-01T12"], "M8[us]"),
          np.array([2**64 - 1], "u8"), np.array([5, 90061], "m8[s]")]  # fmt: skip
STRUCTURED = [records(d) for d in (AB, NESTED, DEEP, [("s", "f8", (1,))], [("e", "i4", (0,))], [("v", "V3"), ("t", "U2")],
              {"names": ["a", "b"], "formats": ["i4", "f8"], "titles": ["A", None], "offsets": [3, 9]}, [("n", AB, (2,))],
              [("f", "f4", (2,)), ("g", "f4")], [("f", "f4", (2, 2))], "i4,?", "S2,S3", "u8,i4", "f4,c8", "i1,?,i2")]  # fmt: skip
STRUCTURED += [np.zeros(2, []), records(AB, 4).reshape(2, 2), records(AB, 0), records(AB, 0).reshape(2, 0), records(AB, 1).reshape(()),
               np.zeros(2, "i4,M8[ns]"), np.zeros(2, "?,?")]  # fmt: skip

for a in ARRAYS + STRUCTURED:
    first = (0,) * a.ndim
    masks = [NOMASK, some(a), some(a, 2), True, False]
    for mask in masks:
        fills = [0, "7", MASKED] if not a.dtype.names else [0, MASKED]
        is_time = any(d.kind in "Mm" for d in [a.dtype, *(a.dtype[n] for n in a.dtype.names or ())])
        zero = [] if is_time else [0]
        fills = [MASKED] if is_time else fills
        steps = [new(a, mask=mask), S("tolist"), *(S("tolist", v) for v in fills), S("tobytes"), S("tobytes", None, "F")]
        # `filled` copies the fields, so that the bytes between them are not initialized.
        if a.dtype.names and a.dtype.itemsize != sum(a.dtype[n].itemsize for n in a.dtype.names):
            steps = [s for s in steps if s[0] != "tobytes"]
        else:
            steps += [S("tobytes", 0, order) for order in "CA" for _ in zero]
        scenario(*steps, to=times if is_time else g)
        if is_time:
            scenario(new(a, mask=mask), S("tolist"), S("tobytes") if mask is NOMASK else S("recordmask"))
        scenario(new(a, mask=mask, hard_mask=True, fill_value=None), S("toflex"), S("torecords"), S("flat_iter"), S("flat_get", slice(None), to="y"))
        if a.ndim:
            scenario(new(a, mask=mask), S("flat_get", 0), S("flat_get", -1), S("flat_get", [1, 0], to="y"), S("flat_get", slice(None, None, -2), to="z"))
        if a.dtype.kind == "V" and a.size:
            scenario(new(a, mask=mask), S("record_tolist", first), S("record_iter", first), S("record_len", first), S("record_str", first)) if a.dtype.names or mask is NOMASK else None
        # The mask of an empty array has the dtype float64 in NumPy.
        if not a.dtype.hasobject and (a.size and a.dtype.itemsize or mask is NOMASK):
            both = [f("flatten_structured_array", R("x"))] if a.size and a.dtype.itemsize else []
            fields = a.dtype.names
            scenario(new(a, mask=mask), *both, f("flatten_structured_array", a)) if fields != () else None
    scenario(new(a, mask=some(a)), S("tofile"), S("isMaskedArray", R("x"), on=None), S("ma_harden"), S("ma_soften"))
for v in (MASKED, 3, [1, 2], np.arange(2), None, "a"):
    scenario(f("isMaskedArray", v))

# --- fromflex ---------------------------------------------------------------------------

FLEX = [np.zeros(3, [("_data", "i4"), ("_mask", "?")]), np.array([(1, 0), (2, 1)], [("_mask", "i2"), ("_data", "f4")]), np.zeros(3, "i4,f4"), np.zeros(3),
        np.zeros(2, [("_data", AB), ("_mask", ma.make_mask_descr(AB))]), np.zeros(2, [("_data", "i4")]), np.zeros(2, [("_data", "i4"), ("_mask", "?", (2,))]),
        np.array((1, 1), [("_data", "i4"), ("_mask", "?")]), np.zeros((2, 2), [("_data", "i4", (3,)), ("_mask", "?", (3,))])]  # fmt: skip
for a in FLEX:
    scenario(f("fromflex", a), S("set", 0, MASKED, on="r"))

# --- flat -------------------------------------------------------------------------------

FLAT_INDICES = [0, 1, -1, 6, -7, slice(1, 4), slice(None), slice(None, None, -1), slice(4, 1), ..., (), (1,), (1, 2), [1, 2], np.array([[1, 5]]),
                np.array([1, 0, 0, 1, 0, 0], bool), np.array([True, False]), True, False, None, "a", (slice(1, 3),), np.array(1), (None, 0), (0, None),
                (..., 0), (..., ...), [7], [-7], [1, 7, 2], np.int64(2), np.array(True), [5, 5, -1], np.array([1.5]), np.array([2, 3], "u1"),
                np.ones((2, 3), bool), np.zeros(6, bool), slice(0, 6, 4)]  # fmt: skip
SETS = [9, MASKED, [7, 8], 1.7, L(MASKED, 5.0), [], np.array([[1, 2], [3, 4]]), R("y"), "a", [1, 2, 3]]
Y = new([7, 8, 9], mask=[1, 0, 0], to="y")
GRID = np.arange(6).reshape(2, 3)
LAYOUTS = [GRID, np.asfortranarray(GRID), GRID[::-1, ::-1], GRID.astype("f4")]
for a in LAYOUTS:
    for mask in (NOMASK, np.array([[0, 1, 0], [0, 0, 1]], bool)):
        for i in range(0, len(FLAT_INDICES), 6):
            scenario(new(a, mask=mask), *(S("flat_get", j, to="r") for j in FLAT_INDICES[i : i + 6]))
        for j, i in enumerate(FLAT_INDICES):
            k = 3 * j + LAYOUTS.index(a) if a is GRID else j
            scenario(new(a, mask=mask), Y, *(S("flat_set", i, SETS[(k + n) % len(SETS)]) for n in range(3)))
for i, j in ((slice(1, None), R("x")), ([3, 2, 1], DATA("x")), (slice(None, None, -1), R("x")), (slice(None), MASK("x"))):
    scenario(new(np.arange(6), mask=[1, 0, 0, 0, 1, 0]), S("flat_set", i, j))
scenario(new(GRID, mask=True, hard_mask=True), S("flat_set", 0, 5), S("flat_set", slice(2), [1, 2]), S("write_data", (0, 0), 1), S("flat_set", 1, MASKED))
scenario(new(np.array(3), mask=True), S("flat_get", 0), S("flat_set", 0, 5), S("flat_get", 0), S("flat_set", slice(None), [7, 8]), S("flat_get", ...), S("flat_get", [0, 0]))
AB3 = records(AB)
AB3_MASK = np.array([(1, 0), (0, 0), (1, 1)], ma.make_mask_descr(AB))
for a, mask in ((AB3, AB3_MASK), (AB3, NOMASK), (records(NESTED), True), (np.array([b"abc", b"de", b"f"], "V3"), [1, 0, 0])):
    scenario(new(a, mask=mask), S("flat_iter"), S("flat_get", 1), S("flat_get", [1, 0], to="y"), S("flat_get", slice(1, 3), to="z"))
    scenario(new(a, mask=mask), S("flat_set", 0, MASKED), S("flat_set", 1, R("x")), S("flat_set", slice(1, 3), MASKED), S("flat_set", slice(1, 3), R("x")))
# After test_flat.
scenario(new([[1, 2, 3]], mask=[[0, 0, 1]]), S("copy", to="y"), S("flat_set", slice(None), R("y")), S("flat_set", 0, 7), S("flat_set", -1, 9), S("flat_iter"))
scenario(new([[1, 2], [3, 4]], mask=[[0, 1], [1, 0]]), S("T", to="y"), S("flat_iter", on="y"), S("flat_set", slice(0, 2), 9, on="y"), S("flat_get", ..., to="z"))
rng = g.rng
for _ in range(250):
    shape = pick(rng, [(3,), (2, 3), (3, 2), (2, 1, 2), (1,), (4,)])
    a = relayout(rng, values(np.dtype(pick(rng, ["i4", "f8", "u1", "S2", ">f4", "?"])), shape, int(rng.integers(0, 50))))
    steps = [new(a, mask=pick(rng, [NOMASK, rng.random(shape) < 0.4]))]
    for _ in range(4):
        # Truth values that are no arrays have an error of their own.
        index = random_index(rng, (a.size,), 0.2, 0.05)
        index = tuple(np.array(i) if isinstance(i, bool | np.bool) else i for i in index)
        index = index[0] if len(index) == 1 else index
        if isinstance(index, float | np.floating):
            continue
        n = int(rng.integers(0, 4))
        value = pick(rng, [MASKED, "1" if a.dtype.kind == "S" else 1, values(a.dtype, (n,), 3), R("x"), DATA("x")])
        steps += [S("flat_get", index, to="y"), S("flat_set", index, value)] if rng.integers(0, 2) else [S("flat_get", index)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario(*steps)

# --- mvoid -------------------------------------------------------------------------------

BITS = np.array((1, 0), "?,?")
MASKS = [None, True, False, 5, 0, -1, 2**40, np.bool(True), np.array(True), np.array(3), [1, 0], [True, False], (1, 0), (0, 0), (1, 1), (1,), "ab", b"x", 1.5,
         BITS, BITS[()], np.array([True, False]), np.array([(1, 0)], ma.make_mask_descr(AB)), R("rec"), MASK("rec"), MASKED, [(1, 0)], NOMASK]  # fmt: skip
REC = new(np.array((3, 4.5), AB), mask=(1, 0), fill_value=(8, 9), to="rec")
for mask in MASKS:
    scenario(
        REC,
        f("mvoid", (1, 2.5), mask=mask, dtype=AB),
        f("mvoid_str", (1, 2.5), mask=mask, dtype=AB),
        f("mvoid", DATA("rec"), mask=mask),
        f("mvoid", R("rec"), mask=mask, copy=True),
        f("mvoid_str", DATA("rec"), mask=mask),
        f("mvoid_str", np.array(b"abc", "V3"), mask=mask),
    )
VOID = np.array(b"abc", "V3")
for bits in (b"\0", b"\1", b"\0\1", b"\0\0"):
    scenario(f("mvoid_str", VOID, mask=np.array(bits, f"V{len(bits)}")), f("mvoid", VOID, mask=np.array(bits, f"V{len(bits)}")))
scenario(REC, f("mvoid", (1, 2.5), dtype=AB, fill_value=3), f("mvoid", (1, 2.5), dtype=AB, hardmask=True), f("mvoid", R("rec"), fill_value=(1, 2)))
scenario(REC, f("mvoid", (1, 2.5), dtype=AB, fill_value="a"), f("mvoid", 3), f("mvoid", [1, 2]), f("mvoid", (1, 2, 3), dtype=AB), f("mvoid", MASKED))
scenario(REC, f("mvoid_str", 3), f("mvoid_str", [1, 2]), f("mvoid_str", 3, mask=(0,)), f("mvoid_str", MASKED), f("mvoid_str", R("rec")))
# After test_mvoid_getitem, test_mvoid_iter and test_mvoid_multidim_print.
ITER = np.array([(1, 2), (3, 4)], [("a", int), ("b", int)])
scenario(new(ITER, mask=[(0, 0), (1, 0)]), S("record_iter", 0), S("record_iter", 1), S("record_tolist", 1), S("record_len", 1), S("record_str", 1))
WIDE = np.array([([1, 2, 3], 1.0)], [("a", "<f8", (3,)), ("b", "<f8")])
scenario(new(WIDE, mask=[([False, True, False], False)], fill_value=999999), S("record_str", 0), S("record_get", 0, "a", to="y"), S("str", on="y"), S("record_tolist", 0))

# --- objects ---------------------------------------------------------------------------------

THINGS = np.empty(6, object)
THINGS[:] = [1, "ab", None, 2.5, b"x", 1j]
for a in (THINGS, THINGS.reshape(2, 3), THINGS[1:2].reshape(()), np.array([(1, None), (2, "x")], "i4,O"), np.array([(1, 3), (2, 2.5)], "i4,O")):
    for mask in (NOMASK, some(a), True):
        scenario(new(a, mask=mask), S("tolist"), S("tolist", 0), S("flat_iter"), S("toflex"), S("flat_set", 0, MASKED) if a.ndim else S("fill_value"), to=objects)
        if a.dtype.names:
            scenario(new(a, mask=mask), f("flatten_structured_array", R("x")), S("record_tolist", 0), S("record_iter", 0), to=objects)
scenario(new(THINGS, mask=[1, 0, 0, 0, 0, 0], hard_mask=True), S("set", 0, 5), S("set", 1, 5), S("set", 2, None), S("set", slice(2), 7), to=objects)
scenario(f("flatten_structured_array", THINGS[1:2]), f("flatten_structured_array", THINGS[2:3]), to=objects)
scenario(f("flatten_structured_array", np.zeros(2, "i4,M8[D]")), f("flatten_structured_array", np.zeros(2, "m8[s],i2")), to=objects)
scenario(new(np.array([(1, 5)], "i4,m8[ns]")), f("flatten_structured_array", np.array([("NaT", "NaT")], "M8[D],M8[D]")), to=objects)

g.save()
objects.save()
times.save()
