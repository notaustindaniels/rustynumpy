"""Random calls of the functions of numpy.ma.extras."""

import golden
import ma_extras
import numpy as np
from ma_scenario import DATA, MASKED, L, R, S, run
from random_index import pick, relayout, values

TOPICS = {
    "ma_extras_random": (["i4", "f8", "f8", "?", "u1", ">i2", "f4", "c8", "f2", "i8"], 3200),
    "ma_extras_random_objects": (["O", "O", "f8", "i4"], 250),
    "ma_extras_random_times": (["M8[D]", "m8[s]", ">M8[s]", "m8[ms]", "i4", "f8"], 450),
}
SHAPES = [(), (1,), (3,), (5,), (7,), (2, 3), (3, 4), (3, 3), (3, 1), (2, 1, 3), (0,), (0, 2), (2, 2, 2)]
TWO = [(3, 4), (4, 3), (2, 5), (5, 2), (1, 4), (4, 1), (3, 3)]


def array(shape, dtype=None, spread=None):
    dtype = pick(rng, DTYPES) if dtype is None else np.dtype(dtype)
    spread = int(rng.integers(0, 50)) if spread is None else spread
    a = relayout(rng, values(dtype, shape, spread))
    return a.view(a.dtype.newbyteorder("=")) if a.dtype.isnative else a


def random_mask(shape):
    return rng.random(shape) < pick(rng, [0.2, 0.4, 0.7, 0.0, 1.0])


def new(a, to="x", none=0.25):
    kwargs = {}
    if rng.random() >= none:
        kwargs["mask"] = random_mask(a.shape)
    if rng.integers(0, 5) == 0:
        kwargs["hard_mask"] = True
    if rng.integers(0, 5) == 0 and a.dtype.kind != "c":
        kwargs["fill_value"] = 3
    return S("new", a, on=None, to=to, **kwargs)


def E(name, *args, **kwargs):
    return S("e." + name, *args, on=None, to="z", **kwargs)


def small(shape, dtype=None):
    """An array with few different values."""
    dtype = pick(rng, DTYPES) if dtype is None else np.dtype(dtype)
    if dtype.kind in "Mm":
        return rng.integers(0, 4, shape).astype("i8").astype(dtype)
    a = rng.integers(0, 4, shape).astype(dtype)
    if dtype.kind in "fc" and a.size and rng.integers(0, 3) == 0:
        a = np.where(rng.random(shape) < 0.3, pick(rng, [np.nan, np.inf, -0.0]), a).astype(dtype)
    return a


def axis_of(shape, many=0.3, none=0.3):
    if rng.random() < none or not shape:
        return None
    if rng.random() < many:
        n = len(shape)
        return tuple(int(i) for i in rng.permutation(n)[: int(rng.integers(1, n + 1))])
    return int(rng.integers(-len(shape), len(shape)))


def one(axis, shape):
    return axis if isinstance(axis, int) else -1 if shape else 0


def steps():
    op = pick(rng, "median median average average unique sets sets sets join join apply apply over cov cov compress mask places places ediff1d mr_ misc".split())
    shape = pick(rng, SHAPES)
    if op == "median":
        a = pick(rng, [array, small])(shape)
        axis = axis_of(shape)
        kwargs = {}
        if rng.integers(0, 3) == 0:
            kwargs["keepdims"] = True
        if rng.integers(0, 4) == 0:
            kwargs["overwrite_input"] = True
        return [new(a, none=0.1), E("median", R("x"), axis, **kwargs), S("copy", on="x")]
    if op == "average":
        axis = axis_of(shape)
        kwargs = {"returned": True}
        if rng.integers(0, 3) == 0:
            kwargs["keepdims"] = True
        base = [new(array(shape))]
        if rng.integers(0, 4):
            wshape = shape
            if axis is not None and rng.integers(0, 2):
                axes = axis if isinstance(axis, tuple) else (axis,)
                wshape = tuple(shape[i] for i in axes)
            base.append(new(small(wshape, pick(rng, ["f8", "i4", "f4"])), to="w", none=0.6))
            kwargs["weights"] = R("w")
        return [*base, E("average", R("x"), axis, **kwargs)]
    if op == "unique":
        flags = [bool(i) for i in rng.integers(0, 2, 2)]
        return [new(small(shape), none=0.1), E("unique", R("x"), *flags)]
    if op == "sets":
        a = small(shape)
        b = small(pick(rng, SHAPES[:5]), pick(rng, [a.dtype, None]))
        name = pick(rng, "intersect1d setxor1d setdiff1d in1d isin union1d".split())
        kwargs = {}
        if name != "union1d" and rng.integers(0, 4) == 0:
            kwargs["assume_unique"] = True
        if name in ("in1d", "isin") and rng.integers(0, 2):
            kwargs["invert"] = True
        return [new(a, none=0.1), new(b, to="y"), E(name, R("x"), pick(rng, [R("y"), R("y"), DATA("y")]), **kwargs)]
    if op == "join":
        name = pick(rng, "vstack hstack column_stack dstack stack atleast_1d atleast_2d atleast_3d hsplit diagflat".split())
        base = [new(array(shape)), new(array(shape), to="y")]
        if name.startswith("atleast"):
            return [*base, E(name, R("x"))]
        if name in ("hsplit", "diagflat"):
            return [*base, E(name, R("x"), int(rng.integers(1, 3)))]
        items = L(*pick(rng, [[R("x"), R("y")], [R("x"), DATA("y")], [R("y"), R("x"), R("x")], [DATA("x"), MASKED]]))
        if name == "stack":
            return [*base, E(name, items, int(rng.integers(-len(shape) - 1, len(shape) + 1)))]
        return [*base, E(name, items)]
    if op == "apply":
        name = pick(rng, list(ma_extras.LANES))
        return [new(array(shape)), E("apply_along_axis", name, one(axis_of(shape, 0, 0), shape), R("x"))]
    if op == "over":
        return [new(array(shape)), E("apply_over_axes", pick(rng, list(ma_extras.AXES)), R("x"), axis_of(shape, none=0))]
    if op == "cov":
        shape = pick(rng, TWO)
        a = rng.normal(size=shape).round(int(rng.integers(0, 4)))
        kwargs = {"rowvar": bool(rng.integers(0, 2))}
        base, args = [new(a)], [R("x")]
        if rng.integers(0, 3) == 0:
            base.append(new(rng.normal(size=shape), to="y"))
            args.append(R("y"))
        name = pick(rng, ["cov", "corrcoef"])
        if name == "cov":
            kwargs.update(bias=bool(rng.integers(0, 2)))
        return [*base, E(name, *args, **kwargs)]
    if op in ("compress", "mask"):
        two = pick(rng, TWO)
        a = array(two)
        mask = np.zeros(two, bool)
        mask[tuple(int(rng.integers(0, n)) for n in two)] = True
        if op == "mask":
            return [S("new", a, on=None, to="x", mask=mask), E("mask_rowcols", R("x"), pick(rng, [None, 0, 1, -1]))]
        name = pick(rng, ["compress_nd", "compress_rowcols"])
        return [S("new", a, on=None, to="x", mask=mask), E(name, R("x"), pick(rng, [None, 0, 1, -1, (0, 1)]))]
    if op == "places":
        shape = pick(rng, [*TWO, (6,), (12,)])
        name = pick(rng, "flatnotmasked_edges notmasked_edges flatnotmasked_contiguous notmasked_contiguous clump_masked clump_unmasked ndenumerate count_masked".split())
        axis = [axis_of(shape, many=0)] if name in ("notmasked_edges", "notmasked_contiguous", "count_masked") else []
        return [new(small(shape), none=0.05), E(name, R("x"), *axis)]
    if op == "ediff1d":
        ends = {}
        for name in ("to_begin", "to_end"):
            if rng.integers(0, 2):
                ends[name] = pick(rng, [MASKED, R("x"), L(1, MASKED), 2])
        return [new(array(shape)), E("ediff1d", R("x"), **ends)]
    if op == "mr_":
        base = [new(array(shape)), new(array(shape), to="y")]
        items = [pick(rng, [R("x"), R("y"), DATA("x"), 1, 2.5, MASKED, ma_extras.GRID(0, 3)]) for _ in range(int(rng.integers(1, 4)))]
        if len(shape) < 2 and rng.integers(0, 2):
            items.insert(0, pick(rng, ["0,2", "1,2,0", "-1,3,1", "r", "c", "0"]))
        return [*base, E("mr_", *items)]
    name = pick(rng, "vander masked_all_like mask_rows mask_cols compress_rows compress_cols".split())
    shape = pick(rng, [(4,), (5,)] if name == "vander" else TWO)
    return [new(array(shape)), E(name, R("x"))]


for topic, (dtypes, count) in TOPICS.items():
    g = golden.Golden("ma", topic, duplicates="skip")
    rng = g.rng
    DTYPES = [np.dtype(d) for d in dtypes]
    for _ in range(count):
        g.case("scenario", run, *steps())
    g.save()
