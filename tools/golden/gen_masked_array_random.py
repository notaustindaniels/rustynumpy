"""Random scenarios for masked arrays."""

import warnings

import golden
import numpy as np
from ma_scenario import DATA, MASK, MASKED, NOMASK, L, R, S, run, step
from numpy import ma
from random_index import pick, random_index, relayout, values

TOPICS = {
    "masked_array_random": (
        ["i4", "f8", "f8", "?", "u1", ">i2", "f4", "c8", "S3", "U2"],
        ["i4,f8", [("a", "i2"), ("n", [("x", "f4"), ("y", "S2")]), ("s", "f8", (2,))]],
        1500,
    ),
    "masked_array_objects": (["O"], ["i4,O"], 150),
    "masked_array_times": (["M8[D]", "m8[s]", ">M8[ns]", "m8[us]"], ["i4,m8[s]"], 150),
    "masked_array_vstrings": ([np.dtypes.StringDType()], [], 150),
}
SHAPES = [(), (1,), (3,), (4,), (2, 3), (3, 1), (2, 1, 3), (2, 2), (0,), (6,), (2, 2, 2)]
REGISTERS = "xyz"


def random_mask(shape, dtype=None):
    if dtype is not None and dtype.names and rng.integers(0, 2):
        dtype = ma.make_mask_descr(dtype)
        bits = rng.random(int(np.prod(shape)) * dtype.itemsize) < 0.4
        return bits.view(dtype).reshape(shape).copy()
    return rng.random(shape) < pick(rng, [0.3, 0.6, 0.0])


def array(dtype=None, shape=None):
    dtype = pick(rng, DTYPES) if dtype is None else dtype
    shape = pick(rng, SHAPES) if shape is None else shape
    return relayout(rng, values(dtype, shape, int(rng.integers(0, 50))))


def element(dtype):
    if dtype.names and dtype[-1].kind in "Om":
        last = element(dtype[-1])
        # The constant `masked` as an object in a record exists in Python only.
        last = 7 if last is MASKED and dtype[-1].kind == "O" else last
        return pick(rng, [MASKED, (3, last)])
    if dtype.names:
        return pick(rng, [(3, 4.5), 7, MASKED]) if len(dtype.names) == 2 else pick(rng, [9, MASKED])
    if dtype.kind in "SUT":
        return pick(rng, ["ab", "7", MASKED])
    if dtype.kind == "O":
        return pick(rng, ["ab", 7, None, MASKED, MASKED])
    if dtype.kind in "Mm":
        return pick(rng, [np.array(5, dtype.str.lstrip("<>")), MASKED, MASKED])
    return pick(rng, [5, 1, 0, True, MASKED, MASKED, np.array(3), np.float32(2)])


def value(x, regs, selected):
    kind = rng.random()
    if kind < 0.5 or not isinstance(selected, np.ndarray):
        return element(x.dtype)
    if kind < 0.6:
        return R(pick(rng, list(regs)))
    shape = selected.shape[int(rng.integers(0, selected.ndim + 1)) :]
    a = values(x.dtype, shape, int(rng.integers(0, 60)))
    if kind < 0.8:
        return a
    if kind < 0.85 and a.ndim == 1 and x.dtype.kind in "fc":
        return L(*[MASKED if rng.integers(0, 2) else float(v.real) for v in a])
    return {"temp": (a, random_mask(shape, x.dtype))}


def is_flag(i):
    return isinstance(i, (np.bool, np.ndarray)) and i.ndim == 0 and i.dtype == bool


def random_step(regs):
    name = pick(rng, list(regs))
    x = regs[name]
    to = pick(rng, REGISTERS)
    kind = rng.random()
    if kind < 0.45:
        if x.dtype.names and rng.integers(0, 3) == 0:
            index = pick(rng, list(x.dtype.names))
        elif x.ndim == 0:
            index = pick(rng, [(), ..., None, True])
        else:
            index = random_index(rng, x.shape, 0.2, 0.03)
            # Of these, a hard mask treats Python's and NumPy's in different ways.
            index = tuple(bool(i) if is_flag(i) else i for i in index)
            if len(index) == 1:
                index = index[0]
        if kind < 0.18:
            return S("get", index, on=name, to=to)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                selected = x._data[index]
        except IndexError:
            selected = None
        return S("set", index, value(x, regs, selected), on=name)
    if kind < 0.55:
        flags = ["harden", "soften", "unshare", "unshare", "shrink"]
        return S(pick(rng, flags), on=name)
    if kind < 0.65:
        mask = pick(rng, [True, False, MASKED, NOMASK, "random", "random", "random", "flat", R(name)])
        if mask == "random":
            mask = random_mask(x.shape, x.dtype)
        elif mask == "flat":
            mask = random_mask((int(rng.integers(1, 5)),))
        return S("set_mask", mask, on=name)
    if kind < 0.72:
        fill = element(x.dtype)
        return S(pick(rng, ["set_fill_value", "filled"]), fill, on=name)
    if kind < 0.76:
        return S(pick(rng, ["filled", "compressed", "recordmask", "fill_value"]), on=name)
    if kind < 0.8 and not x.dtype.names:
        axis = pick(rng, [None, *range(-x.ndim, x.ndim)])
        return S("count", axis=axis, keepdims=bool(rng.integers(0, 2)), on=name)
    if kind < 0.88:
        n = x.size
        shapes = [(-1,), (n, 1), (1, n), (n,), x.shape[::-1], (2, -1)]
        op = pick(rng, ["T", "reshape", "reshape", "ravel", "copy", "flatten", "squeeze", "view", "view", "transpose"])
        order = pick(rng, "CFAK")
        if op == "reshape":
            return S(op, pick(rng, shapes), order=pick(rng, "CFA"), on=name, to=to)
        if op in ("ravel", "copy", "flatten"):
            return S(op, order, on=name, to=to)
        if op == "transpose":
            return S(op, tuple(int(i) for i in rng.permutation(x.ndim)), on=name, to=to)
        return S(op, on=name, to=to)
    if kind < 0.9 and not x.dtype.names and x.dtype.kind != "c":
        return S("astype", pick(rng, [np.dtype(d) for d in ("f8", "i8", "S4", "U3", "c16", "?")]), on=name, to=to)
    if kind < 0.94:
        index = pick(rng, [..., ()])
        if x._mask is ma.nomask or x.dtype.names:
            return S("write_data", index, pick(rng, [1, 0]), on=name)
        return S("write_mask", index, bool(rng.integers(0, 2)), on=name)
    if x.dtype.names and x.ndim and x.size and kind < 0.97:
        field, new = pick(rng, list(x.dtype.names)), pick(rng, [1, MASKED])
        new = 1 if x.dtype[field].kind == "O" else new
        return S("record_set", (0,) * x.ndim, field, new, on=name)
    kwargs = {}
    # Without dimensions, two masks give a scalar in place of a mask, which cannot change.
    if rng.integers(0, 2) and (x.ndim or x.dtype.names or x._mask is ma.nomask):
        kwargs["mask"] = pick(rng, [random_mask(x.shape, x.dtype), True, False, R(name)])
    if rng.integers(0, 3) == 0:
        kwargs["copy"] = True
    if rng.integers(0, 3) == 0:
        kwargs["keep_mask"] = False
        kwargs["shrink"] = bool(rng.integers(0, 2))
    if rng.integers(0, 4) == 0:
        kwargs["hard_mask"] = pick(rng, [None, True, False])
    if rng.integers(0, 4) == 0:
        kwargs["order"] = pick(rng, "CFAK")
    if rng.integers(0, 4) == 0:
        kwargs["ndmin"] = 2
    data = pick(rng, [R(name), R(name), DATA(name), MASK(name) if x._mask is not ma.nomask else R(name)])
    return S(pick(rng, ["new", "ma_array"]), data, on=name, to=to, **kwargs)


def make(to):
    dtype = pick(rng, STRUCTURED) if STRUCTURED and rng.integers(0, 4) == 0 else None
    a = array(dtype)
    kwargs = {}
    if rng.integers(0, 4):
        kwargs["mask"] = random_mask(a.shape, a.dtype)
    if rng.integers(0, 4) == 0:
        kwargs["hard_mask"] = True
    if rng.integers(0, 4) == 0:
        kwargs["fill_value"] = pick(rng, ["1", 3]) if a.dtype.kind in "SUT" else 3
    return S("new", a, on=None, to=to, **kwargs)


def scenario(length):
    regs, steps = {}, []

    def add(s):
        op, to, on, args, kwargs = s
        for v in args:
            if isinstance(v, dict) and "temp" in v:
                data, mask = v["temp"]
                add(S("new", data, mask=mask, on=None, to="v"))
                args = tuple(R("v") if a is v else a for a in args)
        if op == "set" and regs[on].dtype.char == "T" and regs[on].ndim == 0:
            # NumPy releases a short string before it copies it to itself, and so loses it.
            own = [R(r) for r, x in regs.items() if np.may_share_memory(x._data, regs[on]._data)]
            args = tuple(MASKED if a in own else a for a in args)
        s = (op, to, on, args, kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            step(regs, s)
        steps.append(s)

    add(make("x"))
    while len(steps) < length:
        add(random_step(regs))
    return steps


for topic, (plain, structured, count) in TOPICS.items():
    g = golden.Golden("ma", topic, duplicates="skip")
    rng = g.rng
    DTYPES, STRUCTURED = [np.dtype(d) for d in plain], [np.dtype(d) for d in structured]
    for _ in range(count):
        g.case("scenario", run, *scenario(8))
    g.save()
