"""Random scenarios with the functions and operators of masked arrays."""

import warnings

import golden
import ma_operations  # noqa: F401
import numpy as np
from ma_scenario import DATA, MASKED, L, R, S, run, step
from numpy import ma
from random_index import compatible, pick, relayout, values

TOPICS = {
    "ma_operations_random": (["i4", "f8", "f8", "?", "u1", ">i2", "f4", "c8", "f2", "i8"], 2100),
    "ma_operations_objects": (["O", "O", "f8", "i4"], 250),
    "ma_operations_times": (["M8[D]", "m8[s]", ">M8[s]", "m8[ms]", "i4", "f8"], 400),
}
SHAPES = [(), (1,), (3,), (4,), (2, 3), (2, 3), (3, 3), (3, 1), (2, 1, 3), (2, 2), (0,), (6,), (2, 2, 2)]
REGISTERS = "xyz"

UNARY = "exp sin arctan tanh absolute fabs negative floor ceil logical_not sqrt log log2 log10 tan arcsin arccosh arctanh conjugate".split()
BINARY = "add subtract multiply arctan2 equal not_equal less greater_equal logical_and logical_xor bitwise_and hypot divide floor_divide remainder fmod maximum minimum power".split()
OPERATORS = "add sub mul truediv floordiv mod pow and or xor lshift rshift".split()
COMPARISONS = "eq ne lt ge".split()
REDUCTIONS = "sum prod mean var std min max ptp all any argmin argmax cumsum cumprod anom".split()


def random_mask(shape):
    return rng.random(shape) < pick(rng, [0.3, 0.6, 0.0, 1.0])


def array(shape, dtype=None):
    dtype = pick(rng, DTYPES) if dtype is None else dtype
    a = relayout(rng, values(dtype, shape, int(rng.integers(0, 50))))
    # Without a byte order of its own, which some errors would show.
    return a.view(a.dtype.newbyteorder("=")) if a.dtype.isnative else a


def scalar(x):
    if x.dtype.kind in "Mm":
        return pick(rng, [np.timedelta64(3, "s"), np.timedelta64(2, "D"), 2, 1.5, MASKED, np.datetime64("2000-01-02")])
    return pick(rng, [2, 0, 1, -1, 1.5, True, MASKED, MASKED, np.float32(2), np.array(3), np.uint8(7)])


def operand(x, regs):
    kind = rng.random()
    if kind < 0.35:
        return scalar(x)
    if kind < 0.75:
        return R(pick(rng, list(regs)))
    shape = compatible(rng, x.shape)
    if kind < 0.95:
        return array(shape, pick(rng, [None, x.dtype]))
    n = x.shape[-1] if x.ndim else 2
    return L(*[pick(rng, [1, 2, 3]) for _ in range(n)])


def integers(x, limit, shape=None):
    shape = (int(rng.integers(0, 4)),) if shape is None else shape
    return np.asarray(rng.integers(-limit, limit, size=shape)) if limit else np.zeros(shape, int)


def some_axis(x, none=0.3, many=0.15):
    if rng.random() < none:
        return None
    if rng.random() < many and x.ndim:
        axes = rng.permutation(x.ndim)[: int(rng.integers(0, x.ndim + 1))]
        return tuple(int(i) for i in axes)
    return int(rng.integers(-x.ndim, x.ndim)) if x.ndim else pick(rng, [0, -1, None])


def reduced(x, axis, keepdims):
    """Shape of a reduction."""
    try:
        return np.zeros(x.shape).sum(axis=axis, keepdims=keepdims).shape
    except ValueError:
        return ()


def new_out(shape, dtype):
    kwargs = {}
    if rng.integers(0, 2):
        kwargs["mask"] = random_mask(shape)
        if rng.integers(0, 3) == 0:
            kwargs["hard_mask"] = True
        if rng.integers(0, 3) == 0:
            kwargs["fill_value"] = 5
    return S("new", np.zeros(shape, dtype), on=None, to="o", **kwargs)


def reduction(name, x, regs, to):
    op = pick(rng, REDUCTIONS)
    axis = some_axis(x, many=0.0 if op in ("argmin", "argmax", "cumsum", "cumprod") else 0.15)
    kwargs, before = {"axis": axis}, []
    keepdims = False
    if op not in ("cumsum", "cumprod", "anom") and rng.integers(0, 4) == 0:
        kwargs["keepdims"] = keepdims = True
    if op in ("sum", "prod", "mean", "var", "std", "cumsum") and rng.integers(0, 6) == 0 and x.dtype.kind not in "MmO":
        kwargs["dtype"] = np.dtype(pick(rng, ["f8", "f4", "i8", "c16"]))
    if op in ("var", "std") and rng.integers(0, 3) == 0:
        kwargs["ddof"] = pick(rng, [1, 2])
    if op in ("min", "max", "argmin", "argmax") and rng.integers(0, 6) == 0 and x.dtype.kind in "iuf":
        kwargs["fill_value"] = 3
    if op != "anom" and rng.integers(0, 6) == 0 and x.ndim and x.dtype.kind in "iufb":
        if op.startswith("cum"):
            shape = x.shape if axis is not None else (x.size,)
        else:
            shape = reduced(x, axis, keepdims)
        if shape != ():
            dtype = {"a": "i8" if op.startswith("arg") else "?"}.get(op[0], "f8")
            before.append(new_out(shape, dtype))
            kwargs["out"] = R("o")
            to = None  # another name for the same array
    if rng.integers(0, 4) == 0 and op not in ("min", "max", "ptp") and "fill_value" not in kwargs:
        return [*before, S("f." + op, R(name), on=None, to=to, **kwargs)]
    return [*before, S("m." + op, on=name, to=to, **kwargs)]


def rearranged(name, x, regs, to):
    """Functions that pick, sort, join or change elements."""
    op = pick(rng, "sort f.sort argsort take take put put putmask putmask where where choose compress concatenate append diff clip clip round diag repeat dot outer inner correlate allequal allclose trace resize nonzero".split())
    last = x.shape[-1] if x.ndim else 1
    ordered = x.dtype.kind != "c"
    if op in ("sort", "f.sort", "argsort"):
        kwargs = {"axis": some_axis(x, many=0.0)}
        if rng.integers(0, 3) == 0:
            kwargs["kind"] = "stable"
        if rng.integers(0, 3) == 0 and ordered:
            kwargs["endwith"] = False
        if rng.integers(0, 5) == 0 and x.dtype.kind in "iuf":
            kwargs["fill_value"] = 2
        if op == "f.sort":
            return S(op, R(name), on=None, to=to, **kwargs)
        return S("m." + op, on=name, **kwargs)
    if op == "take":
        axis = some_axis(x, many=0.0)
        n = x.size if axis is None or not x.ndim else x.shape[axis]
        at = integers(x, n, pick(rng, [None, (), (2, 2)]))
        if rng.integers(0, 3) == 0:
            return [S("new", at, on=None, to="i", mask=random_mask(at.shape)), S("m.take", R("i"), axis, on=name, to=to)]
        return S("m.take", at, axis, on=name, to=to)
    if op == "put":
        at = integers(x, x.size)
        v = pick(rng, [scalar(x), array(at.shape, x.dtype), R(pick(rng, list(regs)))])
        return S("m.put", at, v, on=name)
    if op == "putmask":
        return S("f.putmask", R(name), random_mask(x.shape), operand(x, regs), on=None)
    if op == "where":
        c = pick(rng, [random_mask(x.shape), R(name), DATA(name)])
        return S("f.where", c, R(name), operand(x, regs), on=None, to=to)
    if op == "choose":
        c = np.asarray(rng.integers(0, 2, size=x.shape))
        return S("f.choose", c, L(R(name), operand(x, regs)), on=None, to=to)
    if op == "compress":
        axis = some_axis(x, many=0.0)
        n = x.size if axis is None or not x.ndim else x.shape[axis]
        return S("m.compress", random_mask((n,)), axis, on=name, to=to)
    if op == "concatenate":
        other = array(x.shape, pick(rng, [None, x.dtype]))
        axis = some_axis(x, none=0.2, many=0.0)
        return S("f.concatenate", L(R(name), pick(rng, [R(name), other])), axis, on=None, to=to)
    if op == "append":
        return S("f.append", R(name), operand(x, regs), None, on=None, to=to)
    if op == "diff":
        axis = int(rng.integers(-x.ndim, x.ndim)) if x.ndim else -1
        return S("f.diff", R(name), int(rng.integers(1, 3)), axis, on=None, to=to)
    if op == "clip":
        low, high = pick(rng, [(1, 9), (None, 5), (3, None), (R(name), 7), (MASKED, 5), (np.array(2), 4)])
        return S("m.clip", low, high, on=name, to=to)
    if op == "round":
        return S("m.round", int(rng.integers(-1, 3)), on=name, to=to)
    if op == "diag":
        return S("f.diag", R(name), int(rng.integers(-1, 2)), on=None, to=to)
    if op == "repeat":
        return S("repeat", int(rng.integers(0, 3)), some_axis(x, many=0.0), on=name, to=to)
    if op == "dot":
        other = array((last,) if rng.integers(0, 2) else (last, 2), pick(rng, [None, x.dtype]))
        mask = random_mask(other.shape)
        strict = bool(rng.integers(0, 2))
        return [S("new", other, on=None, to="w", mask=mask), S("f.dot", R(name), R("w"), strict=strict, on=None, to=to)]
    if op == "inner" and x.dtype.kind in "MmO":
        op = "outer"  # `np.inner` frees memory twice when it fails for times
    if op in ("outer", "inner"):
        return S("f." + op, R(name), pick(rng, [R(name), array((last,))]), on=None, to=to)
    if op == "correlate":
        flat = S("ravel", on=name, to="v")
        kwargs = {"propagate_mask": bool(rng.integers(0, 2))}
        kernel = L(1, 2) if rng.integers(0, 2) else R("v")
        return [flat, S("f." + pick(rng, ["correlate", "convolve"]), R("v"), kernel, pick(rng, ["full", "same", "valid"]), on=None, to=to, **kwargs)]
    if op in ("allequal", "allclose"):
        return S("f." + op, R(name), operand(x, regs), on=None)
    if op == "trace":
        return S("m.trace", int(rng.integers(-1, 2)), on=name)
    if op == "resize":
        return S("f.resize", R(name), pick(rng, SHAPES), on=None, to=to)
    return S("m.nonzero", on=name)


def random_steps(regs):
    name = pick(rng, [n for n in REGISTERS if n in regs])
    x = regs[name]
    to = pick(rng, REGISTERS)
    kind = rng.random()
    if kind < 0.12:
        f = pick(rng, ["f.", "f.", "np."]) + pick(rng, UNARY)
        return S(f, R(name), on=None, to=to)
    if kind < 0.3:
        op = pick(rng, BINARY)
        # A Python number stays weak for NumPy's own functions.
        a, b = R(name), operand(x, regs)
        if rng.integers(0, 4) == 0:
            a, b = b, a
        return S(pick(rng, ["f.", "f.", "np."]) + op, a, b, on=None, to=to)
    if kind < 0.42:
        op = pick(rng, OPERATORS + COMPARISONS)
        v = operand(x, regs)
        side = "r." if rng.integers(0, 4) == 0 and op in OPERATORS and v is not MASKED else "b."
        return S(side + op, v, on=name, to=to)
    if kind < 0.54:
        op = pick(rng, OPERATORS)
        v = operand(x, regs)
        if op == "pow" and x.dtype.kind in "iuO":
            v = pick(rng, [2, MASKED])  # errors leave elements that nobody has set
        return S("i." + op, v, on=name)
    if kind < 0.7:
        return reduction(name, x, regs, to)
    if kind < 0.92:
        return rearranged(name, x, regs, to)
    if kind < 0.95:
        return S(pick(rng, ["harden", "soften", "unshare", "shrink"]), on=name)
    if kind < 0.98:
        return S("set_mask", pick(rng, [True, False, random_mask(x.shape)]), on=name)
    index = pick(rng, [..., slice(None, None, -1), slice(1, None)]) if x.ndim else ...
    return S("get", index, on=name, to=to)


def make(to, shape):
    a = array(shape)
    kwargs = {}
    if rng.integers(0, 4):
        kwargs["mask"] = random_mask(shape)
    if rng.integers(0, 5) == 0:
        kwargs["hard_mask"] = True
    if rng.integers(0, 4) == 0 and a.dtype.kind != "c":  # warnings for each conversion
        kwargs["fill_value"] = 3
    return S("new", a, on=None, to=to, **kwargs)


def scenario(length):
    regs, steps = {}, []

    def add(s):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            step(regs, s)
        steps.append(s)

    shape = pick(rng, SHAPES)
    add(make("x", shape))
    add(make("y", compatible(rng, shape)))
    while len(steps) < length:
        found = random_steps(regs)
        for s in found if isinstance(found, list) else [found]:
            add(s)
    return steps


for topic, (dtypes, count) in TOPICS.items():
    g = golden.Golden("ma", topic, duplicates="skip")
    rng = g.rng
    DTYPES = [np.dtype(d) for d in dtypes]
    for _ in range(count):
        g.case("scenario", run, *scenario(6))
    g.save()
