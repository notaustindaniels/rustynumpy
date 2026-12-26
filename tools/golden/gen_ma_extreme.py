"""Random calls of single functions and operators of masked arrays with the values at the ends of
all dtypes, unusual shapes and options that go with them or not."""

import os
import warnings

import golden
import ma_operations  # noqa: F401
import numpy as np
from ma_scenario import DATA, MASKED, L, R, S, T, run
from random_index import compatible, pick, relayout

COUNT = int(os.environ.get("MA_CASES", 2600))
# With a seed there are more numbers whose results depend on the CPU, because fused operations round
# once and miss the error in `inf * 0 + nan`. Replay these with RUSTYNUMPY_CPU=v2.
ALL_COMPLEX = "MA_SEED" in os.environ
CODES = "?bBhHiIlLqQefdFD"
SHAPES = [(), (1,), (2,), (3,), (5,), (5,), (3, 2), (2, 3), (2, 3), (4, 1), (1, 3), (3, 3), (2, 1, 3), (2, 3, 2), (0,), (2, 0), (0, 3), (1, 2, 1, 3), (9,), (17,)]
SMALL = [0, 1, 2, 3, 5, 7]
FLOATS = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -2.5, 3.0, 1.5, 2.5, 100.0, 1e-3, np.inf, -np.inf, np.nan]

UNARY = "exp conjugate sin cos arctan arcsinh sinh cosh tanh absolute fabs negative floor ceil logical_not sqrt log log2 log10 tan arcsin arccos arccosh arctanh".split()
PLAIN = "add subtract multiply arctan2 equal not_equal less_equal greater_equal less greater logical_and logical_or logical_xor bitwise_and bitwise_or bitwise_xor hypot".split()
DOMAINED = "divide true_divide floor_divide remainder mod fmod".split()
RAW_UNARY = "sqrt log arccosh arctanh tan square rint sign isnan isfinite reciprocal cbrt positive invert signbit trunc expm1".split()
RAW_BINARY = "add multiply divide floor_divide remainder fmod maximum fmin power float_power copysign left_shift gcd logaddexp heaviside nextafter".split()
OPERATORS = "add sub mul truediv floordiv mod pow and or xor lshift rshift".split()
COMPARISONS = "eq ne lt le gt ge".split()


def numbers(dtype, shape, tame=False):
    """Random elements, extreme ones among them unless `tame`."""
    n = int(np.prod(shape))
    kind = dtype.kind
    if kind == "b":
        pool = [True, False]
    elif kind in "iu":
        info = np.iinfo(dtype)
        pool = SMALL + ([] if tame else [info.max, info.max, info.max - 1, info.min, info.min, info.min + 1, info.max // 2 + 1])
        if kind == "i":
            pool = pool + [-1, -2, -3]
    else:
        real = np.dtype(dtype.char.lower()) if kind == "c" else dtype
        info = np.finfo(real)
        pool = FLOATS[:11] if tame else FLOATS + [float(info.max), -float(info.max), float(info.tiny), float(info.smallest_subnormal), float(info.eps)]
        if tame:
            pool = SMALL + [-1, -2]
        elif kind == "c":
            pool = [x for x in FLOATS if x != 1e-3] if ALL_COMPLEX else [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, -2.0]
    if kind == "c":
        out = np.zeros(n, dtype)
        for part in (out.real, out.imag):
            part[...] = [pick(rng, pool) for _ in range(n)]
        return out.reshape(shape)
    return np.array([pick(rng, pool) for _ in range(n)], dtype).reshape(shape)


def a_dtype(kinds=None):
    while True:
        dtype = np.dtype(pick(rng, CODES))
        if kinds is None or dtype.kind in kinds:
            return dtype if rng.integers(0, 8) or dtype.itemsize == 1 else dtype.newbyteorder(">")


def array(shape, dtype=None, tame=False):
    dtype = a_dtype() if dtype is None else dtype
    a = relayout(rng, numbers(dtype.newbyteorder("="), shape, tame).astype(dtype))
    return a.view(a.dtype.newbyteorder("=")) if a.dtype.isnative else a


def random_mask(shape):
    return np.asarray(rng.random(shape) < pick(rng, [0.2, 0.5, 0.8, 0.0, 1.0]))


def make(to, shape, dtype=None, tame=False, masked=0.8):
    a = array(shape, dtype, tame)
    kwargs = {}
    if rng.random() < masked:
        kwargs["mask"] = random_mask(shape)
    if rng.integers(0, 6) == 0:
        kwargs["hard_mask"] = True
    if rng.integers(0, 5) == 0:
        kwargs["fill_value"] = pick(rng, [1, 7])
    return S("new", a, on=None, to=to, **kwargs)


def scalar():
    return pick(rng, [0, 1, 2, -1, -3, 300, 2**31, 2**63, -(2**63), 0.0, -0.0, 0.5, 1e308, float("nan"), float("inf"), 1e-320, 2j, True, False, MASKED,
                      np.float32(0.1), np.float16(3), np.int8(-128), np.uint64(2**64 - 1), np.array(3), np.array(0.0), np.complex64(1 - 1j), np.bool(True)])


def other(shape):
    """The second operand, and the steps that make it."""
    kind = rng.random()
    if kind < 0.3:
        return [], scalar()
    if kind < 0.75:
        return [make("y", compatible(rng, shape))], R("y")
    if kind < 0.95:
        return [], array(compatible(rng, shape))
    return [], [pick(rng, [1, 2.5, 0]) for _ in range(shape[-1] if shape else 2)]


def shape_for(axis, shape, keepdims=False):
    try:
        return np.zeros(shape).sum(axis=axis, keepdims=keepdims).shape
    except ValueError:
        return shape


def new_out(shape, dtype=None):
    return make("o", shape, dtype, True, 0.6)


def out_for(shape, dtype=None):
    """An array for a result: steps and argument."""
    if rng.integers(0, 3) == 0:
        return [], np.zeros(shape, dtype or a_dtype())
    return [new_out(shape, dtype)], R("o")


def axis_of(shape, none=0.3, many=True):
    n = len(shape)
    r = rng.random()
    if r < none:
        return None
    if r < 0.02 + none:
        return n + 1
    if many and rng.random() < 0.2:
        return tuple(int(i) for i in rng.permutation(n)[: int(rng.integers(0, n + 1))])
    return int(rng.integers(-n, n)) if n else pick(rng, [0, -1])


def elementwise():
    shape = pick(rng, SHAPES)
    steps = [make("x", shape)]
    r = rng.random()
    if r < 0.3:
        raw = rng.integers(0, 3) == 0
        op, args = ("np." + pick(rng, RAW_UNARY) if raw else "f." + pick(rng, UNARY)), [R("x")]
    else:
        raw = rng.integers(0, 3) == 0
        op = "np." + pick(rng, RAW_BINARY) if raw else "f." + pick(rng, PLAIN + DOMAINED + DOMAINED + ["maximum", "minimum", "power"])
        more, y = other(shape)
        steps += more
        args = [R("x"), y]
        if rng.integers(0, 4) == 0:
            args.reverse()
    kwargs = {}
    if op not in ("f.maximum", "f.minimum", "f.power") and shape:
        if rng.integers(0, 5) == 0:
            if rng.integers(0, 4) == 0 and isinstance(args[0], dict):
                # Another handle for an operand: with the same one, NumPy forgets its mask.
                steps.append(S("view", to="o"))
                out = R("o")
            else:
                more, out = out_for(shape)
                steps += more
            kwargs["out"] = out
            if rng.integers(0, 2):
                kwargs["casting"] = "unsafe"
            if rng.integers(0, 3) == 0:
                kwargs["where"] = random_mask(shape)
        if rng.integers(0, 10) == 0:
            kwargs["dtype"] = np.dtype(pick(rng, "fdliDe"))
    return [*steps, S(op, *args, on=None, to=None if "out" in kwargs else "z", **kwargs)]


def methods_of_ufuncs():
    shape = pick(rng, SHAPES)
    steps = [make("x", shape)]
    name = pick(rng, PLAIN + ["maximum", "minimum"])
    extremum = name in ("maximum", "minimum")
    method = pick(rng, ["reduce", "reduce", "outer"] + ["accumulate"] * (not extremum))
    if method == "outer":
        steps.append(make("y", pick(rng, [(), (2,), (3,), (1, 2)])))
        pair = [R("x"), R("y")] if rng.integers(0, 3) else [R("x"), array((2,))]
        return [*steps, S(f"f.{name}.outer", *pair, on=None, to="z")]
    if name in COMPARE_NAMES:
        name = "add"
    args = [R("x") if rng.integers(0, 6) else array(shape)]
    if rng.integers(0, 4):
        args.append(axis_of(shape, 0.1 if method == "reduce" else 0.0, method == "reduce"))
        if method == "reduce" and not extremum and rng.integers(0, 4) == 0:
            args.append(np.dtype(pick(rng, "dfl")))
    return [*steps, S(f"f.{name}.{method}", *args, on=None, to="z")]


COMPARE_NAMES = "equal not_equal less_equal greater_equal less greater".split()


def operators():
    shape = pick(rng, SHAPES)
    more, y = other(shape)
    steps = [make("x", shape), *more]
    r = rng.random()
    if r < 0.35:
        return [*steps, S("b." + pick(rng, COMPARISONS), y, to="z")]
    op = pick(rng, OPERATORS)
    if r < 0.65:
        if op == "pow":
            y = pick(rng, [2, 3, MASKED, 1])
        return [*steps, S("i." + op, y), S("i." + pick(rng, ["add", "mul"]), 1)]
    side = "r." if rng.integers(0, 3) == 0 and y is not MASKED and not isinstance(y, np.generic) else "b."
    return [*steps, S(side + op, y, to="z")]


def reductions():
    shape = pick(rng, SHAPES)
    dtype = a_dtype()
    steps = [make("x", shape, dtype)]
    op = pick(rng, "sum prod mean mean var var var std std min max ptp ptp all any argmin argmax cumsum cumprod anom count trace round".split())
    axis = axis_of(shape, many=op not in ("argmin", "argmax", "cumsum", "cumprod"))
    kwargs = {"axis": axis}
    if op == "count":
        if rng.integers(0, 2):
            kwargs["keepdims"] = bool(rng.integers(0, 2))
        return [*steps, S("count", **kwargs)]
    if op == "trace":
        kwargs = {"offset": int(rng.integers(-2, 3))}
        if len(shape) > 2:
            kwargs.update(axis1=int(rng.integers(0, len(shape))), axis2=-1)
        if rng.integers(0, 2):
            kwargs["dtype"] = np.dtype(pick(rng, "lfdD"))
        return [*steps, S("m.trace", to="z", **kwargs)]
    if op == "round":
        kwargs = {"decimals": int(pick(rng, [0, 1, 2, -1, -2, 5, 25, -28, 60, 400, -400]))}
        if shape and rng.integers(0, 3) == 0:
            more, kwargs["out"] = out_for(shape, pick(rng, [None, dtype]))
            steps += more
        return [*steps, S("m.round", to=None if "out" in kwargs else "z", **kwargs)]
    if op not in ("cumsum", "cumprod", "anom") and rng.integers(0, 3) == 0:
        kwargs["keepdims"] = True
    if op in ("sum", "prod", "mean", "var", "std", "cumsum", "cumprod", "anom") and rng.integers(0, 4) == 0:
        kwargs["dtype"] = np.dtype(pick(rng, "dflDe"))
    if op in ("var", "std"):
        if rng.integers(0, 3) == 0:
            kwargs["ddof"] = pick(rng, [1, 2, 0.5, 4, -1])
        if rng.integers(0, 6) == 0:
            kwargs["mean"] = pick(rng, [1.0, 2, np.float32(0.5)])
    if op in ("min", "max", "ptp", "argmin", "argmax") and rng.integers(0, 5) == 0:
        kwargs["fill_value"] = pick(rng, [0, 5, -1, 1000])
    if op != "anom" and rng.integers(0, 4) == 0:
        full = (shape if axis is not None else (int(np.prod(shape)),)) if op.startswith("cum") else shape_for(axis, shape, "keepdims" in kwargs)
        if full != ():
            wanted = np.dtype("l") if op.startswith("arg") else np.dtype("?") if op in ("all", "any") else pick(rng, [None, np.dtype("d"), np.dtype("d"), dtype])
            more, kwargs["out"] = out_for(full, wanted)
            if op.startswith("arg") or op == "ptp" and len(full) > 1 or op.startswith("cum") and axis is None and len(shape) > 1:
                # A masked `out` would be an error here after it has a new mask.
                kwargs["out"], more = np.zeros(full, wanted or a_dtype()), []
            steps += more
    if rng.integers(0, 3) == 0:
        return [*steps, S("f." + op, R("x"), on=None, to=None if "out" in kwargs else "z", **kwargs)]
    return [*steps, S("m." + op, to=None if "out" in kwargs else "z", **kwargs)]


def sorting():
    shape = pick(rng, SHAPES)
    steps = [make("x", shape)]
    kwargs = {}
    if rng.integers(0, 4):
        kwargs["axis"] = axis_of(shape, 0.2, False)
    if rng.integers(0, 3) == 0:
        kwargs["endwith"] = False
    if rng.integers(0, 4) == 0:
        kwargs["fill_value"] = pick(rng, [2, 0, -1, 1000])
    if rng.integers(0, 2):
        kwargs["kind"] = "stable"
    if rng.integers(0, 12) == 0:
        kwargs[pick(rng, ["stable", "descending"])] = bool(rng.integers(0, 2))
    kwargs.setdefault("kind", "stable")
    if "stable" in kwargs or "descending" in kwargs:
        del kwargs["kind"]
    op = pick(rng, ["m.sort", "f.sort", "f.argsort", "m.argsort"])
    if "argsort" in op and ("stable" in kwargs or "descending" in kwargs):
        # The default for the axis is a function of its own, with a warning before the error.
        kwargs.setdefault("axis", -1)
    if op.startswith("m."):
        return [*steps, S(op, **kwargs)]
    return [*steps, S(op, R("x") if rng.integers(0, 6) else array(shape), on=None, to="z", **kwargs)]


def positions(n, shape):
    low, high = (-n, n) if n else (0, 1)
    at = np.asarray(rng.integers(low, high, size=shape))
    if rng.integers(0, 6) == 0 and at.size:
        at.flat[0] = pick(rng, [n, -n - 1, n + 5])
    return at


def picking():
    shape = pick(rng, SHAPES)
    dtype = a_dtype()
    steps = [make("x", shape, dtype)]
    size = int(np.prod(shape))
    op = pick(rng, "take take put put putmask putmask where where choose compress resize repeat diag squeeze expand_dims".split())
    if op == "take":
        axis = axis_of(shape, many=False)
        n = size if axis is None or not shape or axis >= len(shape) else shape[axis]
        at = positions(n, pick(rng, [(), (3,), (2, 2), (0,)]))
        kwargs = {"mode": pick(rng, ["raise", "wrap", "clip"])}
        if rng.integers(0, 3) == 0:
            steps.append(S("new", at, on=None, to="i", mask=random_mask(at.shape)))
            at = R("i")
        elif rng.integers(0, 4) == 0:
            at = at.tolist()
        if rng.integers(0, 5) == 0:
            full = np.zeros(shape or (1,)).take(np.zeros(np.shape(at) if not isinstance(at, dict) else steps[-1][3][0].shape, int), axis=0 if axis is not None else None, mode="clip").shape if size else ()
            if full and (axis is None or axis in (0, -len(shape))):
                more, kwargs["out"] = out_for(full, dtype.newbyteorder("="))
                steps += more
        return [*steps, S(pick(rng, ["m.take"]), at, axis, on="x", to=None if "out" in kwargs else "z", **kwargs)]
    if op == "put":
        at = positions(size, pick(rng, [(), (2,), (3,), (0,)]))
        values = pick(rng, [array(at.shape, dtype), array((1,)), 3, MASKED, True, 1.5, [1, 2]])
        if rng.integers(0, 3) == 0:
            steps.append(make("v", at.shape, dtype))
            values = R("v")
        return [*steps, S("m.put", at, values, mode=pick(rng, ["raise", "wrap", "clip"]))]
    if op == "putmask":
        more, y = other(shape)
        return [*steps, *more, S("f.putmask", R("x"), random_mask(shape), y, on=None)]
    if op == "where":
        more, y = other(shape)
        steps += more
        condition = random_mask(shape)
        if rng.integers(0, 3) == 0:
            steps.append(S("new", condition, on=None, to="c", mask=random_mask(shape)))
            condition = R("c")
        pair = [R("x"), y]
        if rng.integers(0, 2):
            pair.reverse()
        return [*steps, S("f.where", condition, *pair, on=None, to="z")]
    if op == "choose":
        more, y = other(shape)
        at = np.asarray(rng.integers(0, 2 + (rng.integers(0, 5) == 0), size=shape))
        kwargs = {"mode": pick(rng, ["raise", "wrap", "clip"])}
        if shape and rng.integers(0, 4) == 0:
            again, kwargs["out"] = out_for(shape, pick(rng, [None, dtype]))
            more = more + again
            # With the other modes, NumPy takes every `out` for a contiguous one.
            kwargs["mode"] = "raise"
        return [*steps, *more, S("f.choose", at, pick(rng, [L, T])(R("x"), y), on=None, to=None if "out" in kwargs else "z", **kwargs)]
    if op == "compress":
        axis = axis_of(shape, many=False)
        n = size if axis is None or not shape or axis >= len(shape) else shape[axis]
        return [*steps, S("m.compress", random_mask((int(rng.integers(0, n + 1)),)), axis, to="z")]
    if op == "resize":
        return [*steps, S("f.resize", R("x"), pick(rng, SHAPES), on=None, to="z")]
    if op == "repeat":
        axis = axis_of(shape, many=False)
        n = size if axis is None or not shape or axis >= len(shape) else shape[axis]
        return [*steps, S("f.repeat", R("x"), pick(rng, [2, 0, rng.integers(0, 3, size=n)]), axis, on=None, to="z")]
    if op == "diag":
        return [*steps, S("f.diag", R("x"), int(rng.integers(-3, 4)), on=None, to="z")]
    if op == "squeeze":
        return [*steps, S("f.squeeze", R("x"), pick(rng, [None, 0, -1]), on=None, to="z", **pick(rng, [{}, {"fill_value": 3}, {"hardmask": True}]))]
    return [*steps, S("f.expand_dims", R("x"), pick(rng, [0, -1, (0, 1), 7]), on=None, to="z")]


def joining():
    shape = pick(rng, SHAPES)
    op = pick(rng, "concatenate append diff diff clip clip clip dot dot inner outer correlate convolve allequal allclose allclose left_shift right_shift".split())
    if op in ("concatenate", "append"):
        steps = [make("x", shape), make("y", shape if rng.integers(0, 3) else pick(rng, SHAPES))]
        axis = axis_of(shape, many=False)
        if op == "append":
            return [*steps, S("f.append", R("x"), R("y"), axis, on=None, to="z")]
        return [*steps, S("f.concatenate", L(R("x"), R("y"), array(shape)), axis, on=None, to="z")]
    if op == "diff":
        kwargs = {}
        for name in ("prepend", "append"):
            if rng.integers(0, 4) == 0:
                kwargs[name] = pick(rng, [0, 1.5, MASKED, array((1,) * len(shape)), array(shape)])
        return [make("x", shape), S("f.diff", R("x"), int(pick(rng, [1, 1, 2, 3, 4, -1])), axis_of(shape, 0, False), on=None, to="z", **kwargs)]
    if op == "clip":
        steps = [make("x", shape)]
        bounds = []
        for _ in range(2):
            more, y = other(shape)
            if rng.integers(0, 4) == 0:
                y, more = None, []
            if more and any(isinstance(b, dict) and "ref" in b for b in bounds):
                y, more = 1, []
            steps += more
            bounds.append(y)
        if rng.integers(0, 2):
            return [*steps, S("m.clip", *bounds, to="z")]
        if rng.integers(0, 4) == 0:
            return [*steps, S("f.clip", R("x"), on=None, to="z", min=bounds[0], max=bounds[1])]
        return [*steps, S("f.clip", R("x"), *bounds, on=None, to="z", **pick(rng, [{}, {"fill_value": 9}, {"hardmask": True}]))]
    if op in ("dot", "inner", "outer"):
        last = shape[-1] if shape else 1
        dtype = a_dtype()
        tame = op != "outer"
        second = pick(rng, [(last,), (last, 2), (2, last, 3), ()]) if op == "dot" else (last,)
        steps = [make("x", shape, dtype, tame), make("y", second, pick(rng, [None, dtype]), tame)]
        kwargs = {"strict": bool(rng.integers(0, 2))} if op == "dot" else {}
        return [*steps, S("f." + op, R("x"), R("y"), on=None, to="z", **kwargs)]
    if op in ("correlate", "convolve"):
        steps = [make("x", (int(rng.integers(0, 8)),), None, True), make("y", (int(rng.integers(0, 8)),), None, True)]
        return [*steps, S("f." + op, R("x"), R("y"), pick(rng, ["full", "same", "valid"]), propagate_mask=bool(rng.integers(0, 2)), on=None, to="z")]
    steps = [make("x", shape)]
    if op in ("left_shift", "right_shift"):
        return [make("x", shape, a_dtype("iub")), S("f." + op, R("x"), pick(rng, [0, 1, 7, 64, -1, np.array(2)]), on=None, to="z")]
    more, y = other(shape)
    if rng.integers(0, 2):
        # Nearly the same.
        steps, more, y = [make("x", shape, a_dtype("f"))], [S("f.multiply", R("x"), pick(rng, [1, 1 + 1e-6, 1 + 1e-4]), on=None, to="y")], R("y")
    kwargs = {"fill_value": bool(rng.integers(0, 2))} if op == "allequal" else {"masked_equal": bool(rng.integers(0, 2))}
    return [*steps, *more, S("f." + op, R("x"), y, on=None, **kwargs)]


RECORD = np.dtype([("a", "i4"), ("b", "f8")])


def records():
    shape = pick(rng, [(2,), (3,), (2, 2), (1,)])

    def new(to, shape):
        a = np.zeros(shape, RECORD)
        a["a"] = rng.integers(0, 2, size=shape)
        a["b"] = rng.integers(0, 2, size=shape)
        m = np.zeros(shape, [("a", "?"), ("b", "?")])
        m["a"], m["b"] = random_mask(shape), random_mask(shape)
        return S("new", a, on=None, to=to, **({"mask": m} if rng.integers(0, 4) else {}))

    steps = [new("x", shape), new("y", compatible(rng, shape))]
    op = pick(rng, ["eq", "eq", "ne", "lt", "where", "concatenate", "sort", "take", "putmask", "filled"])
    if op in ("eq", "ne", "lt"):
        return [*steps, S("b." + op, pick(rng, [R("y"), DATA("y"), R("x")]), to="z")]
    if op == "where":
        return [*steps, S("f.where", random_mask(shape), R("x"), pick(rng, [R("y"), MASKED]), on=None, to="z")]
    if op == "concatenate":
        return [*steps, S("f.concatenate", L(R("x"), R("x")), 0, on=None, to="z")]
    if op == "putmask":
        return [*steps, S("f.putmask", R("x"), random_mask(shape), R("y"), on=None)]
    if op == "take":
        return [*steps, S("m.take", np.array([0, 0]), 0, to="z")]
    if op == "sort":
        return [*steps, S("f.sort", R("x"), on=None, to="z", kind="stable")]
    return [*steps, S("filled")]


def has_axes(steps):
    """Is there a result whose mask can be changed? For single elements it is a scalar in NumPy."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, registers = run(*steps)[-1]
    return "z" in registers and registers["z"][1].ndim > 0


g = golden.Golden("ma", "ma_extreme", duplicates="skip")
rng = np.random.default_rng(int(os.environ.get("MA_SEED", 20260)))
GROUPS = [elementwise] * 5 + [methods_of_ufuncs] * 2 + [operators] * 3 + [reductions] * 6 + [sorting, picking, picking, picking, joining, joining, joining, records]
INF, BIG = np.inf, 2**63 - 1


def new(to, a, dtype=None, **kwargs):
    return S("new", np.array(a, dtype), on=None, to=to, **kwargs)


# Calls that are easy to get wrong and that random ones rarely contain.
NO, SOME = [False] * 3, [False, True, False]
for decimals in (25, 28, -28, 60, 309, -400):
    for code in "fd":
        x = new("x", [1.7, INF, 1e30], code, mask=[True, False, False])
        g.case("scenario", run, x, new("o", [0.0] * 3, code, mask=SOME), S("m.round", decimals=decimals, out=R("o")))
        g.case("scenario", run, x, S("m.round", to="z", decimals=decimals))
        g.case("scenario", run, new("x", [1.7, INF, 1e30], code), new("o", [0.0] * 3, code, mask=SOME), S("m.round", decimals=decimals, out=R("o")))
# The result shows how exact the power of ten is.
for decimals in range(23, 64, 4):
    for sign in (1, -1):
        x = new("x", [1.7 * 10.0 ** (-sign * decimals), 7.2 * 10.0 ** (-sign * decimals)], mask=[False, False])
        g.case("scenario", run, x, new("o", [0.0] * 2, mask=[False, True]), S("m.round", decimals=sign * decimals, out=R("o")))
g.case("scenario", run, new("x", [1, 2, 3], mask=NO), new("o", NO, mask=SOME), S("m.round", decimals=400, out=R("o")))
for name in ("left_shift", "right_shift"):
    g.case("scenario", run, new("x", np.zeros((0, 3)), "l"), S("f." + name, R("x"), 1, on=None, to="z"))
for name in ("f.arccos", "f.log", "np.log", "np.sqrt"):
    g.case("scenario", run, new("x", [0.5, 2.0, -1.0], mask=NO), new("o", [5, 6, 7], mask=SOME), S(name, R("x"), on=None, out=R("o"), casting="unsafe"))
for code in "fdFD":
    for mask in (NO, SOME):
        for value in (3.0, INF):
            x = new("x", [1.0, 2.0, value], code, mask=mask, fill_value=7)
            for op in ("mean", "var", "anom"):
                g.case("scenario", run, x, S("m." + op, to="z"))
            g.case("scenario", run, x, S("np.tan", R("x"), on=None, to="z"))
for x in (new("x", [[1e200 + 1e200j, 2]], "D"), new("x", BIG, mask=False), new("x", 2**64 - 1, "Q", mask=False), new("x", -5, mask=False)):
    g.case("scenario", run, x, S("m.var", to="z", mean=2))
for code in "dD":
    x = new("x", [[1, 2, 4]], "l", mask=[NO], fill_value=7)
    g.case("scenario", run, x, S("m.var", axis=1, dtype=np.dtype(code), out=np.zeros(1)))
for axis in ((), (0,), (0, 1), 1):
    g.case("scenario", run, new("x", 5), S("count", axis=axis))
for code in "qQgGl":
    x, y = new("x", 3, code, mask=False), new("y", 4, code, mask=True)
    g.case("scenario", run, x, y, S("f.choose", 0, T(R("x"), R("y")), on=None, to="z"))
for name in ("equal", "less", "add"):
    for mask in (False, True):
        x, y = new("x", 3, mask=False), new("y", 3, mask=mask)
        g.case("scenario", run, x, y, S(f"f.{name}.outer", R("x"), R("y"), on=None, to="z"))

for i in range(COUNT):
    steps = pick(rng, GROUPS)()
    if steps[-1][1] == "z" and rng.integers(0, 3) == 0 and has_axes(steps):
        # What does the result share with the operands?
        steps += [S("set_mask", bool(rng.integers(0, 2)), on="z"), S("write_data", ..., 1, on="z")]
    g.case("scenario", run, *steps)
g.save()
