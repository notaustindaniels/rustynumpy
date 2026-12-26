"""Golden cases for `reduce`, `accumulate`, `reduceat` and `outer` on arrays of odd layouts, with buffers of
many sizes, extreme values and outputs in the memory of the operands. The size of the buffers follows the
name of the method."""

from golden import *  # must come before numpy
import math

import numpy as np

g = Golden("core", "ufunc_layouts", duplicates="skip")
rng = g.rng
BUFFERS = [16, 16, 32, 48, 64, 128, 8192, 8192]
INPUTS = ["f", "f", "d", "d", "F", "D", "e", ">f4", ">f8", ">c8", "h", "i", "l", "B", "?", "Q", ">i4"]
OUTPUTS = ["f", "d", "e", ">f8", "F", "D", "l", "i", "h", ">f4"]


def chance(p):
    return rng.random() < p


def pick(options):
    return options[int(rng.integers(len(options)))]


def call(ufunc, method, *args, buffer=8192, **kwargs):
    f = getattr(getattr(np, ufunc), method)

    def run(*args, **kwargs):
        old = np.setbufsize(buffer)
        try:
            return f(*args, **kwargs)
        finally:
            np.setbufsize(old)

    mutates = ("out",) if kwargs.get("out") is not None else ()
    g.case(f"{ufunc}.{method} {buffer}", run, *args, mutates=mutates, **kwargs)


def values(n, dtype, wild):
    """Numbers of many sizes. `wild` is the share of special ones."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.integers(0, 2, n).astype(dtype)
    if dtype.kind in "iu":
        if not wild:
            return rng.integers(0, 100, n).astype(dtype)
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, n, dtype.newbyteorder("="), endpoint=True).astype(dtype)
    part = dtype.newbyteorder("=") if dtype.kind == "f" else np.dtype(dtype.char.lower())
    info = np.finfo(part)
    special = np.array([0, np.inf, -np.inf, np.nan, info.max, info.min, info.smallest_subnormal, 1, -1], part)

    def real():
        x = (rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4, n)).astype(part)
        # The sign of a zero that is the maximum depends on the vector registers.
        x[x == 0] = 0
        return np.where(rng.random(n) < wild, special[rng.integers(0, len(special), n)], x)

    a = np.empty(n, dtype)
    a.real = real()
    if dtype.kind == "c":
        a.imag = real()
    return a


def layout(shape, dtype, wild=0.0, repeat=0.08):
    """An array whose axes are in any order, with gaps, backward steps and repeated elements (`repeat`),
    maybe misaligned."""
    dtype, shape = np.dtype(dtype), tuple(shape)
    if chance(0.25):
        return values(int(np.prod(shape)), dtype, wild).reshape(shape, order=pick("CCF"))
    strides, first, last = [0] * len(shape), 0, 0
    step = dtype.itemsize + (int(rng.integers(1, dtype.itemsize + 1)) if chance(0.1) else 0)
    for axis in rng.permutation(len(shape)):
        if chance(repeat):
            continue
        strides[axis] = step * pick([1, 1, 1, 2, 3, -1, -1, -2])
        reach = strides[axis] * (max(shape[axis], 1) - 1)
        first, last = first + min(reach, 0), last + max(reach, 0)
        step = abs(strides[axis]) * max(shape[axis], 1)
    shift = int(rng.integers(1, 8)) if chance(0.12) else 0
    memory = np.zeros(shift + last - first + dtype.itemsize, "u1")
    a = np.ndarray(shape, dtype, memory, shift - first, strides)
    a[...] = values(a.size, dtype, wild).reshape(shape)
    return a


def shape(max_ndim, max_size):
    while True:
        s = rng.choice([0, 1, 2, 3, 4, 5, 9, 17], int(rng.integers(0, max_ndim + 1)),
                       p=[0.03, 0.17, 0.25, 0.22, 0.14, 0.1, 0.06, 0.03])
        if np.prod(s) <= max_size:
            return [int(n) for n in s]


def view_of(a, shape):
    """A part of `a` of this shape, or None if it is too small."""
    flat = a.reshape(-1) if a.flags.c_contiguous else a.T.reshape(-1) if a.flags.f_contiguous else None
    n = int(np.prod(shape))
    if flat is None or flat.size < n or flat.base is None or n == 0:
        return None
    start = int(rng.integers(0, flat.size - n + 1))
    return flat[start : start + n][:: pick([1, -1])].reshape(shape, order=pick("CF"))


def output(a, shape):
    out = view_of(a, shape) if chance(0.3) else None
    return layout(shape, pick(OUTPUTS), repeat=0) if out is None else out


def mask(shape):
    shape = [1 if chance(0.2) else n for n in shape]
    return layout(shape[int(rng.integers(0, len(shape) + 1)) if chance(0.4) else 0 :], "?")


def ufunc_for(dtype):
    kind = np.dtype(dtype).kind
    if kind in "iu" and chance(0.1):
        return pick(["bitwise_and", "bitwise_or", "multiply"])
    if kind == "f" and chance(0.1):
        return "multiply"
    return pick(["add"] * 7 + ["subtract", "maximum", "minimum", "logical_or", "logical_and"])


def random_reduce():
    a = layout(shape(5, 150), pick(INPUTS), pick([0, 0, 0.05, 0.3]))
    ufunc, ndim = ufunc_for(a.dtype), a.ndim
    axes = sorted(int(x) for x in rng.permutation(ndim)[: 1 if ufunc == "subtract" else ndim and rng.integers(ndim + 1)])
    kwargs = {"axis": tuple(x - ndim * int(rng.integers(2)) for x in axes)}
    if len(axes) == ndim and chance(0.7):
        kwargs["axis"] = None
    keepdims = chance(0.3)
    if keepdims:
        kwargs["keepdims"] = True
    if chance(0.35):
        kwargs["dtype"] = np.dtype(pick("fdFDelh?"))
    if chance(0.35):
        kwargs["out"] = output(a, [1 if i in axes else n for i, n in enumerate(a.shape) if keepdims or i not in axes])
    if chance(0.2):
        kwargs["initial"] = pick([None, 1.5, 2, -3, 0, float("inf"), True, np.float32(0.1), np.int64(-1)])
    if chance(0.25):
        kwargs["where"] = mask(a.shape)
        if ufunc in ("subtract", "maximum", "minimum"):
            kwargs["initial"] = 1
    call(ufunc, "reduce", a, buffer=pick(BUFFERS), **kwargs)


def random_accumulate(method):
    a = layout(shape(4, 120), pick(INPUTS), pick([0, 0, 0.05, 0.3]))
    if not a.ndim:
        return
    axis = int(rng.integers(a.ndim))
    kwargs, args, result = {"axis": axis - a.ndim * int(rng.integers(2))}, [a], list(a.shape)
    if method == "reduceat":
        if not a.shape[axis]:
            return
        starts = layout([int(rng.integers(0, 6))], pick(["l", "l", "i", ">i8", "B"]), repeat=0)
        starts[...] = rng.integers(0, a.shape[axis], starts.shape)
        args.append(starts)
        result[axis] = len(starts)
    if chance(0.3):
        kwargs["dtype"] = np.dtype(pick("fdFDelh?"))
    if chance(0.4):
        kwargs["out"] = output(a, result)
    call(ufunc_for(a.dtype), method, *args, buffer=pick(BUFFERS), **kwargs)


def random_outer():
    a, b = layout(shape(3, 40), pick(INPUTS)), layout(shape(3, 6), pick(INPUTS))
    kwargs, result = {}, a.shape + b.shape
    if chance(0.3):
        kwargs["order"] = pick("CFAK")
    if chance(0.4):
        kwargs["out"] = output(a, result)
        if chance(0.5):
            kwargs["where"] = mask(result)
    call(pick(["add", "add", "subtract", "logical_or"]), "outer", a, b, buffer=pick(BUFFERS), **kwargs)


for i in range(1360):
    random_reduce()
    if i % 4 == 0:
        random_accumulate("accumulate")
        random_accumulate("reduceat")
        random_outer()

# --- what is left in the buffers and what is written in between --------------------------------

big = rng.integers(-(2**31), 2**31, 40).astype(">i4")
half = values(40, "d", 0.0)
for a, dtype in [(big, "D"), (half, "d"), (half.astype("F"), "l")]:
    for buffer in (16, 32, 8192):
        for x in (a, a.reshape(4, 10)[:, ::-1], a.reshape(2, 4, 5).swapaxes(0, 1)):
            for out in (np.array(3, "i"), np.array(1.5, "e")):
                call("add", "reduce", x, axis=None, dtype=np.dtype(dtype), out=out, buffer=buffer)
                call("add", "reduce", x, axis=0, dtype=np.dtype(dtype), buffer=buffer)

# --- warnings of conversions without elements, and those of the first conversion --------------------

for op in ("subtract", "add", "minimum"):
    for shape_, axis in (((2, 0, 3), 0), ((2, 0, 3), 1), ((3, 0), ()), ((0,), 0)):
        if op == "subtract" and axis == ():
            continue
        x = np.zeros(shape_, "D")
        call(op, "reduce", x, axis=axis, dtype=np.dtype("d"))
        call(op, "reduce", x, axis=axis, dtype=np.dtype("l"), initial=1)
        call(op, "accumulate", x, axis=0, dtype=np.dtype("d"))
    call(op, "outer", np.zeros(0, "l"), np.zeros(2, "i"), out=np.zeros((0, 2), "D"), where=np.zeros((0, 2), "?"))
for x in (np.array(np.inf, "f"), np.array([np.inf], "f"), np.array([[np.inf, 1], [2, np.nan]], ">f8")):
    for op, dtype in (("maximum", "h"), ("bitwise_and", "i"), ("add", "l"), ("logical_and", "?")):
        for initial in (None, 1):
            call(op, "reduce", x, axis=None, dtype=np.dtype(dtype), initial=initial)
            call(op, "reduce", x, axis=(), dtype=np.dtype(dtype), initial=initial, out=np.ones(x.shape, "h"))

# --- the order of the iteration, which outputs with repeated elements show ------------------------------

for sign in (1, -1):
    x = np.arange(12.0, dtype="f").reshape(4, 3)[::sign, ::sign]
    for order in ((0, 1), (1, 0)):
        repeated = np.lib.stride_tricks.as_strided(np.zeros(3, "D"), (4, 3), (0, 16))
        call("add", "accumulate", x, axis=1, dtype=np.dtype("D"), out=repeated)
        call("add", "reduceat", x, np.array([0, 2, 1]), axis=1, dtype=np.dtype("D"), out=repeated)

# --- outer: axes of length 1, and outputs that are an operand ------------------------------------------

for s, t in [((5, 1), (2,)), ((1, 5), (1,)), ((), (9, 1)), ((2, 9, 1), (1,)), ((1, 3, 5), (3,)), ((4, 1), (1, 1))]:
    for order in "CFAK":
        call("add", "outer", np.ones(s), np.ones(t, "B"), order=order)
        call("add", "outer", np.asfortranarray(np.ones(s)), np.ones(t), order=order)
for dtype in "Dhd":
    x = np.array([24, 3, 0], dtype)
    for keep in ([False, True, False], [False] * 3):
        call("logical_or", "outer", x, np.ones(1, "F"), out=x.reshape(3, 1), where=np.array(keep).reshape(3, 1))

# --- operands that cannot be converted ------------------------------------------------------------------

pairs = np.zeros((2, 3), "i4,f8")
for method, args in (("reduce", ()), ("accumulate", ()), ("reduceat", (np.array([0, 1]),))):
    call("logical_or", method, pairs, *args)
    call("logical_or", method, np.ones((2, 3)), *args, out=pairs[0] if method == "reduce" else pairs)
for x in (pairs, np.zeros((2, 3), "V4"), pairs[:, :0], pairs[0, 0]):
    call("add", "reduce", x)
    call("add", "reduce", x, axis=None, initial=1)
    call("add", "reduce", x, where=np.array(False))
    call("add", "reduce", x, out=np.zeros((2, 2)))
    call("add", "accumulate", x)
    call("add", "accumulate", x, out=np.zeros((2, 4)))
    call("add", "reduceat", x, np.array([0, 1]))
for where in (np.array(1), np.array(1.5), np.array([1, 0]), np.array(True)):
    call("add", "reduce", np.arange(6.0).reshape(3, 2), where=where)
# Outputs that repeat their elements and lie in the operand, or are not aligned.
as_strided = np.lib.stride_tricks.as_strided
for shape in [(7, 5), (3, 5, 4)]:
    for dtype in "hd":
        for step in [0, 1, 8]:
            for axis in range(len(shape)):
                for same in [False, True]:
                    x = values(math.prod(shape), dtype, 0).reshape(shape)
                    out = as_strided(x if same else x.copy(), shape, (step, *x.strides[1:]))
                    call("add", "accumulate", x, axis=axis, out=out)
                    call("add", "reduceat", x, np.array([0, 2, 1]), axis=axis, out=out[(slice(None),) * axis + (slice(3),)])
                    call("add", "reduce", x, axis=axis, out=out[(slice(None),) * axis + (0,)])
g.save()
