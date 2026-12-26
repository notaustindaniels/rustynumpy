"""Golden cases for ufunc.reduce, accumulate, reduceat and outer: dtypes, layouts, options, errors."""

import itertools

from golden import *  # must come before numpy
import numpy as np

from random_views import random_view

g = Golden("core", "ufunc_reduce", duplicates="skip")
rng = g.rng
FAR = [np.add, np.subtract, np.multiply, np.maximum, np.minimum, np.logical_or, np.logical_and,
       np.bitwise_and, np.bitwise_or, np.logaddexp, np.divmod, np.negative, np.matmul]
UFUNCS = {u.__name__: u for u in FAR}


def call(op, *args, **kwargs):
    """`op` is for example "add.reduce", or "add.reduce small buffer"."""
    name, _, small = op.partition(" ")
    ufunc, method = name.split(".")
    method = getattr(UFUNCS[ufunc], method)

    def run(*args, **kwargs):
        old = np.setbufsize(16) if small else None
        try:
            return method(*args, **kwargs)
        finally:
            if small:
                np.setbufsize(old)

    mutates = ("out",) if kwargs.get("out") is not None else ()
    try:
        g.case(op, run, *args, mutates=mutates, **kwargs)
    except Unencodable as e:
        if "longdouble" not in str(e):
            raise


def fill(a):
    """Give all memory of `a` values whose sums depend on the order."""
    root = a
    while isinstance(root.base, np.ndarray):
        root = root.base
    dt = root.dtype
    if dt.char in "gG":
        # Sums that are exact, as the port computes with double precision.
        root[...] = rng.integers(-100, 100, root.shape)
    elif dt.kind == "b":
        root[...] = rng.integers(0, 2, root.shape)
    elif dt.kind in "iu":
        root[...] = rng.integers(0 if dt.kind == "u" else -100, 100, root.shape)
    else:
        # Few digits compress better, and rounding shows as well.
        high = 2 if dt.kind == "f" and dt.itemsize == 2 else 4
        scale = 10.0 ** rng.integers(-2, high, root.shape)
        v = np.round(rng.uniform(-1, 1, root.shape) * scale, 3)
        if dt.kind == "c":
            v = v + 1j * np.round(rng.uniform(-1, 1, root.shape) * scale, 3)
        root[...] = v
    return a


def view(dtype, max_ndim=4, max_bytes=400):
    a = fill(random_view(rng, dtype, max_ndim, max_bytes, broadcast=False))
    if a.ndim < max_ndim and rng.integers(0, 12) == 0:
        a = np.broadcast_to(a, (int(rng.integers(1, 4)), *a.shape))
    return a


def some_axes(ndim, none=0.3):
    if rng.random() < none:
        return None
    if ndim and rng.random() < 0.5:
        return int(rng.integers(-ndim, ndim))
    chosen = [a for a in range(ndim) if rng.random() < 0.5]
    rng.shuffle(chosen)
    return tuple(int(a) - ndim * int(rng.integers(0, 2)) for a in chosen)


def reduced_shape(shape, axis, keepdims):
    ndim = len(shape)
    if not ndim:
        return ()
    axes = range(ndim) if axis is None else [axis] if isinstance(axis, int) else axis
    axes = {a % ndim for a in axes}
    if keepdims:
        return tuple(1 if i in axes else n for i, n in enumerate(shape))
    return tuple(n for i, n in enumerate(shape) if i not in axes)


def output(dtype, shape):
    """An output with some layout."""
    kind = rng.integers(0, 5)
    if kind == 0:
        a = np.zeros(tuple(2 * n for n in shape), dtype)[(*(slice(None, None, 2) for _ in shape), ...)]
    elif kind == 1:
        a = np.zeros(shape, dtype)[(*(slice(None, None, -1) for _ in shape), ...)]
    else:
        a = np.zeros(shape, dtype, order="F" if kind == 2 else "C")
    if a.shape != tuple(shape):
        a = np.zeros(shape, dtype)
    a[...] = 1
    return a


# --- the order of the operations ---------------------------------------------------------

BUFFERS = ["", " small buffer"]
for i in range(1500):
    dtype = rng.choice(["f", "f", "d", "F", "D", "e", ">f4", ">f8", "h", "i", "g"])
    a = view(dtype, max_bytes=200 if i % 3 else 500)
    kwargs = {"axis": some_axes(a.ndim)}
    if rng.random() < 0.4:
        kwargs["dtype"] = np.dtype(str(rng.choice(["f", "d", "F", "D", "e"])))
    if rng.random() < 0.2:
        kwargs["keepdims"] = True
    if rng.random() < 0.3:
        shape = reduced_shape(a.shape, kwargs["axis"], kwargs.get("keepdims"))
        kwargs["out"] = output(str(rng.choice(["f", "d", "e", ">f8", "F"])), shape)
    if rng.random() < 0.25:
        kwargs["initial"] = [None, 1.5, 2, 1e10][rng.integers(0, 4)]
    if rng.random() < 0.25:
        shape = a.shape[int(rng.integers(0, a.ndim + 1)):]
        kwargs["where"] = np.asarray(rng.integers(0, 3, shape) > 0)
        if kwargs.get("initial", 0) is None:
            del kwargs["initial"]
    call("add.reduce" + BUFFERS[i % 3 > 0], a, **kwargs)

for i in range(500):
    dtype = str(rng.choice(["f", "d", "i", "h", ">f8", "B"]))
    op = str(rng.choice(["maximum", "maximum", "minimum", "subtract"]))
    a = view(dtype, max_bytes=300)
    axis = some_axes(a.ndim)
    if op == "subtract" and rng.random() < 0.9:
        axis = int(rng.integers(0, a.ndim)) if a.ndim else 0
    kwargs = {"axis": axis, "keepdims": bool(rng.integers(0, 2))}
    if rng.random() < 0.3:
        shape = reduced_shape(a.shape, axis, kwargs["keepdims"])
        kwargs["out"] = output(str(rng.choice(["f", "d", "i", ">f8"])), shape)
    if rng.random() < 0.4:
        kwargs["dtype"] = np.dtype(str(rng.choice(["f", "d", "i"])))
    call(op + ".reduce" + BUFFERS[i % 3 > 0], a, **kwargs)

# --- dtypes ------------------------------------------------------------------------------

DTYPES = "?bBhHiIlLqQefdFD"
for dtype in DTYPES:
    v = fill(np.zeros((2, 3), dtype))
    for op in UFUNCS:
        if op in ("divmod", "negative", "matmul"):
            continue
        if op == "multiply" and v.dtype.kind == "c":
            v = np.round(v)  # the last bit depends on the CPU
        for method in ["reduce", "accumulate"]:
            call(f"{op}.{method}", v)
            call(f"{op}.{method}", v[:0])
            call(f"{op}.{method}", v[:, :0], axis=1)
        call(f"{op}.reduceat", v, np.array([0, 1, 0]))
        call(f"{op}.reduce", v, axis=None)
        call(f"{op}.reduce", v[:0], axis=(0, 1))
        call(f"{op}.reduce", v[:1, :1], axis=None)
        call(f"{op}.reduce", v, axis=(1,), initial=None)
    for out in "?bilLfdD":
        for op in ["add", "maximum", "logical_or"]:
            call(op + ".reduce", v, out=np.ones(3, out))
            call(op + ".accumulate", v, out=np.ones((2, 3), out))
            call(op + ".reduce", v, axis=1, dtype=np.dtype(out))
for initial in [0, 1, -1, 300, 2.5, 1e300, -1e300, 2**70, 1 + 2j, float("nan"), True, None, "3",
                np.int8(4), np.float32(0.1), np.array(7), np.array([7]), np.array([1, 2])]:
    for dtype in "?bBilfdDe":
        v = fill(np.zeros((2, 2), dtype))
        call("add.reduce", v, initial=initial)
        call("maximum.reduce", v, axis=None, initial=initial)
        call("add.reduce", v[:0], initial=initial)
    call("bitwise_and.reduce", np.array([3, 6], "u1"), initial=initial)

for a, d in [("i,f", None), ("V3", None), ("d", "M8[s]"), ("d", "m8[s]"), ("d", ">f8"), ("d", "V")]:
    v = np.zeros((2, 2), a)
    kwargs = {} if d is None else {"dtype": np.dtype(d)}
    call("multiply.reduce", v, **kwargs)
    call("multiply.accumulate", v, **kwargs)
    call("subtract.reduceat", v, np.array([0, 1]), **kwargs)

# --- options and errors --------------------------------------------------------------------

v = fill(np.zeros((2, 3, 4)))
AXES = [None, 0, 1, -1, 2, 3, -3, -4, (), (0,), (0, 1), (1, 0), (0, 0), (0, -3), (0, 5), (0, 0, 5),
        (0, 1, 2), (-1, -3), (0,) * 65]
for op in ["add", "subtract"]:
    for axis in AXES:
        for a in [v, v[0, 0], v[0, 0, 0]]:
            call(op + ".reduce", a, axis=axis)
            call(op + ".accumulate", a, axis=axis)
            call(op + ".reduceat", a, np.array([0, 1]), axis=axis)
        call(op + ".reduce", v, axis=axis, keepdims=True)
        call(op + ".reduce", v[:, :0], axis=axis, keepdims=True)
        call(op + ".reduce", v[:, :0], axis=axis)
        call(op + ".accumulate", v[:, :0], axis=axis)
OUT = [(), (1,), (3,), (4,), (3, 4), (2, 4), (1, 3, 4), (2, 3, 4), (2, 1, 4), (1, 1, 1), (2, 3),
       (2, 3, 1), (2, 1), (2, 3, 4, 2), (1, 2, 3, 4)]
for shape in OUT:
    for dtype in "dfl":
        out = np.ones(shape, dtype)
        for keepdims in [False, True]:
            call("add.reduce", v, out=out, keepdims=keepdims)
            call("add.reduce", v, out=out, keepdims=keepdims, axis=(0, 2))
            call("maximum.reduce", v, out=out, keepdims=keepdims, axis=())
        call("add.accumulate", v, out=out)
        call("add.accumulate", v[0], out=out, axis=1)
        if shape:  # NumPy crashes
            call("add.accumulate", v[0, 0], out=out)
            call("add.accumulate", v[0, 0, :0], out=out)
            call("add.accumulate", v[0, 0, :1], out=out)
        call("add.accumulate", v[0, :, :1], out=out)
        call("add.reduceat", v, np.array([0, 1]), out=out)
        call("add.reduceat", v, np.array([0]), out=out)
        call("add.reduceat", v[0], np.array([0, 2, 1]), out=out)
        call("add.reduceat", v[0, 0], np.array([0, 2, 1]), out=out)
        call("add.reduceat", v[0, 0], np.array([], "l"), out=out)
for shape in [(), (4,), (3, 4), (3, 1), (2, 3, 4), (2, 1, 1), (3,), (2, 4), (1, 1, 1, 1), (2, 3, 4, 1), (0,)]:
    mask = np.asarray(rng.integers(0, 3, shape) > 0)
    for op in ["add", "maximum", "subtract", "logical_or"]:
        for kwargs in [{}, {"axis": None}, {"axis": 1, "keepdims": True}, {"initial": 3},
                       {"initial": None}, {"out": np.ones((3, 4))}, {"axis": (0, 2), "initial": 0}]:
            call(op + ".reduce", v, where=mask, **kwargs)
for mask in [np.array([1, 0, 1, 1]), np.array([1.0, 0, 1, 1]), np.array(["a"] * 4)]:
    call("add.reduce", v, where=mask)
read_only = np.ones(4)
read_only.flags.writeable = False
call("add.reduce", v[0], out=read_only)
call("add.accumulate", v[0, 0], out=read_only)
call("add.reduceat", v[0, 0], np.arange(4), out=read_only)
for op in ["divmod", "negative", "matmul", "add"]:
    for method in ["reduce", "accumulate"]:
        call(f"{op}.{method}", np.array(1.0), axis=5)
    call(op + ".reduceat", v, np.array([9]), axis=5)
    if op != "divmod":
        call(op + ".outer", v[0, 0], v[0, 0])
for ind in [[0, 4], [-1], [2, 1, 0], [3, 3, 3], [], [0, 3, 1, 2]]:
    for dtype in ["l", "b", "B", "L", ">i8", "d", "D", "?"]:
        if min(ind, default=0) < 0 and dtype in "BL?":
            continue
        indices = np.array(ind, dtype)
        call("add.reduceat", v, indices, axis=2)
        call("subtract.reduceat", v[0, 0], indices)
for ind in [np.array(1), np.array([[0, 1]]), np.array([[0.5]]), np.array(0.5), np.array([3, 9, 0, 9])[::2]]:
    call("add.reduceat", v, ind)
    call("add.reduceat", v[..., :0], ind, axis=2)

# --- accumulate and reduceat on all layouts ----------------------------------------------

for i in range(700):
    dtype = str(rng.choice(["f", "d", "F", "e", ">f4", "h", "i", "?"]))
    a = view(dtype, max_bytes=300)
    kwargs = {"axis": int(rng.integers(0, a.ndim)) if a.ndim else 0}
    if rng.random() < 0.3:
        kwargs["dtype"] = np.dtype(str(rng.choice(["f", "d", "e", "l"])))
    shape = list(a.shape)
    args = (a,)
    op = str(rng.choice(["add", "add", "subtract", "maximum"]))
    if dtype == "F" and op == "maximum" or a.ndim == 0:
        continue
    if i % 2 and a.shape[kwargs["axis"]]:
        ind = rng.integers(0, a.shape[kwargs["axis"]], rng.integers(0, 6))
        shape[kwargs["axis"]] = len(ind)
        args = (a, ind)
    if rng.random() < 0.4:
        kwargs["out"] = output(str(rng.choice(["f", "d", "e", ">f8", "F", "l"])), shape)
    call(op + (".reduceat" if len(args) > 1 else ".accumulate"), *args, **kwargs)

# --- operands in the same memory -------------------------------------------------------------

for dtype in ["d", "f", ">f4", "i"]:
    for out in ["same", "d", "f"]:
        if out not in ("same", dtype):
            continue

        def block(*shape):
            return fill(np.zeros(shape, dtype))

        a = block(4, 4)
        for axis in [0, 1]:
            for op in ["add", "subtract"]:
                call(op + ".accumulate", a, axis=axis, out=a)
                call(op + ".accumulate", a, axis=axis, out=a.T)
                call(op + ".accumulate", a, axis=axis, out=a[::-1])
                call(op + ".accumulate", a[:-1], axis=axis, out=a[1:])
                call(op + ".accumulate", a[1:], axis=axis, out=a[:-1])
                call(op + ".reduce", a, axis=axis, out=a[1])
                call(op + ".reduce", a, axis=axis, out=a[:, 2])
                call(op + ".reduce", a[1:], axis=axis, out=a[0, : 3 + (axis == 0)])
                call(op + ".reduceat", a, np.arange(4), axis=axis, out=a)
                call(op + ".reduceat", a, np.array([0, 2, 1, 3]), axis=axis, out=a)
                call(op + ".reduceat", a, np.array([0, 2, 1, 3]), axis=axis, out=a.T)
        a = block(9)
        for x, y in [(a, a), (a[:-1], a[1:]), (a[1:], a[:-1]), (a, a[::-1]), (a[::2], a[:5]),
                     (a[:4], a[4:8]), (a[:4], a[5:]), (a[::2][:4], a[1::2])]:
            call("add.accumulate", x, out=y)
            call("add.reduceat", x, np.arange(len(x))[::-1].copy(), out=y)
        call("add.reduce", a, out=a[3:4].reshape(()))
        call("add.reduce", a, keepdims=True, out=a[:1])
ind = np.array([0, 2, 1, 3])
call("add.reduceat", np.arange(4), ind, out=ind)
mask = np.array([[True, False], [False, True]])
call("logical_or.reduce", np.array([[False, True], [True, True]]), where=mask, out=mask[0])
call("add.reduce", mask, where=mask, out=mask[1])

# --- outer ------------------------------------------------------------------------------------

for a, b in itertools.product([1, 2.5, np.float32(2), np.arange(3, dtype="i1"), np.ones((2, 1), "f"),
                               np.zeros((0, 2)), np.asfortranarray(v[0])], repeat=2):
    call("add.outer", a, b)
    call("multiply.outer", a, b, dtype=np.dtype("d"))
call("add.outer", np.ones((1,) * 40), np.ones((1,) * 30))
call("add.outer", np.ones(2), np.ones(2), out=np.zeros((2, 2), "f"), where=np.eye(2) > 0)
call("add.outer", np.ones(2), np.ones(2), out=np.zeros((2, 3)))
call("add.outer", np.ones(2), np.ones(3), order="F")
call("add.outer", np.ones(2, "i1"), 200)

# --- errors of casts and of the loop -----------------------------------------------------------

big = np.array([1e300, 1.0, -1e300, 1e308, 1e308])
for kwargs in [{}, {"dtype": np.dtype("f")}, {"out": np.zeros((), "f")}, {"initial": 1e300, "dtype": np.dtype("f")}]:
    for bufsize in BUFFERS:
        call("add.reduce" + bufsize, big, **kwargs)
        call("multiply.reduce" + bufsize, big, **kwargs)
        call("maximum.reduce" + bufsize, big, **kwargs)
        kw = dict(kwargs)
        kw.pop("initial", None)
        if "out" in kw:
            kw["out"] = np.zeros(5, "f")
        call("add.accumulate" + bufsize, big, **kw)
        call("maximum.accumulate" + bufsize, big, **kw)
        call("add.reduceat" + bufsize, big, np.array([0, 2, 1, 3, 3]), **kw)
nan = np.array([np.nan, 1.0, 1e30, 3.0])
for op in ["add", "maximum"]:
    call(op + ".reduce", nan, out=np.zeros((), "i"))
    call(op + ".accumulate", nan, out=np.zeros(4, "i"))
    call(op + ".reduceat", nan, np.array([0, 1]), out=np.zeros(2, "h"))
for n, bad in [(3, 0), (3, 2), (40, 5), (40, 17), (40, 39)]:
    text = np.array(["1"] * n, "U1")
    text[bad] = "x"
    for op in ["minimum", "subtract"]:
        for method in ["reduce", "accumulate"]:
            call(f"{op}.{method} small buffer", text, dtype=np.dtype("d"))
            shape = () if method == "reduce" else (n,)
            call(f"{op}.{method} small buffer", text, dtype=np.dtype("d"), out=np.ones(shape))
        call(op + ".reduce small buffer", text.reshape(1, n).repeat(2, 0), axis=0, dtype=np.dtype("d"), out=np.ones(n))

# --- outputs whose elements overlap with each other -------------------------------------------
for dtype in "hdb":
    a = (np.arange(24) % 11 + 1).astype(dtype).reshape(2, 3, 4)
    for strides in [(1, 1, 1), (4, 1, 2), (1, -2, 3), (0, 3, 1), (2, 1, 1), (-1, 5, 1)]:
        for unit in {1, a.itemsize}:
            for kind in [dtype, "f"]:
                room = np.arange(400).astype(kind)
                view = [np.ndarray(shape, kind, room, 200 * room.itemsize // 2, [
                    s * (unit if kind == dtype else room.itemsize) for s in strides[-len(shape):]])
                    for shape in [(2, 3, 4), (3, 4)]]
                axis = abs(strides[0]) % 3
                call("add.accumulate", a, axis=axis, out=view[0])
                call("add.reduceat", a, np.arange(a.shape[axis]), axis=axis, out=view[0])
                call("add.reduce", a, axis=0, out=view[1])
g.save()


# --- large arrays, which both sides compute ---------------------------------------------------

g = Golden("core", "ufunc_reduce_large", duplicates="skip")
rng = g.rng


def numbers(n):
    """Pseudo-random numbers of all sizes."""
    k = np.arange(n, dtype="l") * 7919 % 10007
    return (k - 5000) / (1.0 + k % 97 * (k % 13))


def large(method, dtype, shape, order, steps, axis, kwargs):
    full = [n * abs(s) for n, s in zip(shape, steps)]
    a = numbers(int(np.prod(full))).astype(dtype).reshape(full, order=order)
    a = a[tuple(slice(None, None, s) for s in steps)]
    method, _, small = method.partition(" ")
    old = np.setbufsize(int(small or 8192))
    try:
        kwargs = {k: v for k, v in zip(["dtype", "initial"], kwargs) if v is not None}
        if method == "reduceat":
            return np.add.reduceat(a, np.arange(0, a.shape[axis], 100), axis=axis, **kwargs)
        r = getattr(np.add, method)(a, axis=axis, **kwargs)
        return r[..., ::97] if method == "accumulate" else r
    finally:
        np.setbufsize(old)


SHAPES = [(20000,), (8192,), (8193,), (3, 9000), (9000, 3), (100, 90), (17, 33, 21), (2, 5000, 2), (30, 40, 3, 5),
          (1, 9000), (128, 128)]
for i in range(700):
    shape = SHAPES[rng.integers(0, len(SHAPES))]
    steps = [int(s) for s in rng.choice([1, 1, 1, 1, 2, -1, -2], len(shape))]
    if rng.random() < 0.4:
        steps = [1] * len(shape)
    method = str(rng.choice(["reduce", "reduce", "reduce", "reduce 1600", "reduce 160", "accumulate", "reduceat"]))
    axis = int(rng.integers(0, len(shape)))
    if method.startswith("reduce") and method != "reduceat" and rng.random() < 0.6:
        axis = some_axes(len(shape))
    dtype = str(rng.choice(["f", "f", "d", "F", "e", ">f4", ">f8", "i"]))
    kw = [None, None]
    if rng.random() < 0.5:
        kw[0] = np.dtype(str(rng.choice(["f", "d", "F", "e"])))
    if rng.random() < 0.2 and method != "accumulate" and method != "reduceat":
        kw[1] = 3.5
    args = (method, np.dtype(dtype), shape, str(rng.choice(["C", "C", "F"])), steps, axis, kw)
    result = large(*args)
    if np.size(result) > 200:
        g.case("last", lambda *a: np.ravel(large(*a))[:: np.size(result) // 40], *args)
    else:
        g.case("all", large, *args)
g.save()

# --- times --------------------------------------------------------------------------------------

g = Golden("core", "ufunc_reduce_times", duplicates="skip")
rng = g.rng
for i in range(120):
    shape = [int(n) for n in rng.choice([0, 1, 2, 3], int(rng.integers(1, 4)), p=[0.1, 0.2, 0.3, 0.4])]
    values = rng.integers(-50, 50, shape)
    if rng.random() < 0.3:
        values[rng.random(shape) < 0.2] = np.iinfo("l").min
    dtype = str(rng.choice(["m8[s]", "m8[D]", ">m8[ms]", "M8[s]", "M8[D]"]))
    x = values.astype("l").view(dtype.replace(">", "")).astype(dtype)
    name = str(rng.choice(["add", "maximum", "minimum"] if "m" == x.dtype.kind else ["maximum", "minimum"]))
    ufunc = getattr(np, name)
    axis = int(rng.integers(0, len(shape)))
    kw = {"axis": [axis, None][rng.integers(0, 2)], "keepdims": bool(rng.integers(0, 2))}
    if name == "add" and rng.random() < 0.3:
        kw["initial"] = np.timedelta64(5, "D" if "D" in dtype else "s")
    if name == "add" and rng.random() < 0.3:
        kw["where"] = np.asarray(rng.random(shape) < 0.6)
    g.case(f"{name}.reduce", ufunc.reduce, x, **kw)
    g.case(f"{name}.accumulate", ufunc.accumulate, x, axis=axis)
    if shape[axis]:
        g.case(f"{name}.reduceat", ufunc.reduceat, x, rng.integers(0, shape[axis], 3), axis=axis)
g.save()
