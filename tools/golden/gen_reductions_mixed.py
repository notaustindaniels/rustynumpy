"""Golden files for random calls of reductions with extreme values, mixed dtypes of all operands, outputs inside of the
input, and every error state (crates/core/tests/reductions); the same for objects."""

from golden import Golden

import numpy as np
from random_views import random_view
from reductions import CUMULATIVE, output, recorder, reduced_shape, some_axes

g = Golden("core", "reductions_mixed", duplicates="skip")
products = Golden("core", "reductions_mixed_products", duplicates="skip")
call = recorder(g, products)
rng = g.rng

DTYPES = [*"?bBhHiIlLqQefdFD", *"fdefdFD", ">f4", ">f8", ">i4", ">c8", ">f2", ">i8", ">c16", ">u2"]
OUTPUTS = [*"fdeFDlihbBQ?Lfdl", ">f8", ">i8", ">f4"]


def pick(items):
    return items[int(rng.integers(0, len(items)))]


def chance(p):
    return rng.random() < p


def extreme(dtype, n):
    """Elements that are small, special, tiny or huge."""
    kind = pick(["small", "small", "special", "bits", "wide", "huge", "tiny"])
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.integers(0, 2, n).astype(dtype)
    if dtype.kind in "iu":
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        if kind in ("small", "tiny"):
            return rng.integers(0 if low == 0 else -9, 10, n).astype(dtype)
        if kind == "special":
            return rng.choice(np.array([low, high, high - 1, 0, 1], dtype), n)
        return rng.integers(low, high, n, dtype=dtype.newbyteorder("="), endpoint=True).astype(dtype)
    if dtype.kind == "c":
        part = dtype.type(0).real.dtype
        a = np.empty(n, dtype.newbyteorder("="))
        a.real, a.imag = extreme(part, n), extreme(part, n)
        return a.astype(dtype)
    tiny, huge = float(np.finfo(dtype).tiny), float(np.finfo(dtype).max)
    if kind == "small":
        a = rng.integers(-40, 41, n) / 8
    elif kind == "special":
        a = rng.choice([0, 0, -0.0, -0.0, np.inf, -np.inf, np.nan, 1, 1, -1, huge, tiny], n)
    elif kind == "bits":
        a = np.frombuffer(rng.bytes(n * dtype.itemsize), dtype).copy()
        a[np.isnan(a)] = 1
    elif kind == "wide":
        a = rng.normal(size=n) * 10.0 ** rng.integers(-6, 5, n)
    else:
        a = rng.uniform(-1, 1, n) * (huge if kind == "huge" else tiny * 4)
    return a.astype(dtype)


def view(dtype, max_bytes=300):
    a = random_view(rng, dtype, max_bytes=max_bytes, broadcast=False)
    root = a
    while isinstance(root.base, np.ndarray):
        root = root.base
    with np.errstate(all="ignore"):
        root[...] = extreme(root.dtype, root.size).reshape(root.shape)
    return a


def part_of(a, shape):
    """An output inside of the input, if one has this shape."""
    for _ in range(20 if a.ndim and a.flags.writeable else 0):
        index = tuple(int(rng.integers(0, n)) if n and chance(0.5) else slice(None, None, pick([1, -1])) for n in a.shape)
        b = a[index]
        if isinstance(b, np.ndarray) and b.shape == shape and b.size:
            return b
    return None


def some_output(a, shape, dtypes):
    inside = part_of(a, shape) if chance(0.3) else None
    return output(rng, pick(dtypes), shape) if inside is None else inside


def reduction(name):
    a = view(pick(DTYPES))
    axis = some_axes(rng, a.ndim)
    kwargs = {"axis": axis}
    if chance(0.25):
        kwargs["keepdims"] = True
    if name not in ("max", "min", "any", "all", "ptp") and chance(0.3):
        kwargs["dtype"] = np.dtype(pick("fdefdFDilbB?Q"))
    if chance(0.25):
        kwargs["out"] = some_output(a, reduced_shape(a.shape, axis, kwargs.get("keepdims")), OUTPUTS)
    if name != "ptp" and chance(0.25):
        shape = a.shape[int(rng.integers(0, a.ndim + 1)) :]
        kwargs["where"] = np.asarray(rng.integers(0, 3, shape) > 0)
        if name in ("max", "min"):
            kwargs["initial"] = pick([0, 1.5, -3, 100])
    elif name in ("sum", "prod", "max", "min") and chance(0.2):
        kwargs["initial"] = pick([0, 1, -1, 2.5, 1e30, 1e300, np.nan, -np.inf, 2**40, None, np.float32(2), np.int8(-1)])
    if name in ("var", "std"):
        if chance(0.3):
            kwargs["ddof"] = pick([1, 2, 3, 0.5, 1.0, -1, -2.5, 100, 0.0, np.int64(1), np.float32(0.5)])
        elif chance(0.15):
            kwargs["correction"] = pick([1, 0, 0.5, 2, 1.0])
            if chance(0.4):
                kwargs["ddof"] = pick([0, 0.0, 1])
        if chance(0.15):
            kwargs["mean"] = pick([1.0, 2, 1j]) if chance(0.3) else np.ones(reduced_shape(a.shape, axis, True), pick("fdeFDil"))
    return a, kwargs


def positions():
    a = view(pick(DTYPES))
    if chance(0.5) and a.flags.writeable:
        with np.errstate(all="ignore"):
            a[...] = np.nan_to_num(a.real).astype("f8") % 3
        if a.dtype.kind in "fc" and chance(0.5):
            a[rng.integers(0, 40, a.shape) == 0] = np.nan
    axis = None if not a.ndim or chance(0.2) else int(rng.integers(-a.ndim, a.ndim))
    kwargs = {"axis": axis}
    if chance(0.3):
        kwargs["keepdims"] = True
    if chance(0.3):
        shape = reduced_shape(a.shape, axis, kwargs.get("keepdims"))
        kwargs["out"] = some_output(a, shape, ["l", "l", "q", ">i8", "i", "b", "d", "L", "f"])
    return a, kwargs


def cumulative(name):
    a = view(pick(DTYPES))
    axis = None if not a.ndim or chance(0.2) else int(rng.integers(-a.ndim, a.ndim))
    kwargs = {"axis": axis}
    if chance(0.3):
        kwargs["dtype"] = np.dtype(pick("fdeFDilbB?Q"))
    shape = list(a.shape if axis is not None else (a.size,))
    if name not in CUMULATIVE and chance(0.5):
        kwargs["include_initial"] = True
        shape[axis or 0] += 1
    if chance(0.3):
        kwargs["out"] = output(rng, pick(OUTPUTS), tuple(shape))
    return a, kwargs


def rounding():
    a = view(pick(DTYPES))
    kwargs = {"decimals": pick([0, 1, 2, 3, -1, -2, -3, 5, 8, 9, 10, 16, 17, 40, 300, -8, -9, -18, -19, -40, -310])}
    if chance(0.3):
        kwargs["out"] = a if chance(0.2) and a.flags.writeable else output(rng, pick(OUTPUTS), a.shape)
    return a, kwargs


TOLERANCES = [
    0, 1, 1e-3, 0.5, -0.1, 1e300, 1e308, 1e-320, np.float32(0.1), np.float64(1e-5), np.float16(100), np.array([0.5]),
    np.array(2), 1j, np.array(1e30, "f"), np.int64(3), True, np.array(1j), np.inf, np.float32("nan"), np.array(1e308),
]  # fmt: skip
OTHERS = [
    0, 1, 1.5, np.nan, np.inf, 1e308 + 1e308j, 2j, 2**63, -(2**63), np.float32(1), np.float64(1e308),
    np.complex64(3e38 + 3e38j), np.complex128(1.7e308 + 1.7e308j), np.int8(-128), np.uint64(2**64 - 1),
]  # fmt: skip


def comparison(name):
    a = view(pick(DTYPES))
    if chance(0.5):
        with np.errstate(all="ignore"):
            b = np.array(a * pick([1, 1, 1 + 1e-5, 1 - 1e-5, 1.001])).astype(pick([a.dtype, a.dtype, "f", "d", "D"]), order="K")
    else:
        b = pick(OTHERS)
    if chance(0.15):
        a = pick(OTHERS)
    if chance(0.2):
        a, b = b, a
    kwargs = {}
    if name != "array_equiv" and chance(0.4):
        kwargs["equal_nan"] = True
    if name in ("isclose", "allclose"):
        for tolerance in ("rtol", "atol"):
            if chance(0.4):
                kwargs[tolerance] = pick(TOLERANCES)
        return (a, b), kwargs
    return (np.asarray(a), np.asarray(b)), kwargs


NAMES = ["sum", "prod", "max", "min", "any", "all", "ptp", *["mean"] * 3, *["var"] * 3, "std", "std"]
STATES = ["", "", "", " raise", " ignore", " warn", " buffer", " buffer warn"]
for _ in range(1900):
    name = pick(NAMES)
    a, kwargs = reduction(name)
    call(name + pick(STATES), a, **kwargs)
for _ in range(350):
    a, kwargs = positions()
    call(pick(["argmax", "argmin"]) + pick(STATES), a, method=True, **kwargs)
for _ in range(450):
    name = pick([*CUMULATIVE, "cumulative_sum", "cumulative_prod"])
    a, kwargs = cumulative(name)
    call(name + pick(STATES), a, **kwargs)
for _ in range(300):
    a, kwargs = rounding()
    call("round" + pick(STATES), a, method=True, **kwargs)
for _ in range(800):
    name = pick(["isclose", "isclose", "isclose", "allclose", "array_equal", "array_equiv"])
    args, kwargs = comparison(name)
    call(name + pick(STATES), *args, **kwargs)
# Conversions of the result reset the status flags.
for name in ["sum", *CUMULATIVE]:
    for dtype in "?dlbeF":
        for shape in [(3,), (40, 3)]:
            for value in [1e200, 1e308, 1e-250, np.nan]:
                call(name, np.full(shape, value), axis=0, out=np.zeros(shape[1:] if name == "sum" else shape, dtype))
for name in ["sum", *CUMULATIVE]:
    for given in "eBqd":
        for wanted in "?bhqe":
            for dtype in "eBf":
                a = np.array([200, 250, 255], given) * 200 if given != "B" else np.full(3, 200, "B")
                call(name, a, dtype=np.dtype(dtype), axis=0, out=np.zeros(() if name == "sum" else 3, wanted))
g.save()
products.save()

# --- objects -------------------------------------------------------------------------------

g = Golden("core", "reductions_mixed_objects", duplicates="skip")
call = recorder(g)
rng = g.rng
INTEGERS = [0, 1, 2, 3, -1, -5, 7]
FLOATS = [0.5, -1.25, 2.0, 1e10, -0.0]
ELEMENTS = [
    INTEGERS, INTEGERS, FLOATS, INTEGERS + FLOATS, [True, False], [*INTEGERS, True], [2**64, 2**70, -(2**65), 1],
    ["a", "b", "abc", ""], [None, 1, 2], [1j, 2, 3.5, -1 + 2j], [np.nan, 1.0, 2, np.inf], [1e308, 1.7e308, -1e308],
    [b"a", b"b"], [b"ab", b"c\0"], [None], [*INTEGERS, 2**63, -(2**63)],
]  # fmt: skip


def objects(shape=None):
    items = pick(ELEMENTS)
    if shape is None:
        shape = tuple(int(n) for n in rng.choice([0, 1, 2, 3, 4], pick([0, 1, 1, 1, 2, 2, 3]), p=[0.05, 0.2, 0.25, 0.25, 0.25]))
    a = np.empty(shape, object)
    for i in np.ndindex(shape):
        a[i] = pick(items)
    a = a.T if chance(0.3) else a
    return a[::-1] if a.ndim and chance(0.3) else a


def object_reduction(name):
    a = objects()
    axis = some_axes(rng, a.ndim)
    kwargs = {"axis": axis}
    if chance(0.25):
        kwargs["keepdims"] = True
    if name in ("sum", "prod", "mean", "var", "std") and chance(0.3):
        kwargs["dtype"] = np.dtype(pick("OOdDlf"))
    if name != "ptp" and chance(0.2):
        kwargs["where"] = np.asarray(rng.integers(0, 3, a.shape) > 0)
        if name in ("max", "min"):
            kwargs["initial"] = pick([0, 1.5, -3])
    elif name in ("sum", "prod", "max", "min") and chance(0.2):
        kwargs["initial"] = pick([0, 2, 1.5, None])
    if chance(0.2):
        # An output of objects for another dtype crashes NumPy.
        numeric = "dtype" in kwargs or name in ("any", "all")
        kwargs["out"] = np.ones(reduced_shape(a.shape, axis, kwargs.get("keepdims")), "d" if numeric else pick("Od"))
    if name in ("var", "std") and chance(0.3):
        kwargs["ddof"] = pick([1, 2, 0.5, 1.0])
    return a, kwargs


for _ in range(1500):
    name = pick([*NAMES, "argmax", "argmin", *CUMULATIVE, "cumulative_sum", "isclose", "array_equal", "array_equiv"])
    if name in NAMES:
        a, kwargs = object_reduction(name)
        call(name, a, **kwargs)
    elif name in ("isclose", "array_equal", "array_equiv"):
        a = objects()
        call(name, a, pick([a.copy(), objects(a.shape), np.ones(a.shape), np.array(1), np.array(2.5)]))
    else:
        a = objects()
        axis = None if not a.ndim or chance(0.3) else int(rng.integers(-a.ndim, a.ndim))
        call(name, a, axis=axis, method=name != "cumulative_sum")
g.save()
