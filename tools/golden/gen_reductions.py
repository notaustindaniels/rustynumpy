"""Golden files for sums, means, extrema, rounding and so on (crates/core/tests/reductions):
every function with every dtype, layout and axis, and the errors."""

from golden import ALL_DTYPES, ALL_NUMERIC, LONGDOUBLES, LONGLONGS, STRUCTURED, Golden, layouts, special

import numpy as np
from reductions import ARGS, CUMULATIVE, REDUCTIONS, output, recorder, reduced_shape, specials, values

g = Golden("core", "reductions", duplicates="skip")
products = Golden("core", "reductions_products", duplicates="skip")
call = recorder(g, products)
rng = g.rng
NUMBERS = ALL_NUMERIC + LONGLONGS + LONGDOUBLES
FLOATING = [np.dtype(c) for c in "efdFD"]
ALL = REDUCTIONS + ARGS + CUMULATIVE

# --- values ------------------------------------------------------------------------------

for dtype in NUMBERS:
    for a in specials(dtype):
        if dtype.char in "gG":
            a = values(dtype, 9, rng)
        for name in ALL:
            call(name, a)
        for decimals in [0, 1, -1, 3]:
            call("round", a, decimals=decimals)
        for name in ["cumulative_sum", "cumulative_prod"]:
            call(name, a[:7], include_initial=True)
            call(name, a[:7])
        # One result per number.
        for name in ["mean", "var", "std", "ptp"]:
            call(name, a[:, None], axis=1)
        for name in ["mean", "var"]:
            for state in ["raise", "ignore", "warn"]:
                call(f"{name} {state}", a[:6])
    for shape in [(), (1,), (5,), (3, 4)]:
        a = values(dtype, shape, rng)
        for name in REDUCTIONS + CUMULATIVE:
            call(name, a)
            if shape and name != "ptp":
                call(name, a, axis=0)
        for name in ARGS:
            call(name, a)
            call(name, a, axis=-1)
            call(name, a, keepdims=True)
        for decimals in [0, 1, 2, -1, -2, 7]:
            call("round", a, decimals=decimals)
        for name in ["mean", "var", "std"]:
            call(name, a, keepdims=True)
        call("var", a, ddof=1)

# Positions in the vector loops, and in what is left.
for dtype in NUMBERS:
    for n in [15, 16, 17, 33, 70, 130]:
        a = np.zeros(n, dtype)
        for name in ARGS:
            for at in {0, int(rng.integers(0, n)), n - 1}:
                b = a.copy()
                b[at] = 1 if name == "argmax" or dtype.kind in "bu" else -1
                if at < n - 1:
                    b[int(rng.integers(at + 1, n))] = b[at]
                if name == "argmin" and dtype.kind in "bu":
                    b = (1 - b.astype("i8")).astype(dtype)
                call(name, b)
                if dtype.kind in "fc" and n in (17, 70):
                    b[int(rng.integers(0, n))] = np.nan
                    b[int(rng.integers(0, n))] = np.nan
                    call(name, b)

# --- layouts and axes --------------------------------------------------------------------

for dtype in ["f", "d", "e", "D", "h", "Q", "?"]:
    a = values(dtype, (3, 2, 4), rng)
    for i, b in enumerate(layouts(a)):
        for k, name in enumerate(ALL):
            axes = [None, 0, 1, 2]
            if name not in ARGS + CUMULATIVE:
                axes += [(0, 1), (2, 0), (1, 2), (0, 1, 2), ()]
            for j in {(i + k) % len(axes), int(rng.integers(0, len(axes)))}:
                call(name, b, axis=axes[j])
        call("round", b, decimals=[1, 0, -1][i % 3])
        call("trace", b, axis1=i % 3, axis2=(i + 1) % 3, offset=i % 2)

# Lanes that are copied to a buffer, and lanes that are not.
for dtype in ["f", ">f", "d", "D", "B", "h", "?", ">i"]:
    a = values(dtype, (40, 6), rng).astype(dtype)
    for name in ARGS:
        call(name, a, axis=0)
        call(name, a.T, axis=1)
        call(name, np.asfortranarray(a)[::-1], axis=0)
        call(name, a[:, ::2], axis=0, keepdims=True)

# --- dtype= ------------------------------------------------------------------------------

for dtype in "?bBhilQefdFDgG":
    a = values(dtype, 5, rng)
    for to in "?bHilefdFDg":
        for name in ["sum", "mean", "var", "cumsum", "std", "prod", "cumprod"]:
            if name in ("var", "std") and dtype in "gG":
                continue  # rounded differently with double precision
            if name in ("sum", "mean", "var") or rng.random() < 0.3:
                call(name, a, dtype=np.dtype(to))
        if rng.random() < 0.3:
            call("cumulative_sum", a, dtype=np.dtype(to), include_initial=True)
            call("trace", np.stack([a, a]), dtype=np.dtype(to))
    for name in ["any", "all"]:
        for to in "?bd":
            call(name, a, dtype=np.dtype(to), method=True)
for to in [">f8", ">i4", "V3"]:
    for name in ["sum", "mean", "var", "cumsum", "cumulative_sum"]:
        call(name, values("d", 4, rng), dtype=np.dtype(to))
    call("trace", values("d", (2, 2), rng), dtype=np.dtype(to))

# --- out= --------------------------------------------------------------------------------

for name in ALL:
    for dtype in ["f", "d", "e", "D", "i", "?"]:
        a = values(dtype, (3, 4), rng)
        for to in ["f", "d", ">f8", "e", "l", "D", "b", "?", ">i8", "I"]:
            for axis in [None, int(rng.integers(0, 2))]:
                if rng.random() < 0.6:
                    continue
                shape = reduced_shape(a.shape, axis)
                if name in CUMULATIVE:
                    shape = a.shape if axis is not None else (a.size,)
                call(name, a, axis=axis, out=output(rng, to, shape))
    a = values("d", (3, 4), rng)
    for shape in [(3,), (4,), (1, 4), (3, 4), (12,), ()]:
        call(name, a, axis=0, out=np.zeros(shape))
        call(name, a, axis=0, out=np.zeros(shape, "l"))
    out = np.zeros(4, "l")
    out.flags.writeable = False
    call(name, a, axis=0, out=out)
    if name not in CUMULATIVE:
        for shape in [(1, 4), (4,), (1, 1)]:
            call(name, a, axis=0, keepdims=True, out=np.zeros(shape, "l"))
            call(name, a, axis=0, keepdims=True, out=np.zeros(shape, "d"))
            call(name, a, keepdims=True, out=np.zeros(shape, "d"))
            call(name, a, keepdims=True, out=np.zeros(shape, "l"))
for dtype in ["f", "d", "i", "D", "?", "e"]:
    a = values(dtype, (2, 3), rng)
    for to in ["f", "d", "i", ">f4", "D", "b", "?", "e", "l"]:
        for decimals in [0, 2, -1]:
            call("round", a, decimals=decimals, out=output(rng, to, (2, 3)))
for shape in [(3,), (6,), (3, 2), (1, 2, 3), (2, 3, 1), (7,)]:
    for decimals in [0, 1, -1]:
        for dtype in "diD":
            call("round", values(dtype, (2, 3), rng), decimals=decimals, out=np.zeros(shape, dtype))

# The output is part of the input.
for dtype in ["l", "d"]:
    for name in ALL:
        for axis in [0, 1]:
            a = values(dtype, (3, 3), rng)
            call(name, a, axis=axis, out=a if name in CUMULATIVE else a[1])
            a = values(dtype, (3, 3), rng)
            call(name, a, axis=axis, out=a[::-1] if name in CUMULATIVE else a[:, 1])
    for decimals in [0, 1, -1]:
        a = values(dtype, 6, rng)
        call("round", a, decimals=decimals, out=a)
        a = values(dtype, 6, rng)
        call("round", a, decimals=decimals, out=a[::-1])
for name in ARGS:
    for a in [np.arange(9), np.arange(9)[::-1], np.arange(9).reshape(3, 3)]:
        a = a.copy()
        call(name, a, out=a[-1:].reshape(()) if a.ndim == 1 else a[1, 1:2].reshape(()))
        a = np.asfortranarray(a.reshape(3, 3))
        call(name, a, axis=0, out=a[0])
        a = np.asfortranarray(a)
        call(name, a, axis=1, out=a[:, 0])

# --- where= and initial= -----------------------------------------------------------------

for name in ["sum", "prod", "max", "min", "any", "all", "mean", "var", "std"]:
    for dtype in ["f", "d", "e", "D", "h", "?"]:
        a = values(dtype, (3, 4), rng)
        masks = [
            np.asarray(rng.integers(0, 3, (3, 4)) > 0),
            np.array([True, False, True, True]),
            np.array([[True], [False], [True]]),
            np.array(False),
            np.array(True),
        ]
        for mask in masks:
            extra = {"initial": 1} if name in ("max", "min") else {}
            call(name, a, where=mask, **extra)
            call(name, a, axis=int(rng.integers(0, 2)), where=mask, keepdims=True, **extra)
    a = values("d", (3, 4), rng)
    call(name, a, where=np.array([1.0, 0, 0, 1]))
    call(name, a, where=np.array([True, False]))
    call(name, a, where=np.ones((2, 3, 4), bool))
    call(name, a, axis=0, where=masks[0])
    call(name, a, axis=0, where=masks[0], out=np.zeros(4))
for name in ["sum", "prod", "max", "min"]:
    for dtype in ["f", "d", "e", "D", "h", "?", "B"]:
        for initial in [0, 5, 2.5, 1e300, -1, 1j, None, np.float32(3), np.int64(7), 300]:
            if rng.random() < 0.5:
                call(name, values(dtype, 4, rng), initial=initial)

# --- ddof, correction, mean --------------------------------------------------------------

for name in ["var", "std"]:
    for dtype in ["f", "d", "e", "D", "i"]:
        a = values(dtype, (3, 4), rng)
        for ddof in [0, 1, 3, 4, 12, 20, -1, 0.5, 2.5, np.float32(1.5), np.int64(2), True,
                     np.array([0, 1, 2, 3])]:
            for axis in [None, 0, 1]:
                if rng.random() < 0.6 or np.ndim(ddof) and axis == 0:
                    call(name, a, axis=axis, ddof=ddof)
        call(name, a, correction=1)
        call(name, a, axis=0, correction=0.5)
        call(name, a, axis=0, correction=3)
        call(name, a, ddof=0, correction=1)
        call(name, a, ddof=1, correction=1)
        call(name, a, axis=0, mean=np.mean(a, axis=0, keepdims=True))
        call(name, a, axis=0, mean=np.array(1.5))
        call(name, a, axis=1, mean=2.0)
        call(name, a, axis=1, mean=np.mean(a, axis=1))
        call(name, a[:1], axis=0, mean=np.mean(a[:1], axis=0, keepdims=True), ddof=1)
        for axis in [None, 0]:
            mask = np.asarray(rng.integers(0, 2, (3, 4)) > 0)
            for ddof in [0, 1, 1.5]:
                call(name, a, axis=axis, where=mask, ddof=ddof)
                call(name, a, axis=axis, where=mask, ddof=ddof, dtype=np.dtype("f"))
                call(name, a, axis=axis, where=mask, ddof=ddof, keepdims=True, out=np.zeros((1, 4) if axis == 0 else (1, 1)))

# --- no elements -------------------------------------------------------------------------

for name in ALL:
    for dtype in ["f", "d", "e", "D", "F", "i", "?", "l", "Q", "g"]:
        call(name, np.zeros(0, dtype))
        for shape, axis in [((0, 3), 0), ((0, 3), 1), ((3, 0), 0), ((3, 0), 1), ((0, 0), 0), ((2, 0, 3), None)]:
            if dtype in "fdiD":
                call(name, np.zeros(shape, dtype), axis=axis)
                if name not in CUMULATIVE:
                    call(name, np.zeros(shape, dtype), axis=axis, keepdims=True)
    for state in ["raise", "ignore"]:
        call(f"{name} {state}", np.zeros(0))
        call(f"{name} {state}", np.zeros((0, 2), "f"), axis=0)
for name in ["mean", "var", "std"]:
    for dtype in "bhilefdFDg":
        call(name, np.zeros(0), dtype=np.dtype(dtype))
        call(name, np.zeros((0, 2)), axis=0, dtype=np.dtype(dtype))
    call(name, np.zeros((0, 2)), axis=0, out=np.zeros(2, "f"))
    call(name, np.zeros((0, 2)), out=np.zeros((), "f"))
    call(name, np.zeros((0, 2)), axis=0, out=np.zeros(2, "i"))
for name in ["cumulative_sum", "cumulative_prod"]:
    call(name, np.zeros(0))
    call(name, np.zeros(0), include_initial=True)
    call(name, np.zeros((0, 3)), axis=0, include_initial=True)
    call(name, np.zeros((0, 3)), axis=1, include_initial=True)
for shape in [(0,), (0, 0), (0, 3), (3, 0), (2, 0, 2)]:
    call("round", np.zeros(shape), decimals=1)
    call("trace", np.zeros(shape))

# Conversions that warn, without elements.
for shape, axis in [((1, 0, 2), 2), ((0, 2), 1), ((3, 0, 1), 0), ((2, 2), 0)]:
    for name in ["sum", "max", "min", "prod"]:
        call(name, np.zeros(shape, "D"), axis=axis, out=np.zeros(reduced_shape(shape, axis)))

# --- axes --------------------------------------------------------------------------------

for name in ALL:
    for shape in [(), (3,), (2, 3)]:
        a = values("d", shape, rng)
        for axis in [0, 1, 2, -1, -2, -3, (), (0,), (0, 0), (0, -1), (0, 5), (1, 0)]:
            call(name, a, axis=axis)
            if name not in CUMULATIVE:
                call(name, a, axis=axis, keepdims=True)
for name in ["cumulative_sum", "cumulative_prod"]:
    for dtype in ["d", "f", "i", "?", "D"]:
        for shape in [(), (3,), (2, 3)]:
            a = values(dtype, shape, rng)
            for axis in [None, 0, 1, 2, -1, -3, (0,), (0, 1)]:
                if dtype != "d" and rng.random() < 0.5:
                    continue
                for include in [False, True]:
                    call(name, a, axis=axis, include_initial=include)
                    out = list(shape) or [1]
                    if include and isinstance(axis, int) and -len(out) <= axis < len(out):
                        out[axis] += 1
                    call(name, a, axis=axis, include_initial=include, out=output(rng, str(rng.choice(["d", "f", "l"])), out))
    call(name, values("d", 3, rng), include_initial=True, out=np.zeros(3))
    call(name, values("d", 3, rng), include_initial=True, out=np.zeros(5))

# --- rounding ----------------------------------------------------------------------------

np.seterr(over="ignore")  # half precision
halves = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 0.25, 0.35, 1.005, 2.675, 5.015, 1234.5678, -0.04, 1e16, 1e-9])
for dtype in ["e", "f", "d", "D"]:
    for decimals in [*range(-5, 12), 15, 22, 23, 38, 39, 300, 308, 309, 400, -20, -40, -308, -400, 2**31 - 1, -(2**31), -(2**31) + 1]:
        call("round", halves.astype(dtype), decimals=decimals)
for dtype in "bBhHiIlLqQ":
    for decimals in range(-20, 3, 1 if dtype in "lB" else 3):
        call("round", special(dtype), decimals=decimals)
for order in ["C", "F"]:
    for dtype in ["d", "i", "D", ">f8", ">i4"]:
        a = values(dtype, (2, 3), rng).astype(dtype, order=order)
        for decimals in [0, 1, -1]:
            call("round", a, decimals=decimals)
            call("round", a[:, ::2], decimals=decimals)
            call("round", a.T, decimals=decimals)
for state in ["raise", "ignore", "warn"]:
    call(f"round {state}", np.array([1e300, 1.0, np.nan]), decimals=10)
    call(f"round {state}", np.array([1e-300, 1.0]), decimals=-10)

# --- trace -------------------------------------------------------------------------------

for dtype in NUMBERS:
    a = values(dtype, (3, 4), rng)
    call("trace", a)
    call("trace", a, offset=1)
    call("trace", a, offset=-2)
    call("trace", a.T[::-1], offset=-1)
a = values("d", (2, 3, 4), rng)
for axis1 in range(-4, 4):
    for axis2 in range(-4, 4):
        call("trace", a, axis1=axis1, axis2=axis2, offset=int(rng.integers(-3, 4)))
for offset in [3, 4, -3, 2**62, -(2**62)]:
    call("trace", a, offset=offset)
for out in [np.zeros(4), np.zeros(4, "f"), np.zeros(4, ">f8"), np.zeros(4, "l"), np.zeros(3), np.zeros(())]:
    call("trace", a, out=out)
call("trace", a[0], out=np.zeros(()))
for shape in [(), (3,)]:
    call("trace", np.zeros(shape))

# --- dtypes without the operation --------------------------------------------------------

for dtype in ALL_DTYPES:
    if dtype.kind in "OTmMSU" or dtype in NUMBERS:
        continue
    if dtype in STRUCTURED:
        a = np.zeros((2, 2), dtype)
    else:
        a = special(dtype)[:4].reshape(2, 2)
    for name in [*REDUCTIONS, *CUMULATIVE, "round", "trace", "cumulative_sum"]:
        kwargs = {"axis": 0} if name == "cumulative_sum" else {}
        call(name, a, **kwargs)
    for name in ARGS:
        call(name, a)
        call(name, a, axis=0)
        call(name, a[:0])

g.save()
products.save()
