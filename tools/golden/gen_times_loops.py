"""Golden cases for ufuncs on dates and durations: units, not-a-time, overflow, layouts, reductions."""

import itertools

from golden import *  # must come before numpy
import numpy as np

from legacy_resolver import forget

g = Golden("core", "times_loops", duplicates="skip")
rng = g.rng
UNITS = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"]
UNITS += ["2Y", "3M", "7D", "25s", "10us", "generic"]
NAT = -(2**63)
MAX = 2**63 - 1
UNARY = ["negative", "positive", "absolute", "sign", "isnat", "isnan", "isfinite", "isinf",
         "_ones_like"]
COMPARISONS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]
EXTREMA = ["maximum", "minimum", "fmax", "fmin"]
DIVISIONS = ["divide", "floor_divide", "remainder", "fmod", "divmod"]
BINARY = COMPARISONS + EXTREMA + ["add", "subtract", "multiply"] + DIVISIONS
FUNCTIONS = {name: getattr(np._core.umath, name) for name in [*UNARY, *BINARY, "clip"]}


def call(op, *args, **kwargs):
    if "out" in kwargs:
        kwargs["mutates"] = ("out",)
    forget(FUNCTIONS[op])  # errors depend on earlier calls
    g.case(op, FUNCTIONS[op], *args, **kwargs)


def times(kind, unit, ticks):
    return np.array(ticks, "i8").view(f"{kind}8" if unit == "generic" else f"{kind}8[{unit}]")


SMALL = [0, 1, -1, 7, -7, 12, 100, -365, NAT, 3]
OTHER = [3, -2, 5, 0, 4, NAT, -9, 12, NAT, 1]
LARGE = [MAX, MAX - 1, -MAX, NAT, 0, 1, -1, 2**62, -(2**62), 2**53 + 1]

for kind in "mM":
    for unit in UNITS:
        for op in UNARY:
            call(op, times(kind, unit, SMALL))
    for op in UNARY:
        call(op, times(kind, "s", LARGE))

# --- every pair of units ---------------------------------------------------------------

KINDS = ["mm", "Mm", "mM", "MM"]
for u, v in itertools.product(UNITS, repeat=2):
    for kinds in KINDS:
        a, b = times(kinds[0], u, SMALL), times(kinds[1], v, OTHER)
        for op in ["add", "subtract"]:
            call(op, a, b)
        op = rng.choice(COMPARISONS + EXTREMA)
        call(op, a, b)
    a, b = times("m", u, SMALL), times("m", v, OTHER)
    for op in DIVISIONS:
        call(op, a, b)

# --- limits, one by one since errors end the loop -------------------------------------------

EDGES = [MAX, -MAX, NAT, 1, -1, 0, 2**62]
for x, y in itertools.product(EDGES, repeat=2):
    for kinds in ["mm", "Mm", "MM", "mM"]:
        a, b = times(kinds[0], "s", [x]), times(kinds[1], "s", [y])
        for op in ["add", "subtract"]:
            call(op, a, b)
    a, b = times("m", "s", [x]), times("m", "s", [y])
    for op in DIVISIONS:
        call(op, a, b)
    n = np.array([y])
    for op in ["multiply", "floor_divide", "divide"]:
        call(op, a, n)
    call("multiply", n, a)
for op in COMPARISONS + EXTREMA:
    for kind in "mM":
        x, y = np.array(list(itertools.product(LARGE, repeat=2))).T
        call(op, times(kind, "s", x), times(kind, "s", y))

# An error in the middle leaves what came before.
for op, n in itertools.product(["add", "subtract", "multiply"], [3, 70]):
    for at in {0, n // 2, n - 1}:
        a = np.arange(n) % 5
        a[at] = MAX
        a = times("m", "s", a)
        b = np.full(n, -3 if op == "subtract" else 3)
        b = b if op == "multiply" else times("m", "s", b)
        call(op, a, b, out=np.zeros(n, "m8[s]"))

# --- numbers ----------------------------------------------------------------------------

FACTORS = [0.0, -0.0, 1.0, -1.5, 0.1, 2.5, 1e18, -1e19, 1e300, np.inf, -np.inf, np.nan, 5e-324, 3.0]
for unit in ["s", "25s", "Y", "generic"]:
    d = times("m", unit, [0, 1, -1, 7, -7, 10**6, MAX, -MAX, NAT, 3, 2**53 + 1])
    x, y = (v.ravel() for v in np.meshgrid(d, FACTORS))
    for op in ["multiply", "divide", "floor_divide"]:
        call(op, x, y)
        for factor in FACTORS:
            call(op, d, factor)
    call("multiply", y, x)
    for op in ["divide", "remainder", "divmod", "add"]:
        call(op, y, x)
    e = d[[0, 1, 2, 3, 4, 5, 8, 9]]
    for n in [0, 1, -1, 2, 3, -7, 10, 1000, 2**40, MAX, NAT]:
        call("floor_divide", d, n)
        call("divide", d, n)
        call("floor_divide", np.resize(d, 70), n)
    for n in [0, 1, -1, 3, -7]:
        call("multiply", e, n)
        call("multiply", n, e)
for dtype in "?bBhHiIlLqQefdFDSU":
    values = np.array([1, 2, 0, 3]).astype(dtype)
    for kind, op in itertools.product("mM", ["add", "subtract", "multiply", "divide", "floor_divide",
                                              "remainder", "equal", "less", "maximum"]):
        if op == "multiply" and dtype in "SU":
            continue  # a matter of the strings
        call(op, times(kind, "s", [5, -3, 7, NAT]), values)
        call(op, values, times(kind, "s", [5, -3, 7, NAT]))

# --- divisors: constant ones have a loop of their own -----------------------------------------

DIVISORS = [1, -1, 2, 3, -3, 7, 10, 60, 2**31, 2**32 + 1, 2**62, MAX, -MAX, NAT, 0]
values = np.concatenate([rng.integers(-1000, 1000, 40), rng.integers(NAT + 1, MAX, 28), [NAT, MAX, -MAX, 0]])
for divisor in DIVISORS:
    for op in ["floor_divide", "remainder", "divmod", "divide"]:
        call(op, times("m", "s", values), times("m", "s", [divisor])[0])
        call(op, times("m", "s", values[::3].copy()), times("m", "s", np.full(24, divisor)))
for op in DIVISIONS[1:]:
    a, b = rng.integers(-50, 50, 200), rng.integers(-9, 10, 200)
    call(op, times("m", "s", a), times("m", "s", b))

# --- clip -------------------------------------------------------------------------------------

for kind in "mM":
    x, lo, hi = np.array(list(itertools.product([5, -2, 9, NAT], [0, 7, NAT], [6, 3, NAT]))).T
    call("clip", *(times(kind, "s", v) for v in (x, lo, hi)))
    call("clip", times(kind, "s", SMALL), times(kind, "s", [2])[0], times(kind, "s", [9])[0])
    call("clip", times(kind, "s", SMALL), times(kind, "ms", [2])[0], times(kind, "m", [9])[0])
    call("clip", times(kind, "s", SMALL), times(kind, "s", [NAT])[0], times(kind, "s", [9])[0])
    call("clip", times(kind, "s", SMALL), 2, 5)

# --- signatures: integers with a dtype --------------------------------------------------------

i = np.array([3, -4, 5])
for op in ["add", "subtract", "maximum", "fmin", "less", "equal", "multiply", "floor_divide", "clip"]:
    for dtype in ["m8", "M8", "m8[s]", "M8[s]"]:
        args = [(i, i), (i, 2), (2, 3), (i, times("m", "s", [1, 2, 3])), (i, 1.5), (np.True_, i)]
        for a, b in args:
            more = (np.array([4, 4, 4]),) if op == "clip" else ()
            for casting in ["same_kind", "unsafe"]:
                call(op, a, b, *more, dtype=np.dtype(dtype), casting=casting)

# --- layouts and byte orders ------------------------------------------------------------------

for op in ["add", "subtract", "maximum", "less", "floor_divide", "isnat", "negative"]:
    base = times("m", "s", rng.integers(-99, 99, (3, 4)))
    for a in layouts(base):
        call(op, a) if op in UNARY else call(op, a, base[::-1])
for a, b in [(">m8[s]", "m8[ms]"), ("M8[s]", ">m8[m]"), (">M8[D]", ">m8[D]")]:
    x, y = np.arange(5).astype(a), np.arange(3, 8).astype(b)
    for op in ["add", "subtract", "maximum", "less"]:
        call(op, x, y)
x = times("m", "s", np.arange(12))
call("add", x[:-1], x[:-1], out=x[1:])
call("add", x[:-1], x[1:], where=np.arange(11) % 2 == 0, out=times("m", "s", np.zeros(11)))
call("subtract", x, x[::-1], out=np.zeros(12, "m8[ms]"))
call("subtract", x, x[::-1], out=np.zeros(12, "m8[m]"), casting="unsafe")

# --- reductions ------------------------------------------------------------------------------

METHODS = {"reduce": lambda u, *a, **k: u.reduce(*a, **k),
           "accumulate": lambda u, *a, **k: u.accumulate(*a, **k),
           "reduceat": lambda u, *a, **k: u.reduceat(*a, **k)}


def method(name, op, *args, **kwargs):
    forget(FUNCTIONS[op])
    g.case(f"{op}.{name}", lambda *a, **k: METHODS[name](FUNCTIONS[op], *a, **k), *args, **kwargs)


for op, kind in itertools.product(["add", "subtract", "multiply", "maximum", "minimum", "fmax", "fmin",
                                   "less", "floor_divide", "remainder"], "mM"):
    for ticks in [SMALL[:8], [NAT, 3, 4], [5, NAT], [NAT], [], [MAX, 1], [1, MAX, -5], [MAX, -MAX, 7],
                  np.arange(100)]:
        a = times(kind, "s", ticks)
        method("reduce", op, a)
        method("accumulate", op, a)
        if len(ticks) > 3:
            method("reduceat", op, a, np.array([0, 2, 1, 3]))
    a = times(kind, "h", rng.integers(-50, 50, (3, 4)))
    for axis in [0, 1, None, (0, 1)]:
        method("reduce", op, a, axis=axis, keepdims=axis == 1)
    method("reduce", op, a, initial=times(kind, "s", [7])[0])
    method("reduce", op, a, axis=0, where=a > times(kind, "h", [0])[0], initial=times(kind, "h", [1])[0])
g.save()
