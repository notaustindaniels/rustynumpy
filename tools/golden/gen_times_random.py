"""Random calls with dates and durations: loops with odd layouts and outputs, reductions, conversions,
text, business days and ranges.

GOLDEN_SCALE=<n> records n times as many cases, for a single thorough run; GOLDEN_SEED changes them.
"""

import os
import resource
import warnings

import golden
from golden import *  # must come before numpy
import numpy as np

from legacy_resolver import forget
from random_views import random_view

SCALE = int(os.environ.get("GOLDEN_SCALE", "1"))
golden.MAX_SIZE *= SCALE
golden.WARN_SIZE *= SCALE
# Random ranges may have any size.
resource.setrlimit(resource.RLIMIT_AS, (2**32, resource.RLIM_INFINITY))
NAT, MAX = -(2**63), 2**63 - 1
BASES = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"]
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]
UNARY = ["negative", "positive", "absolute", "sign", "isnat", "isnan", "isfinite", "isinf"]
BINARY = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "maximum", "minimum",
          "fmax", "fmin"] + ["add", "subtract", "multiply", "divide", "floor_divide", "remainder", "divmod"] * 2
DIVISIONS = ["multiply", "divide", "floor_divide", "remainder", "divmod"]
FUNCTIONS = {name: getattr(np._core.umath, name) for name in {*UNARY, *BINARY, "clip"}}

g = Golden("core", "times_random", duplicates="skip")
rng = np.random.default_rng([int(os.environ.get("GOLDEN_SEED", "0")), 20250806])


def chance(p):
    return rng.random() < p


def pick(items):
    return items[int(rng.integers(len(items)))]


def case(op, f, *args, **kwargs):
    try:
        g.case(op, f, *args, **kwargs)
    except golden.Unencodable:
        pass


# --- values and dtypes ----------------------------------------------------------------


def tick(large=0.2):
    kind = rng.random()
    if kind < 0.1:
        return NAT
    if kind < 0.1 + large:
        if chance(0.4):
            return pick([MAX, MAX - 1, -MAX, NAT + 2, 2**62, -(2**62), 2**53 + 1, 2**32, -(2**31)])
        return int(rng.integers(-(2**62), 2**62)) >> int(rng.integers(0, 62))
    return int(rng.integers(-12, 13)) if chance(0.5) else int(rng.integers(-100_000, 100_000))


def unit(generic=True):
    if generic and chance(0.08):
        return "generic"
    count = pick([1, 1, 1, 1, 1, 2, 3, 7, 10, 25, 60, 1000, 86400, 2**31 - 1]) if chance(0.5) else 1
    return f"{count if count > 1 else ''}{pick(BASES)}"


def time_dtype(kind=None, generic=True, swapped=0.2):
    kind, u = kind or pick("mM"), unit(generic)
    return np.dtype(("<", ">")[chance(swapped)] + kind + "8" + ("" if u == "generic" else f"[{u}]"))


def fill(a, large=0.2):
    """Random ticks in every element of a view of memory of times."""
    ticks = a.view(np.dtype("i8").newbyteorder(a.dtype.byteorder))
    if ticks.size and ticks.flags.writeable:
        ticks[...] = np.array([tick(large) for _ in range(ticks.size)], "i8").reshape(ticks.shape)
    return a


def times(shape, dtype, large=0.2):
    a = np.array([tick(large) for _ in range(int(np.prod(shape, dtype=int)))], "i8").reshape(shape)
    return a.astype(np.dtype("i8").newbyteorder(dtype.byteorder)).view(dtype)


def swapped_generic(dtype):
    return dtype.kind in "mM" and not dtype.isnative and np.datetime_data(dtype)[0] == "generic"


def spread(a):
    """The same elements with another layout."""
    if chance(0.35):
        return a
    steps = [int(pick([1, 1, 2, -1, -2])) for _ in a.shape]
    order = rng.permutation(a.ndim)
    room = [n * abs(steps[i]) for i, n in enumerate(a.shape)]
    size, shift = a.dtype.itemsize, int(chance(0.2)) * 3
    memory = np.zeros(int(np.prod(room, dtype=int)) * size + shift, "u1")
    b = memory[shift:].view(a.dtype) if size else a
    if not size or not memory.size:
        return a
    b = b.reshape([room[i] for i in order]).transpose(np.argsort(order).tolist())
    b = b[(*(slice(None, None, s) for s in steps), ...)]
    b[...] = a
    return b


def shapes(n):
    """Shapes that broadcast together, most of the time."""
    full = [int(pick([0, 1, 2, 3, 3, 4, 5])) if chance(0.2) else int(rng.integers(1, 6)) for _ in range(int(rng.integers(0, 4)))]
    result = []
    for _ in range(n):
        shape = [1 if chance(0.15) else m for m in full]
        if chance(0.02) and shape:
            shape[0] += 1
        result.append(tuple(shape[int(rng.integers(0, len(shape) + 1)) if chance(0.2) else 0:]))
    return result


def number(shape):
    dtype = np.dtype(pick(["i8", "i8", "f8", "f8", "i4", "u1", "f4", "f2", "?", "u8", ">i8", ">f8", "q"]))
    if dtype.kind == "f":
        a = np.array([pick([0.0, -0.0, 0.5, -1.5, 1.0, 3.0, np.nan, np.inf, -np.inf, 1e-3, 1e10, 1e300])
                      for _ in range(int(np.prod(shape, dtype=int)))])
    else:
        a = np.array([pick([0, 1, 2, 3, -1, -3, 100, 7, 1000, NAT, MAX]) for _ in range(int(np.prod(shape, dtype=int)))], "i8")
    with np.errstate(all="ignore"):
        return a.reshape(shape).astype(dtype)


# --- loops -------------------------------------------------------------------------------


def related(dtype):
    """A unit near the one of `dtype`, so that not every call overflows."""
    if chance(0.4):
        return dtype
    base = np.datetime_data(dtype)[0]
    if base == "generic":
        return time_dtype()
    at = min(12, max(0, BASES.index(base) + int(rng.integers(-1, 2))))
    return np.dtype(f"{pick('mM') if chance(0.4) else dtype.kind}8[{pick(['', '', '2', '10'])}{BASES[at]}]")


def call_ufunc():
    unary = chance(0.15)
    clip = not unary and chance(0.1)
    name = pick(UNARY) if unary else "clip" if clip else pick(BINARY)
    n = 1 if unary else 3 if clip else 2
    *inner, outer = shapes(n + 1)
    first = time_dtype("m" if name in DIVISIONS and chance(0.93) else None)
    args, large = [], 0.2 if chance(0.3) else 0.0
    for shape in inner:
        dtype = related(first) if args else first
        if name in DIVISIONS and chance(0.93):
            dtype = np.dtype(dtype.str.replace("M", "m", 1))
        is_number = chance(0.5 if args and name in DIVISIONS[:3] else 0.05)
        args.append(spread(number(shape) if is_number else times(shape, dtype, large)))
    if name == "multiply" and chance(0.4):
        args = [args[1], number(inner[0])]
    if chance(0.5) and name not in DIVISIONS:
        args.reverse()
    kwargs = {}
    f = FUNCTIONS[name]
    # NumPy's loops forget to swap times without a unit.
    args = [a.byteswap().view(a.dtype.newbyteorder()) if swapped_generic(a.dtype) else a for a in args]
    if name != "divmod" and chance(0.35):
        try:
            shape = np.broadcast_shapes(*inner)
        except ValueError:
            shape = outer
        dtype = pick([time_dtype(), first, first, np.dtype("i8"), np.dtype("f8"), np.dtype("?")])
        out = spread(times(shape, dtype) if dtype.kind in "mM" else np.zeros(shape, dtype))
        if swapped_generic(dtype):
            return
        kwargs.update(out=out, mutates=("out",))
        if chance(0.4):
            kwargs["where"] = rng.random(outer if chance(0.1) else shape) < 0.6
        if chance(0.4):
            kwargs["casting"] = pick(CASTINGS)
    forget(f)
    if "out" in kwargs and (len({a.dtype.str[1:] for a in [*args, out]}) > 1 or not out.dtype.isnative or not out.flags.aligned):
        units = {np.datetime_data(a.dtype)[0] for a in args if a.dtype.kind in "mM"}
        if dtype.kind in "mM" and not dtype.isnative and "generic" in units:
            return
        # After an overflow NumPy copies its whole buffer, wherever the loop has ended.
        with np.errstate(all="ignore"):
            try:
                f(*args, **{k: v for k, v in kwargs.items() if k != "mutates"} | {"out": out.copy()})
            except OverflowError:
                return
            except Exception:
                pass
        forget(f)
    case(f"ufunc {name}", f, *args, **kwargs)


def call_in_place():
    """The output shares memory with an input."""
    a = times((int(rng.integers(3, 40)),), time_dtype(generic=False, swapped=0), 0.05)
    n, k = len(a), int(rng.integers(0, 3))
    name = pick([name for name in BINARY[6:] if name != "divmod"])
    b = times((n - k,), np.dtype("m8[" + np.datetime_data(a.dtype)[0] + "]"), 0) if chance(0.6) else number((n - k,))
    if chance(0.3):
        b = b[:1].copy()
    out = a[k:] if chance(0.7) else a[::-1][k:]
    f = FUNCTIONS[name]
    forget(f)
    case(f"ufunc {name}", f, a[: n - k], b, out=out, mutates=("out", 0))


METHODS = {"reduce": lambda u, *a, **k: u.reduce(*a, **k),
           "accumulate": lambda u, *a, **k: u.accumulate(*a, **k),
           "reduceat": lambda u, *a, **k: u.reduceat(*a, **k)}


def call_method():
    how, name = pick(["reduce", "reduce", "accumulate", "reduceat"]), pick(["add", "add", "subtract", "maximum", "minimum", "fmax",
                                                                             "fmin", "remainder", "floor_divide", "equal"])
    shape = tuple(int(n) for n in rng.integers(1, 6, int(rng.integers(1, 4))))
    if chance(0.05):
        shape = (0, *shape[1:])
    dtype = time_dtype("m" if chance(0.7) else "M")
    if swapped_generic(dtype):
        return
    a = spread(times(shape, dtype, 0.03))
    args, kwargs = [a], {}
    if how == "reduce":
        kwargs["axis"] = pick([0, -1, None, tuple(range(len(shape))), *range(len(shape))])
        kwargs["keepdims"] = chance(0.3)
        if chance(0.2):
            kwargs["initial"] = times((), time_dtype("m", swapped=0))[()]
            if chance(0.5):
                kwargs["where"] = rng.random(shape) < 0.5
    elif how == "reduceat":
        args.append(rng.integers(0, max(1, shape[0]), int(rng.integers(1, 6))))
    f = FUNCTIONS[name]
    forget(f)
    case(f"method {name}.{how}", lambda *a, **k: METHODS[how](f, *a, **k), *args, **kwargs)


# --- conversions ----------------------------------------------------------------------------


def text():
    """A date, often with a mistake."""
    if chance(0.08):
        return pick(["NaT", "nat", "", "nAt", " ", "NaT ", "2011-1-1", "+", "-", "2011-02-29", "T", "2011-03-04T"])
    if chance(0.15):
        return pick(["", "+", "-", " "]) + str(abs(tick(0.3))) + pick(["", "", " ", "x", ".0"])
    year = pick([2011, 2012, 1969, 1970, 1, 0, 9999, 10000, 292277, int(rng.integers(-9999, 9999))])
    s = pick(["", "", "", "", "-", "+"]) + f"{year:04d}"
    parts = int(rng.integers(0, 8))
    numbers = [int(rng.integers(1, 13)), int(rng.integers(1, 29)), int(rng.integers(0, 24)), int(rng.integers(0, 60)), int(rng.integers(0, 60))]
    if chance(0.05):
        numbers[int(rng.integers(5))] = pick([0, 13, 24, 29, 30, 31, 32, 60, 99])
    for i in range(min(parts, 5)):
        s += "--T::"[i] if not (i == 2 and chance(0.2)) else " "
        s += f"{numbers[i]:02d}"
    if parts > 5:
        s += "." + "".join(str(d) for d in rng.integers(0, 10, int(pick([0, 1, 2, 3, 6, 7, 9, 12, 15, 18, 19, 25]))))
    if parts > 3 and chance(0.2):
        s += pick(["Z", "+01:30", "-0230", "+05", "-14:00", "+25", "+0", " +01"])
    if chance(0.08):
        at = int(rng.integers(0, len(s) + 1))
        s = s[:at] + pick(list("x-+:T. 0Z\0\u00e9")) + s[at + int(rng.integers(0, 2)):]
    return s


def texts(shape):
    n = int(np.prod(shape, dtype=int))
    one = text()
    items = [one if chance(0.6) else text() for _ in range(n)]
    if chance(0.4) and all(s.isascii() for s in items):
        return np.array([s.encode() for s in items], "S" if n else "S1").reshape(shape)
    a = np.array(items, "U" if n else "U1").reshape(shape)
    return a.astype(a.dtype.newbyteorder()) if chance(0.2) else a


def call_astype():
    shape = shapes(1)[0]
    kind = rng.random()
    if kind < 0.45:
        a, dtype = times(shape, time_dtype(), 0.1 if chance(0.5) else 0), time_dtype(swapped=0.2)
        if chance(0.7):
            dtype = related(a.dtype) if a.dtype.kind == dtype.kind else np.dtype(dtype.str.replace("mM"[a.dtype.kind == "m"], a.dtype.kind, 1))
    elif kind < 0.6:
        a, dtype = texts(shape), time_dtype()
    elif kind < 0.75:
        a = times(shape, time_dtype(), 0.1)
        dtype = np.dtype(pick(["S", "U"]) if chance(0.4) else pick(["S", "U", ">U"]) + str(int(rng.integers(1, 45))))
    elif kind < 0.9:
        a, dtype = number(shape), time_dtype()
    else:
        a, dtype = times(shape, time_dtype()), np.dtype(pick(["i8", "f8", "f4", "?", "i2", ">u4", "c16", "u8"]))
    kwargs = {"casting": pick(CASTINGS)} if chance(0.3) else {}
    case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), spread(a), dtype, **kwargs)


def call_copyto():
    to, of = shapes(2)
    dst = spread(times(to, time_dtype()))
    if chance(0.3):
        dst = np.full(to, "z" * 40, pick(["S", "U"]) + str(int(rng.integers(1, 40))))
        dst = spread(dst)
    src = spread(times(of, time_dtype(dst.dtype.kind if dst.dtype.kind in "mM" else None, swapped=0.3), 0.05)
                 if chance(0.6) or dst.dtype.kind in "SU" else texts(of))
    case("copyto", lambda dst, src, casting: np.copyto(dst, src, casting=casting), dst, src, casting=pick(["same_kind", "unsafe"]), mutates=0)


def item():
    kind = rng.random()
    if kind < 0.3:
        return times((), time_dtype(swapped=0), 0.05)[()]
    if kind < 0.55:
        s = text().replace("\0", "")
        return pick([str, np.str_])(s) if chance(0.7) or not s.isascii() else pick([bytes, np.bytes_])(s.encode())
    if kind < 0.75:
        return pick([0, 5, -3, 2**62, 2**63, True])
    if kind < 0.9:
        return pick([np.int8(3), np.int64(-5), np.uint64(2**63), np.True_, np.float64(1.5), 1.5, np.uint8(7)])
    return spread(times(pick([(), (2,), (0,)]), time_dtype(), 0.05))


def items(depth=0):
    if depth and chance(0.75):
        return item()
    make = tuple if chance(0.2) else list
    if chance(0.6):
        # One kind of object, most of the time.
        kind = rng.random()
        f = (lambda: times((), dtype, 0)[()]) if kind < 0.5 else (lambda: text().replace("\0", "")) if kind < 0.8 else item
        dtype = time_dtype(swapped=0)
        return make(f() for _ in range(int(rng.integers(0, 5))))
    return make(items(depth + 1) for _ in range(int(rng.integers(0, 4))))


def call_array():
    dtype = pick([None, np.dtype("M8"), np.dtype("m8"), time_dtype(), time_dtype(), np.dtype("S"), np.dtype("U"), np.dtype("i8"), np.dtype("f8")])
    value = items() if chance(0.8) else item()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if np.array(value, dtype).dtype == "O":
                return
    except Exception as e:
        if "other than NaT with generic units" in str(e) and isinstance(value, (list, tuple)):
            # Perhaps the text of a whole list that is one level too deep.
            return
    case("array", lambda x, dtype: np.array(x, dtype), value, dtype)


# --- functions --------------------------------------------------------------------------------

ROLLS = ["raise", "nat", "forward", "following", "backward", "preceding", "modifiedfollowing", "modifiedpreceding"]


def days(shape, wide=False):
    start = tick(0.5) if wide else int(rng.integers(-40000, 40000))
    start = min(max(start, -(2**62)), 2**62)
    a = (start + rng.integers(-60, 60, shape)).astype("M8[D]")
    a = np.array(a)
    a[rng.random(shape) < 0.04] = "NaT"
    if chance(0.2):
        with np.errstate(all="ignore"):
            a = a.astype(pick([">M8[D]", "M8[W]", "M8[M]"])) if not wide else a.astype(">M8[D]")
    return a


def mask():
    kind = rng.random()
    if kind < 0.5:
        return "".join(pick("01") for _ in range(7))
    if kind < 0.6:
        return pick(["", " "]).join(pick(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]) for _ in range(int(rng.integers(1, 6))))
    values = rng.integers(0, 3, 7) - (rng.random() < 0.1)
    if kind < 0.8:
        return values.astype(pick(["?", "i1", "f4", "c8", ">i4", "u8", "m8[s]", "M8[D]"]))
    a = np.array([pick(["", "0", "1", "a", " ", "False"]) for _ in range(7)])
    return a.astype("S") if chance(0.5) else a


def calendar_or_parts(function, use_calendar):
    def run(*args, weekmask="1111100", holidays=(), **kwargs):
        if use_calendar:
            return function(*args, busdaycal=np.busdaycalendar(weekmask, holidays), **kwargs)
        return function(*args, weekmask=weekmask, holidays=holidays, **kwargs)
    return run


def call_business():
    name, calendar = pick(["busday_offset", "busday_count", "is_busday"]), chance(0.3)
    one, two, out = shapes(3)
    wide = chance(0.1)
    args = [spread(days(one, wide))]
    if name != "is_busday":
        if name == "busday_offset":
            b = rng.integers(-300, 300, two).astype(pick(["i8", "i8", "i4", ">i2", "i1"]))
        else:
            b = days(two)
        args.append(spread(b))
    kwargs = {}
    if chance(0.6):
        kwargs["weekmask"] = mask()
    if chance(0.6):
        kwargs["holidays"] = spread(days((int(rng.integers(0, 40)),)))
        if args[0].size and chance(0.7):
            base = args[0].astype("M8[D]").ravel()[0]
            if not np.isnat(base) and not wide:
                kwargs["holidays"] = spread(base + rng.integers(-60, 60, int(rng.integers(0, 40))))
    if name == "busday_offset":
        kwargs["roll"] = pick(ROLLS) if chance(0.3) else pick(ROLLS[1:])
    if chance(0.4):
        dtype = np.dtype(pick([{"busday_offset": "M8[D]", "busday_count": "i8", "is_busday": "?"}[name]] * 3 +
                              ["M8[s]", "M8[h]", ">M8[D]", "f8", ">i8", "m8[D]", "M8", "i4", "u1"]))
        shape = np.broadcast_shapes(*(a.shape for a in args)) if one == two or chance(0.8) and len({one, two}) == 1 else out
        kwargs.update(out=spread(np.zeros(shape, dtype)), mutates=("out",))
    case(f"busday {name}" + (" calendar" if calendar else ""), calendar_or_parts(getattr(np, name), calendar), *args, **kwargs)


def call_calendar():
    holidays = spread(days((int(rng.integers(0, 40)),)))

    def f(weekmask, holidays):
        c = np.busdaycalendar(weekmask, holidays)
        return c.weekmask, c.holidays

    case("busdaycalendar", f, mask(), holidays)


def call_as_string():
    a = times(shapes(1)[0], time_dtype("M", swapped=0), 0.1 if chance(0.3) else 0)
    kwargs = {}
    if chance(0.6):
        kwargs["unit"] = pick([*BASES, "auto", "auto", "auto"])
    if chance(0.3):
        kwargs["timezone"] = pick(["UTC", "naive"])
    if chance(0.4):
        kwargs["casting"] = pick(["unsafe", "unsafe", *CASTINGS])
    case("datetime_as_string", np.datetime_as_string, spread(a), **kwargs)


def limit(is_date):
    kind = rng.random()
    if kind < 0.6:
        return times((), time_dtype("M" if is_date else "m", swapped=0, generic=chance(0.2)), 0.1)[()]
    if kind < 0.75:
        return int(rng.integers(-30, 30))
    if kind < 0.85:
        return text().replace("\0", "")
    return pick([None, np.int64(3), np.uint8(9), True, 2**62, -(2**62), "7", np.array(4), 1.5])


def call_arange():
    first = chance(0.5)
    args = [limit(first), limit(first and chance(0.6)), limit(False) if chance(0.7) else None]
    if chance(0.4) and isinstance(args[0], np.generic) and args[0].dtype.kind in "mM":
        # Not too far apart.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                args[1] = args[0] + int(rng.integers(-50, 50))
            except OverflowError:
                pass
        args[2] = pick([None, 1, 2, -3, 7])
    dtype = time_dtype(swapped=0) if chance(0.3) else pick([None, None, np.dtype("M8"), np.dtype("m8")])
    if dtype is None and not any(getattr(x, "dtype", np.dtype("?")).kind in "mM" for x in args):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if np.arange(*args, dtype=dtype).size > 300:
                return
        except MemoryError:
            return
        except Exception:
            pass
    case("arange", np.arange, *args, dtype)


CALLS = [(call_ufunc, 900), (call_in_place, 200), (call_method, 350), (call_astype, 900), (call_copyto, 250), (call_array, 700),
         (call_business, 500), (call_calendar, 60), (call_as_string, 250), (call_arange, 500)]
ONLY = os.environ.get("GOLDEN_ONLY", "")
for f, count in CALLS:
    if ONLY in f.__name__:
        for _ in range(count * SCALE):
            f()

# An error in the inner loop of a call does not end the outer one, and neither does it for buffers.
for order in "CF":
    a = np.arange(24).reshape(4, 6, order=order).astype("m8[s]")
    a[1, 2] = a[2, 4] = MAX
    b = np.full((6, 4), 3).astype("m8[s]").T
    for op in ["add", "subtract"]:
        case(f"ufunc {op}", FUNCTIONS[op], a, b if op == "add" else -b, out=np.zeros((4, 12), "m8[s]")[:, ::2], mutates=("out",))

# Start values follow the rule `same_kind`, as assigned scalars do.
for name, a, initial in [("add", "m8[D]", "m8[M]"), ("maximum", "m8[us]", "m8[M]"), ("add", "m8", "m8[m]"), ("minimum", "M8[s]", "M8[ns]")]:
    a = np.arange(6).astype("i8").view(a).reshape(2, 3)
    case(f"method {name}.reduce", FUNCTIONS[name].reduce, a, axis=0, initial=np.array(7, "i8").view(initial)[()])
    case(f"method {name}.reduce", FUNCTIONS[name].reduce, a, axis=0, initial=np.array(7, "i8").view(initial))
# What is written before an error: the strides of the target decide about the order.
for target in [np.s_[::-1], np.s_[:, ::-1], np.s_[::-1, ::-1]]:
    text = np.array([["1", "2", "3"], ["4", "x", "6"], ["7", "y", "9"]])
    for order in "CF":
        case("copyto", np.copyto, np.zeros((3, 3), "m8[s]", order=order)[target], text, casting="unsafe", mutates=(0,))
# Loops without a unit write to every unit as it is. Conversions the other way fail, if there is one.
a, unit = np.arange(1, 5).astype("i8"), np.zeros(4, "m8[Y]")
for where in [True, np.array([True, False, True, True])]:
    for shape in [(4,), (2, 2)]:
        for x, y in [(a.view("m8"), unit), (a.view("m8[ms]"), unit.astype("i8").view("m8"))]:
            case("ufunc add", FUNCTIONS["add"], x.reshape(shape), x.reshape(shape), out=y.copy().reshape(shape),
                 where=np.broadcast_to(where, 4).reshape(shape).copy(), casting="unsafe", mutates=("out",))
            case("ufunc maximum", FUNCTIONS["maximum"], x.reshape(shape), x.reshape(shape), out=y.copy().reshape(shape),
                 casting="unsafe", mutates=("out",))
# Zeros as divisors only raise an error if the inner loop has a single one.
for shape in [(4, 3), (3, 4), (2, 2, 300)]:
    a = np.arange(1, np.prod(shape) + 1).reshape(shape).astype("m8[W]")
    q = (np.arange(shape[-2]) % 2).reshape(-1, 1)
    for name in ["divide", "floor_divide"]:
        case(f"ufunc {name}", FUNCTIONS[name], a, q)
        case(f"ufunc {name}", FUNCTIONS[name], a, q[1:2])
# Overflows in a block that goes through a buffer.
for n in [4, 300]:
    memory = np.zeros(8 * n + 1, "u1")
    ticks = np.arange(n)
    ticks[-2] = MAX
    a = memory[1:].view(">m8[s]")
    a[...] = ticks.view("m8[s]")
    for source in [a, a.copy(), a.astype("m8[s]")]:
        for to in ["m8[ms]", ">m8[ms]"]:
            case("copyto", np.copyto, np.ones(n, to), source, casting="same_kind", mutates=(0,))
# Mistakes are looked for in the order of the memory.
text = np.array([[["2011-01", "2011-01-32", "x"], ["y", "2011", "z"]]])
for a in [text, text[..., ::-1].copy()[..., ::-1], text.transpose(2, 1, 0)[::-1].copy()[::-1].transpose(2, 1, 0)]:
    for b in [a, a.astype(">U12"), a.astype("S")]:
        case("astype", lambda a, dtype: a.astype(dtype), b, np.dtype("M8"))
# Units too far apart for each other make an array of objects, if anything.
far = [np.timedelta64(1, "1000000000W"), np.timedelta64(1, "as")]
case("array", lambda x, dtype: np.array(x, dtype), [far, 3], None)
g.save()
