"""Random calls on objects: operators and texts of values with random digits, sizes and types,
conversions between objects and random texts or numbers, and ufuncs on arrays of random shapes.

The calls of the topic `object_random_times`, for which the program runs once more with `--times`, have
`datetime64` and `timedelta64` among the values. `gen_object_random.py N [SEED] [--times]` records N calls
instead, to compare many more of them once."""

import datetime as dt
import math
import operator
import signal
import string
import subprocess
import sys
import warnings

import golden  # must come before numpy
from golden import *
import numpy as np

TIMES = "--times" in sys.argv
COUNT = 3000 if TIMES else 9500
numbers = [int(a) for a in sys.argv[1:] if a.isdigit()]
if numbers:
    COUNT, golden.MAX_SIZE = numbers[0], 2**30
elif not TIMES:
    subprocess.run([sys.executable, sys.argv[0], "--times"], check=True)
g = Golden("core", "object_random_times" if TIMES else "object_random", duplicates="skip")
rng = g.rng if len(numbers) < 2 else np.random.default_rng(numbers[1])
O = np.dtype("O")


def pick(*choices):
    return choices[rng.integers(len(choices))]


def chance(p):
    return rng.random() < p


# --- values ---------------------------------------------------------------------------------------


def integer():
    kind = rng.integers(6)
    if kind == 0:
        return int(rng.integers(-3, 4))
    if kind == 1:
        return int(rng.integers(-1000, 1000))
    if kind == 2:  # next to a power of two
        return pick(-1, 1) * (1 << int(rng.integers(0, 130))) + int(rng.integers(-2, 3))
    if kind == 3:  # random digits of a random length
        bits = int(rng.integers(1, 260))
        return pick(-1, 1) * int.from_bytes(rng.bytes(33), "little") >> (264 - bits)
    if kind == 4:  # halfway between two floats, or next to it
        shift = int(rng.integers(1, 1100))
        half = (int(rng.integers(2**52, 2**53)) * 2 + 1) << shift >> 1
        return pick(-1, 1) * (half + int(rng.integers(-1, 2)))
    return int(rng.integers(-(2**63), 2**63 - 1))


def real():
    kind = rng.integers(6)
    if kind == 0:
        return pick(0.0, -0.0, float("inf"), -float("inf"), float("nan"), 5e-324, 2.2250738585072014e-308,
                    1.7976931348623157e308, 1.0, -1.0, 2.0**53, 2.0**63, -(2.0**63), 2.0**64)
    if kind == 1:
        return float(rng.integers(-20, 21)) / pick(1, 2, 3, 8, 10)
    if kind == 2:
        return struct.unpack("<d", rng.bytes(8))[0]
    if kind == 3:
        return float(rng.normal())
    if kind == 4:
        return float(rng.integers(-(2**53), 2**53)) * 2.0 ** int(rng.integers(-60, 60))
    return round(float(rng.normal() * 10.0 ** rng.integers(-6, 20)), int(rng.integers(0, 8)))


CHARS = string.printable + "\0\x1c\x7f\x85\xa0\xad\u00e9\u0378\u0661\u2003\u2028\ufeff\U0001f600\U000e0001'\"\\"


def text(limit=6):
    chars = "".join(pick(*CHARS) for _ in range(rng.integers(0, limit)))
    return chars + "\udc80" if chance(0.02) else chars


def data(limit=6):
    return bytes(rng.integers(0, 256, rng.integers(0, limit), dtype="u1")) if chance(0.5) else text(limit).encode("ascii", "ignore")


def number_text():
    """Something like a number, or not quite."""
    kind = rng.integers(7)
    if kind == 0:
        s = str(integer())
    elif kind == 1:
        s = repr(real())
    elif kind == 2:
        s = repr(complex(real(), real()))
    elif kind == 3:
        s = pick("nan", "-NaN", "inf", "+Infinity", "infinit", "nan(1)", "True", "None", "0x1f", "0b1", "1e", "e1", ".", "-.5", "5.",
                 "1__0", "_1", "1_", "1_0.0_1", "- 1", "--1", "1 2", "j", "1j", "+j", "1+j", "1e5j", "(1+2j)", "( 1 )", "00012", "0_0",
                 "\u0661\u0662", "\uff11.5", "\u00b2", "1\u2003", "1\0", "\x001")
    elif kind == 4:
        s = "".join(pick(*"0123456789.eE+-_jx ") for _ in range(rng.integers(1, 7)))
    elif kind == 5:
        s = "%.*e" % (int(rng.integers(0, 25)), real())
    else:
        s = "".join(pick(*"0123456789") for _ in range(rng.integers(1, 45)))
    if chance(0.2):
        s = pick(" ", "\t\n", "\x1c", "\u2003", "+", "-") + s + pick("", " ", "\n", "\x85")
    return s


def moment():
    if chance(0.5):
        return dt.date.fromordinal(int(rng.integers(1, 3652060)))
    base = dt.datetime.min if chance(0.1) else dt.datetime(1970, 1, 1)
    return base + dt.timedelta(int(rng.integers(0, 2000000)), int(rng.integers(0, 86400)), int(rng.integers(0, 10**6)))


def duration():
    days = pick(0, 1, int(rng.integers(-400, 400)), int(rng.integers(-999999999, 10**9)))
    return dt.timedelta(days, int(rng.integers(0, 86400)), int(rng.integers(0, 10**6)))


SCALARS = "?bBhHiIlLqQefdFD"


def scalar():
    char = pick(*SCALARS)
    if chance(0.1):
        return pick(np.str_(text().rstrip("\0")), np.bytes_(data().rstrip(b"\0")), np.void(data() or b"x"))
    if TIMES and chance(0.3):
        unit = pick("D", "s", "us", "ns", "Y", "M", "h", "3s")
        value = pick(int(rng.integers(-1000, 1000)), int(rng.integers(-(2**40), 2**40)))
        return pick(np.datetime64, np.timedelta64)(value, unit)
    dtype = np.dtype(char)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        value = pick(info.min, info.max, 0, 1, 2, int(rng.integers(info.min, info.max, dtype=dtype)))
        return dtype.type(value)
    with np.errstate(all="ignore"):
        if dtype.kind == "c":
            return dtype.type(complex(real(), real()))
        return dtype.type(real() if dtype.kind == "f" else rng.integers(2))


def array():
    shape = pick((), (1,), (2,), (2,), (3,), (2, 1), (0,))
    if chance(0.25):
        return objects([value(1) for _ in range(math.prod(shape))], shape)
    dtype = np.dtype(pick(*SCALARS))
    a = np.zeros(shape, dtype)
    for i in np.ndindex(shape):
        with np.errstate(all="ignore"):
            a[i] = rng.integers(0, 9) if dtype.kind != "f" else real()
    return a


def value(depth=0, numpy=True):
    kind = rng.random()
    if kind < 0.26:
        return integer()
    if kind < 0.46:
        return real()
    if kind < 0.52:
        return complex(real(), real())
    if kind < 0.56:
        return bool(rng.integers(2))
    if kind < 0.59:
        return None
    if kind < 0.65:
        return text()
    if kind < 0.69:
        return data()
    if kind < 0.72:
        return moment()
    if kind < 0.75:
        return duration()
    if kind < 0.83 and depth < 3:
        items = [value(depth + 1, numpy) for _ in range(rng.integers(0, 4))]
        return tuple(items) if chance(0.5) else items
    if kind < 0.95 and numpy:
        return scalar()
    if kind < 0.985 and numpy and depth < 2:
        return array()
    return np.dtype(pick(*SCALARS, "S3", ">f4", "O")) if numpy else integer()


def relative(v):
    """Another value that has something in common with this one."""
    if isinstance(v, bool) or v is None or chance(0.5):
        return value()
    if isinstance(v, int):
        k = int(rng.integers(6))
        with_float = float(v) if abs(v) < 2**1000 else v
        return [v, -v, v + 1, with_float, integer(), complex(with_float) if isinstance(with_float, float) else v][k]
    if isinstance(v, float):
        return pick(v, -v, math.nextafter(v, 0), real(), int(v) if math.isfinite(v) else v, integer(), complex(v, 0))
    if isinstance(v, complex):
        return pick(v, v.real, v.conjugate(), complex(real(), real()), integer())
    if isinstance(v, str):
        return pick(v, v[:-1], v + "a", text(), integer(), np.str_(v.rstrip("\0")), v.encode("utf-8", "replace"))
    if isinstance(v, bytes):
        return pick(v, v[:-1], v + b"a", data(), np.bytes_(v.rstrip(b"\0")), int(rng.integers(-2, 4)))
    if isinstance(v, (list, tuple)):
        w = list(v)
        if w and chance(0.5):
            i = int(rng.integers(len(w)))
            w[i] = relative(w[i])
        elif chance(0.5):
            w = w[:-1]
        return type(v)(w) if chance(0.8) else pick(list, tuple)(w)
    if isinstance(v, (dt.date, dt.timedelta)):
        return pick(moment, duration, duration, lambda: integer() % 1000 - 500, lambda: float(rng.normal()), real, integer)()
    if isinstance(v, np.generic):
        return pick(scalar, scalar, real, integer, array, moment, value)()
    return pick(array, scalar, value)()


def objects(values, shape=None):
    a = np.empty(len(values), object)
    for i, v in enumerate(values):
        a[i] = v
    return a if shape is None else a.reshape(shape)


# --- what cannot be compared ------------------------------------------------------------------------


def leaves(v):
    if isinstance(v, (list, tuple)):
        return [x for item in v for x in leaves(item)]
    if isinstance(v, np.ndarray):
        return [x for item in v.ravel() for x in leaves(item)] or [v]
    return [v]


def items_of(v):
    """Like `leaves`, but arrays stay whole."""
    return [x for item in v for x in items_of(item)] if isinstance(v, (list, tuple)) else [v]


def size_of(v):
    return max([abs(int(x)) for x in leaves(v) if isinstance(x, (int, np.integer)) and not isinstance(x, np.timedelta64)] or [0])


def is_unfit(name, args):
    """Results that are too large, or depend on addresses, on the order of the tests or on errors of NumPy."""
    everything = [x for a in args for x in leaves(a)]
    if len(args) > 1 and all(isinstance(a, (list, tuple)) for a in args) and any(
            isinstance(x, np.ndarray) or x != x for a in args for x in items_of(a)):
        return True  # An array or NaN is equal to itself, but the port does not know that it is the same.
    if name in ("power", "left_shift") and len(args) > 1:
        x, y = map(size_of, args)
        if (x > 1 or name == "left_shift" and x > 0) and y > 300 and not (name == "left_shift" and y >= 2**62):
            return True
    if name in ("gcd", "lcm") and any(isinstance(x, (float, np.floating)) for x in everything):
        # Remainders of floats can take forever, and NumPy never ends with NaN.
        if any(isinstance(x, np.generic) or not math.isfinite(x) for x in everything if isinstance(x, (float, np.generic))):
            return True
    if name in ("multiply", "remainder") and any(isinstance(x, (str, bytes)) for x in everything):
        if 50 < max(map(size_of, args)) < 2**63 or name == "multiply" and any(
                isinstance(x, (np.generic, np.ndarray)) for a in args for x in [a, *leaves(a)]):
            return True
    if name == "multiply" and any(isinstance(a, (list, tuple)) for a in args) and 50 < max(map(size_of, args)) < 2**63:
        return True
    return False


class Forever(Exception):
    pass


def stop(*_):
    raise Forever


signal.signal(signal.SIGALRM, stop)
SKIPPED = ("cannot record", "longdouble", "address", "overlapping", "too large to record")


def record(name, f, *args, **kwargs):
    try:
        signal.setitimer(signal.ITIMER_REAL, 2)
        g.case(name, f, *args, **kwargs)
    except Unencodable as e:
        if not any(s in str(e) for s in SKIPPED):
            raise
    except ValueError as e:
        if "4300 digits" not in str(e):
            raise
    except Forever:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


# --- calls --------------------------------------------------------------------------------------------

UFUNCS = {u.__name__: u for u in vars(np).values() if isinstance(u, np.ufunc) and u.signature is None
          and any("O" in t for t in u.types)}
UNARY = [n for n, u in UFUNCS.items() if u.nin == 1 and "O->O" in u.types]
BINARY = [n for n, u in UFUNCS.items() if u.nin == 2 and u.nout == 1]
REDUCED = [n for n in BINARY if "OO->O" in UFUNCS[n].types]
COMPARISONS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]


def operators():
    x = value()
    if chance(0.25):
        name = pick(*UNARY)
        record(name, UFUNCS[name], objects([x]))
        return
    y = relative(x)
    if chance(0.5):
        x, y = y, x
    name = pick(*BINARY) if chance(0.6) else pick(*COMPARISONS, "add", "subtract", "multiply", "divide", "floor_divide", "remainder", "power")
    if name == "power" and size_of(y) > 300 and size_of(x) > 1:
        y = int(rng.integers(-40, 40))
    if name in ("left_shift", "right_shift") and isinstance(y, int) and chance(0.9):
        y = abs(y) % 200
    if is_unfit(name, (x, y)):
        return
    record(name, UFUNCS[name], objects([x]), objects([y]))


def divmods():
    x = pick(integer, real, duration, scalar, value)()
    y = relative(x)
    record("divmod", np.frompyfunc(divmod, 2, 2), objects([x]), objects([y]))


def conversion_to_text():
    v = value()
    has_surrogate = any(isinstance(x, str) and "\udc80" in x for x in leaves(v))
    name = pick("str", "repr", "bool", "hash")
    if name == "str" and has_surrogate:
        return
    if name == "hash":
        v = pick(integer, real, scalar, lambda: complex(real(), real()), lambda: tuple(pick(integer, real)() for _ in range(rng.integers(0, 5))),
                 duration)()
        if any(isinstance(x, (str, bytes, np.void, np.datetime64)) or x != x for x in leaves(v)):
            return
        if any(isinstance(x, np.timedelta64) and not isinstance(x.item(), datetime.timedelta) for x in leaves(v)):
            return  # Another number in each process.
        if isinstance(v, complex) and (math.isnan(v.real) or math.isnan(v.imag)):
            return
    record(name, lambda a: {"str": str, "repr": repr, "bool": bool, "hash": hash}[name](a[0]), objects([v]))


def quiet(f):
    """Python's own `repr` of some floats raises an "invalid value", which NumPy then reports."""

    def call(*args):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                f(*args)
            except Exception:
                pass
        if caught and "in remainder" in str(caught[-1].message):
            raise Unencodable("cannot record this warning")
        return f(*args)

    return call


def formats():
    flags = "".join(pick("", *"-+ #0") for _ in range(2))
    width = pick("", "", str(rng.integers(0, 14)))
    precision = pick("", "", ".", "." + str(rng.integers(0, 9)))
    kind = pick(*"dixXoeEfFgGcrsa%", *"dxgs")
    spec = pick("", "a", "%%") + "%" + flags + width + precision + kind + pick("", "", "b")
    args = value()
    if chance(0.4):
        args = (args, value()) if chance(0.3) else (args,)
        if chance(0.5):
            spec += " %s"
    if any(isinstance(x, str) and "\udc80" in x for x in leaves(args)) or holds_objects(args):  # `%b` shows addresses
        return
    record("remainder", quiet(np.remainder), objects([spec if chance(0.8) else spec.encode()]), objects([args]))


NUMBERS = [np.dtype(c) for c in "?bBhHiIqQefdFD"] + [np.dtype(c) for c in (">i2", ">u8", ">f4", ">f8", ">c16", ">e")]
TEXTS = [np.dtype(c) for c in ("S", "S1", "S4", "U", "U1", "U4", ">U3", "V", "V3")]
RECORDS = [np.dtype([("a", "i4"), ("b", "O")]), np.dtype([("a", ">f4"), ("b", "U2"), ("c", "S2")]), np.dtype([("x", "i2", (2,)), ("y", "O")]),
           np.dtype([("p", [("q", "u1"), ("r", "D")])])]


def content():
    kind = rng.random()
    if kind < 0.45:
        return number_text() if chance(0.8) else number_text().encode("utf-8", "replace")
    return value()


def any_dtype():
    return NUMBERS[rng.integers(len(NUMBERS))] if chance(0.65) else pick(*TEXTS, *RECORDS, O)


def astype(a, dtype, casting="unsafe"):
    return a.astype(dtype, casting=casting)


def setitem(a, v):
    a[0] = v[0]


def fill(a, v):
    a.fill(v[0])


def assign(a, v):
    a[...] = v[0]


def holds_objects(v):
    if isinstance(v, (list, tuple)):
        return any(map(holds_objects, v))
    return isinstance(v, np.ndarray) and (v.dtype == O or any(map(holds_objects, v.ravel())))


def casts():
    kind = rng.integers(6)
    dtype = any_dtype()
    if kind <= 2:
        n = 1 if chance(0.6) else int(rng.integers(0, 5))
        values = [content() for _ in range(n)]
        if not (dtype.kind == "V" and holds_objects(values)):  # else the bytes are addresses
            record("astype", astype, objects(values), dtype)
    elif kind == 3 and dtype.itemsize:
        name, f = pick(("setitem", setitem), ("fill", fill), ("assign", assign))
        value = content()
        if not (dtype.kind == "V" and holds_objects(value)):
            record(name, f, np.zeros(2, dtype), objects([value]), mutates=0)
    elif kind == 4:
        v = content()
        if chance(0.6):
            v = [content() if chance(0.5) else pick(v, [v], (v,), integer()) for _ in range(rng.integers(0, 4))]
        kwargs = {} if chance(0.5) else {"dtype": dtype}
        if chance(0.2):
            kwargs["ndmin"] = int(rng.integers(0, 4))
        if chance(0.2):
            kwargs["ndmax"] = int(rng.integers(0, 4))
        record("array", lambda v, **k: np.array(v[0], **k), objects([v]), **kwargs)
    else:
        dtype = pick(*NUMBERS, *RECORDS[1:2], np.dtype("S5"), np.dtype("U3"), np.dtype(">U2"), np.dtype("V4"))
        n = int(rng.integers(1, 4))
        a = np.frombuffer(rng.bytes(n * dtype.itemsize), dtype) if dtype.kind in "iufcSV" and not dtype.hasobject else np.zeros(n, dtype)
        if dtype.names:
            a = np.zeros(n, dtype)
        a = a.copy()
        record("astype", astype, a, O)
        record("tolist", lambda a: objects([a.tolist()]), a)


def shapes():
    ndim = int(rng.integers(0, 4))
    return tuple(int(n) for n in rng.integers(0 if chance(0.1) else 1, 4, ndim))


def small_objects(shape, name):
    n = math.prod(shape)
    if name in ("power", "left_shift", "right_shift"):
        return objects([int(v) for v in rng.integers(0, 3, n)], shape)
    make = pick(lambda: int(rng.integers(-9, 10)), lambda: pick(None, True, 0, 2, 1.5, -0.0), integer, lambda: text(3),
                lambda: float(rng.integers(-9, 9)) / 4, lambda: [int(rng.integers(3))], lambda: value(2))
    return objects([make() for _ in range(n)], shape)


def layout(a):
    if a.ndim and chance(0.3):
        a = a[..., ::-1]
    if chance(0.2):
        a = a.T
    if a.ndim and chance(0.2):
        b = np.full((*a.shape[:-1], 2 * a.shape[-1]), None)
        b[..., ::2] = a
        a = b[..., ::2]
    return a


def in_array(f):
    """An object without an array is not recorded: the port gives an array without dimensions."""

    def call(*args, **kwargs):
        result = f(*args, **kwargs)
        single = not isinstance(result, np.ndarray) or all(np.ndim(x) == 0 for x in args)
        if single or result.dtype.char not in "O?":
            raise Unencodable("cannot record a single element")
        return result

    return call


def whole_arrays():
    name = pick(*REDUCED)
    u = UFUNCS[name]
    shape = shapes()
    a = layout(small_objects(shape, name))
    if is_unfit(name, (a, a)) or (name in ("gcd", "lcm") and any(not isinstance(x, int) for x in leaves(a))):
        return
    method = pick("", "", "reduce", "reduce", "accumulate", "reduceat", "outer")
    if name in COMPARISONS and method not in ("", "outer"):  # which error it is depends on earlier calls
        method = ""
    if method == "":
        b = small_objects(tuple(n if chance(0.8) else 1 for n in a.shape[rng.integers(a.ndim + 1):]), name)
        if is_unfit(name, (a, b)) or name in ("gcd", "lcm") and any(not isinstance(x, int) for x in leaves(b)):
            return
        kwargs = {}
        if chance(0.3):
            kwargs["out"] = objects(["old"] * a.size, a.shape)
            if chance(0.5):
                kwargs["where"] = rng.integers(0, 3, a.shape) > 0
        record(name, in_array(u), a, b, mutates="out" if "out" in kwargs else (), **kwargs)
        return
    if method == "outer":
        b = small_objects((2,), name)
        if not is_unfit(name, (a, b)) and a.ndim < 3 and not (name in ("gcd", "lcm") and any(not isinstance(x, int) for x in leaves(b))):
            record(f"{name}.outer", in_array(u.outer), a, b)
        return
    axis = int(rng.integers(-a.ndim, a.ndim)) if a.ndim else 0
    if method == "reduceat":
        if a.ndim and a.shape[axis]:
            record(f"{name}.reduceat", u.reduceat, a, rng.integers(0, a.shape[axis], 3), axis=axis)
        return
    kwargs = {"axis": axis}
    if method == "reduce":
        if chance(0.4):
            kwargs["axis"] = pick(None, tuple(range(a.ndim)), ())
        if chance(0.3):
            kwargs["keepdims"] = True
        if chance(0.3):
            kwargs["initial"] = pick(1, 2.5, None, True)
        if chance(0.3):
            kwargs["where"] = rng.integers(0, 3, a.shape) > 0
    record(f"{name}.{method}", in_array(getattr(u, method)), a, **kwargs)


def entries():
    """Tuples store their entries in another way than objects that go to all fields."""
    values = [np.int16(24480), np.str_("12"), np.bytes_(b"777"), np.bool(1), np.complex64(3 + 1j), np.float64(1e300), np.uint64(2**63)]
    values += [np.array(-3.5), np.array(300), np.array([4]), np.void(b"abc"), np.longdouble(2.5)]
    values += [np.datetime64(5, "s"), np.timedelta64(5, "s"), np.datetime64(5, "ns"), np.datetime64("NaT", "s")][: 4 * TIMES]
    dtypes = ["u1", "i1", "i4", "u8", "f2", "D", "g", "?", "O", "S2", "U1", "V2", ">i2", ">c8", "(2,)u1", "(2,)O", "(2,)>U2"]
    for d in [*dtypes, *["M8[s]", "m8[s]", ">M8[ms]"][: 3 * TIMES]]:
        for v in values:
            record("astype", astype, objects([(v,)]), np.dtype([("p", d)]))
            record("astype", astype, objects([(v,)]), np.dtype([("p", [("q", d), ("r", "f4")])]))
            record("astype", astype, objects([v]), np.dtype([("p", d)]))


def chosen():
    """What has once been wrong."""
    dtypes = [np.dtype(c) for c in ("f4", ">f4", "i8", "S", "U", ">U", "S3", "V", "O", "i4,i4", *["M8[s]"][:TIMES])] + [np.dtype(("i1", (2,)))]
    for d in dtypes:
        for n in [0, 1, 3, -1, True, np.int8(2), 2**31, 2**64, 2.5, None, [1], "a", np.void(b"ab"), d]:
            record("multiply", np.multiply, objects([d]), objects([n]))
            record("multiply", np.multiply, objects([n]), objects([d]))
        for other in [*dtypes, None, [], "f8", "f4,f4", "nothing", "", b"i4", np.str_("i8"), np.float32(1), np.int64(2), np.void(b"ab"), 1, 2.5, (),
                      np.array([1, 2]), np.array(None)]:
            for name in COMPARISONS:
                record(name, UFUNCS[name], objects([d]), objects([other]))
                record(name, UFUNCS[name], objects([other]), objects([d]))
    record("remainder", np.remainder, objects(["a"]), objects([np.dtype("i4")]))
    inside = [np.void(b"12"), np.void(b"x1"), np.str_("12"), np.bytes_(b"12"), np.array("12"), np.array(1.5, O), np.array("5", O), np.array(" 7.5", O),
              np.array(None), np.array(objects([np.array(3)])[0]), np.array([3], O), objects([np.array([1, 2])]).reshape(()), np.array([5]),
              np.complex64(3 + 1j), np.array(3 + 1j), np.array(b"12"), np.array(np.void(b"12")), np.array(2 + 1j, O), np.array(2**70, O),
              np.array(10**400, O), np.array(np.float32(3.7), O), np.array(np.str_("1e3"), O), np.float16(np.inf), np.array(np.nan, O),
              np.void((1, 2), "i4,i4"), np.array((1, 2), "i4,i4"), np.bool(True), np.array(True), 10**400, 1.5, "a", b"a", None, [1], (b"a",)]
    for v in inside:
        for spec in ["%d", "%i", "%u", "%x", "%.2f", "%c", "%s", "a", "%g"]:
            for text in (spec, spec.encode()):
                if spec != "%s" or isinstance(text, str):
                    record("remainder", np.remainder, objects([text]), objects([v]))
        record("floor", np.floor, objects([v]))
        record("trunc", np.trunc, objects([v]))
    void, record_ = np.void(b"kA"), np.void((1, 2), "i4,i4")
    for x in [np.array([8, 4, 4]), np.array(8), np.int64(8), np.float32(1), np.array(["a"]), np.array([None]), np.array([(1, 2)], "i4,i4"), 5, b"kA", None]:
        for y in [void, record_, np.array(void)]:
            for name in COMPARISONS:
                record(name, UFUNCS[name], objects([x]), objects([y]))
                record(name, UFUNCS[name], objects([y]), objects([x]))
    for v in ["1e3", " 12", "1.5"]:
        for d in "ifO":
            record("astype", astype, objects([np.str_(v)]), np.dtype(d))
            record("astype", astype, objects([np.array(np.str_(v), O)]), np.dtype(d))
    for u in (np.gcd, np.lcm):
        for v in [np.complex64(complex(np.inf, 1.7348579e9)), np.float32(np.nan), np.array(np.float16(-np.inf)), np.array(np.inf, O)]:
            record(u.__name__, u, objects([v]), objects([0.1]))
            record(u.__name__, u, objects([np.float32(0.1)]), objects([v]))
    record("add", np.add, objects([np.array([6, 7])] * 2), objects([np.bytes_(b""), np.str_("")]))
    record("logical_xor.reduceat", np.logical_xor.reduceat, objects([None, 2, None], (1, 3)), np.array([0, 2, 1]), axis=-1)
    record("add.reduceat", np.add.reduceat, objects([None, 2, 2.5, "a"], (1, 4)), np.array([0, 2, 1]), axis=1)
    record("left_shift", np.left_shift, objects([1]), objects([10**12]))
    record("remainder", np.remainder, objects([np.str_(""), np.str_("ab")]), objects([np.array([1, 2])] * 2))
    for u in (np.subtract, np.equal, np.maximum):
        for n in range(3):
            record(u.__name__, u, objects([-9.3e18]), objects([np.zeros(n, "f2")]))
    c = np.complex128(-7 + 4.0172216996114486e-131j)
    record("multiply", np.multiply, objects([c, np.complex64(c)]), objects([c.conjugate(), np.complex64(0.1 + 0.3j)]))
    nan = float("nan")
    for x in [np.complex128(complex(2, nan)), np.complex64(complex(2, nan)), np.complex128(complex(3, nan))]:
        for y in [np.float64(2), np.complex128(2 + 1j), 2.0]:
            for name in COMPARISONS:
                record(name, UFUNCS[name], objects([x]), objects([y]))
            for name in COMPARISONS:
                record(name, UFUNCS[name], objects([y]), objects([x]))
    for x in [np.float16(-1.5), np.float16(0), np.float16(np.inf), np.float16(np.nan)]:
        for y in [0.0, -0.0, np.float16(-0.0), 0]:
            for name in ["floor_divide", "remainder", "divide"]:
                record(name, UFUNCS[name], objects([x]), objects([y]))
    for d in "ef":
        for name in ["equal", "less", "add", "divide", "maximum"]:
            record(name, UFUNCS[name], objects([np.array(np.inf, d)]), objects([4e197]))
    for x in [np.str_("a"), np.bytes_(b"a")]:
        for y in [np.str_("b"), np.complex64(1 + 2j), np.float32(1), np.int8(1), np.bool(1), 1, 2j, None, np.array("b")]:
            for name in ["floor_divide", "subtract", "divide", "power", "bitwise_and", "left_shift"]:
                record(name, UFUNCS[name], objects([x]), objects([y]))
                record(name, UFUNCS[name], objects([y]), objects([x]))
            record("divmod", np.frompyfunc(divmod, 2, 2), objects([x]), objects([y]))
            record("divmod", np.frompyfunc(divmod, 2, 2), objects([y]), objects([x]))


entries()
if not TIMES:
    chosen()
WEIGHTED = [operators] * 9 + [divmods] + [conversion_to_text] * 2 + [formats] * 2 + [casts] * 7 + [whole_arrays] * 4
while len(g.lines) < COUNT:
    pick(*WEIGHTED)()

g.save()
