"""Random calls of comparisons, logical functions, extrema and clip: dtypes, shapes, layouts,
outputs that overlap the inputs, `where`, small buffers, error states, and nested dtypes.

`COMPARE_RANDOM_CASES=50000` makes a larger sweep, and `COMPARE_RANDOM_SEED` another one (do
not commit their files)."""

import operator
import os
import warnings

import golden
from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "compare_random", duplicates="skip")
CASES = int(os.environ.get("COMPARE_RANDOM_CASES", 0))
if CASES:
    golden.MAX_SIZE = 1 << 30
rng = np.random.default_rng(int(os.environ.get("COMPARE_RANDOM_SEED", 7001)))
um = np._core.umath
COMPARISONS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]
LOGICAL = ["logical_and", "logical_or", "logical_xor", "logical_not"]
EXTREMA = ["maximum", "minimum", "fmax", "fmin"]
OPERATORS = {
    "==": operator.eq, "!=": operator.ne, "<": operator.lt,
    "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}
DTYPES = "? b B h H i I l L q Q e f d F D g >i2 >u2 >i4 >u4 >i8 >u8 >f2 >f4 >f8 >c8 >c16".split()


def pick(items):
    return items[int(rng.integers(len(items)))]


def chance(p):
    return rng.random() < p


def elements(dtype, n):
    """Few different numbers, so that many are equal; numbers near the limits; any bits."""
    dt = np.dtype(dtype)
    native = dt.newbyteorder("=")
    if dt.kind == "c":
        part = {"F": "f4", "D": "f8", "G": "g"}[native.char]
        a = np.empty(n, native)
        a.real, a.imag = elements(part, n), elements(part, n)
        return a.astype(dt)
    if dt.kind == "b":
        return rng.random(n) < pick([0.02, 0.5, 0.98])
    kind = rng.integers(0, 4)
    if dt.kind == "f":
        zeros = [0.0, 0.0, -0.0, -0.0]
        if kind == 0:
            values = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4)
        elif kind == 1 and native.char != "g":
            values = np.frombuffer(rng.bytes(n * dt.itemsize), native)
            values = np.where(np.isnan(values), np.nan, values)  # no signalling NaNs
        else:
            some = [1.0, -1.0, 1.5, np.nan, np.nan, np.inf, -np.inf]
            some += [float(np.finfo(native if native.char != "g" else "d").tiny) / 4]
            values = rng.choice(zeros + (some if kind == 2 else []), n)
    else:
        info = np.iinfo(native)
        if kind == 0:
            values = np.frombuffer(rng.bytes(n * dt.itemsize), native)
        elif kind == 1:
            values = rng.integers(0, 4, n)
        else:
            near = [info.min, info.min + 1, info.max - 1, info.max, info.max // 2 + 1, 0, 1]
            values = rng.choice(np.array(near, native), n)
    with np.errstate(all="ignore"):
        return np.asarray(values).astype(dt)


def place(a):
    """The same elements with other steps, another order of axes or at an odd address."""
    if chance(0.35):
        return np.array(a, order=pick("CF"))
    perm = rng.permutation(a.ndim)
    steps = [pick([1, 1, -1, 2, -3]) for _ in a.shape]
    shape = [n * abs(s) for n, s in zip(a.shape, steps)]
    odd = int(chance(0.2) and a.dtype.itemsize > 1)
    raw = np.frombuffer(rng.bytes(int(np.prod(shape)) * a.itemsize + odd), "u1").copy()
    block = np.ndarray([shape[i] for i in perm], a.dtype, raw, odd)
    if a.dtype.kind in "bg" or not a.dtype.isnative:
        block[...] = 0
    x = block.transpose(np.argsort(perm)) if a.ndim else block
    x = x[(*(slice(None, None, s) for s in steps), ...)]
    x[...] = a
    return x


def arrange(dtype, shape):
    return place(elements(dtype, int(np.prod(shape))).reshape(shape))


def random_shape(limit=400):
    while True:
        ndim = pick([0, 1, 1, 1, 2, 2, 2, 3, 3, 4])
        shape = tuple(int(pick([0, 1, 2, 3, 3, 4, 5, 6, 7, 9, 13, 16, 18, 35, 67, 131]))
                      for _ in range(ndim))
        if np.prod(shape) <= limit and (np.prod(shape) or chance(0.2)):
            return shape


def drop_axes(shape):
    if chance(0.6):
        return shape
    shape = tuple(1 if chance(0.4) else n for n in shape)
    return shape[int(rng.integers(0, len(shape) + 1)) :] if chance(0.5) else shape


def number(dtype):
    """A Python number that means something to this dtype. No integer needs an object."""
    dt = np.dtype(dtype)
    kind = pick("iiif" if dt.kind in "iu" else "bifffc")
    if kind == "i":
        if dt.kind not in "iu":
            return pick([0, 1, -1, 2**24 + 1, 2**53 + 1, 2**63, -(2**63), 70000])
        info = np.iinfo(dt)
        edge = pick([info.min, info.max, 0, 100, -(2**63), 2**63, 2**64, 2**90, -(2**90)])
        return edge + int(rng.integers(-2, 3))
    if kind == "b":
        return chance(0.5)
    if kind == "f":
        return pick([0.0, -0.0, 1.0, 0.1, -1.5, 1e39, 65520.0, float("nan"), float("-inf")])
    return pick([0j, -0.0 + 1j, complex("nan"), 1 + 1e39j, complex(0, float("inf"))])


def with_state(f, bufsize, mode):
    def call(*args, **kwargs):
        old = np.setbufsize(bufsize)
        try:
            with np.errstate(all=mode):
                result = f(*args, **kwargs)
        finally:
            np.setbufsize(old)
        if "where" in kwargs and "out" not in kwargs:  # elements that NumPy does not set
            result = np.asarray(result)
            result[~np.broadcast_to(kwargs["where"], result.shape)] = 0
        return result

    return call


def without_mask(f):
    """`where=` for Python integers beyond the dtype of the array, where NumPy itself crashes."""

    def call(a, b, where, **kwargs):
        warnings.warn("'where' used without 'out', expect uninitialized memory in output. "
                      "If this is intentional, use out=None.", stacklevel=2)
        full = f(a, b, **kwargs)
        return np.logical_and(full, where, out=np.zeros_like(full, shape=np.broadcast_shapes(full.shape, where.shape)))

    return call


def record(op, f, *args, **kwargs):
    mutates = ("out",) if "out" in kwargs else ()
    try:
        g.case(op, f, *args, mutates=mutates, **kwargs)
        if "float128" in g.lines[-1]:  # in an error message
            g.lines.pop()
    except Unencodable as e:
        if "copy small views" not in str(e) and "longdouble" not in str(e):
            raise


def mixes_badly(dtypes, numbers=()):
    """A long double holds 64-bit integers, and there is no complex128 with that precision."""
    chars = {np.dtype(d).char for d in dtypes} | {"D" for w in numbers if type(w) is complex}
    return bool(chars & {*"gG"}) and bool(chars & {*"lLqQFDG"})


def is_beyond(w, a):
    if type(w) is not int or not isinstance(a, np.ndarray) or a.dtype.kind not in "iu":
        return False
    return not np.iinfo(a.dtype).min <= w <= np.iinfo(a.dtype).max


def one_zero(x):
    """Without negative zeros. Which zero wins in some loops with more than one axis depends on
    how many elements NumPy's iterator copies at once."""
    if type(x) is float:
        return abs(x) if x == 0 else x
    if isinstance(x, np.ndarray) and x.dtype.kind == "f":
        x[x == 0] = 0
    return x


def ufunc_case():
    name = pick(COMPARISONS * 2 + LOGICAL + EXTREMA * 2 + ["clip"] * 3)
    f = getattr(um, name)
    shape = random_shape()
    first = pick(DTYPES)
    dtypes = [first if chance(0.6) else pick(DTYPES) for _ in range(f.nin)]
    if mixes_badly(dtypes):
        return
    args = [arrange(dt, drop_axes(shape)) for dt in dtypes]
    if f.nin > 1 and chance(0.3):
        i = int(rng.integers(0, f.nin))
        other = dtypes[i - 1]
        if np.dtype(other).kind == "b" or name.startswith("logical") or name in EXTREMA + ["clip"]:
            args[i] = pick([w for w in (0, 1, 0.5, -1.0, 1j, True, 3) if type(w) is not complex or other != "g"])
        else:
            args[i] = number(other)
            if other == "g" and type(args[i]) in (complex, int):
                return
        if f.nin == 3 and chance(0.5) and i:
            args[3 - i] = pick([0, 1, 2, 1.0])
    kwargs = {}
    full = np.broadcast_shapes(*(np.shape(a) for a in args))
    if name in ("fmax", "fmin", "clip") and len(full) > 1:
        args = [one_zero(a) for a in args]
    boolean = name in COMPARISONS + LOGICAL
    if chance(0.4):
        dt = "?" if boolean and chance(0.5) else pick(dtypes + DTYPES[:16])
        same = [a for a in args if isinstance(a, np.ndarray) and a.shape == full and a.size]
        if same and chance(0.5):
            out = pick(same)
            root = out if out.base is None else out.base
            how = pick("isf")
            if how == "f" and out.ndim:
                out = np.flip(out, int(rng.integers(0, out.ndim)))
            elif how == "s" and isinstance(root, np.ndarray) and root.dtype == out.dtype:
                if root.size >= out.size:
                    out = root.reshape(-1)[root.size - out.size :].reshape(full)
        else:
            out = arrange(dt, full if chance(0.95) else shape)
        kwargs["out"] = out
    if chance(0.2):
        kwargs["where"] = arrange("?", drop_axes(shape))
    if chance(0.4):
        kwargs["casting"] = pick(["no", "equiv", "safe", "same_kind"] + ["unsafe"] * 4)
    if chance(0.3):
        kwargs["order"] = pick("CFAK")
    if chance(0.25):
        t = pick("?bBhHiIlLqQefdFD")
        if boolean:
            kwargs["signature"] = pick([(np.dtype(t),) * f.nin + (None,), (np.dtype(t),) * f.nin + (np.dtype("?"),)])
        else:
            kwargs["dtype"] = np.dtype(t)
        if mixes_badly([t, *dtypes]):
            return
    given = [a.dtype for a in (*args, kwargs.get("out")) if isinstance(a, np.ndarray)]
    if mixes_badly(given, args):
        return
    if "where" in kwargs and any(is_beyond(w, a) for w in args for a in args):
        for name_ in {"out", "order", "signature", "casting"} & kwargs.keys():
            del kwargs[name_]
        f = without_mask(f)
        args = [np.array(a, order="C") if isinstance(a, np.ndarray) else a for a in args]
        kwargs["where"] = np.array(kwargs["where"], order="C")
    bufsize, mode = pick([16, 32, 48, 8192, 8192]), pick(["warn", "warn", "raise", "ignore"])
    record(f"{name} {bufsize} {mode}", with_state(f, bufsize, mode), *args, **kwargs)


def operator_case():
    op = pick([*OPERATORS])
    shape = random_shape(60)
    first = pick(DTYPES)
    a = arrange(first, drop_axes(shape))
    if chance(0.3):
        b = number(first)
        if first in "?g" and type(b) in (complex, int):
            return
    else:
        dt = pick(DTYPES + ["S2", "U3", "V3"])
        b = arrange(dt, drop_axes(shape)) if dt[0] not in "SUV" else np.zeros(drop_axes(shape), dt)
        if mixes_badly([first, dt]):
            return
    record(op, OPERATORS[op], a, b)


def random_struct(depth=0):
    """Fields of numbers, voids, subarrays and other structures, with gaps and in any order."""
    formats = []
    for _ in range(int(rng.integers(0 if depth else 1, 4))):
        kind = rng.random()
        t = random_struct(depth + 1) if kind < 0.2 and depth < 2 else np.dtype(pick(DTYPES[:10] + ["f8", ">f4", "e", ">i2", "V3", "F"]))
        if chance(0.3):
            t = np.dtype((t, pick([(1,), (2,), (3, 2), (2, 1, 2), (0,), (2, 0)])))
        formats.append(t)
    names = [f"{'abcd'[i]}{depth}" for i in range(len(formats))]
    if chance(0.3):
        names = [((f"title {n}", n)) for n in names]
        return np.dtype([(n, t) for n, t in zip(names, formats)], align=chance(0.3))
    offsets, end = [0] * len(formats), int(rng.integers(0, 3))
    for i in rng.permutation(len(formats)):
        offsets[i], end = end, end + formats[i].itemsize + int(rng.integers(0, 3))
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": end})


def other_types(dt):
    """The same fields with other dtypes that have a common one."""
    if dt.subdtype:
        return np.dtype((other_types(dt.subdtype[0]), dt.shape))
    if dt.names is not None:
        return np.dtype([(n, other_types(dt[n])) for n in dt.names])
    if dt.kind == "V" or chance(0.5):
        return dt
    return np.dtype(pick(["f8", ">i4", "D"]))


def fill(a, share):
    """Small numbers in this share of the elements of every field."""
    if a.dtype.names is not None:
        for name in a.dtype.names:
            fill(a[name], share)
    elif a.size:
        chosen = rng.random(a.shape) < share
        if a.dtype.kind == "V":
            a[chosen] = np.void(b"\0\1\0")
        else:
            a[chosen] = 1


def struct_case():
    s = random_struct()
    t = pick([s, s, other_types(s), random_struct()])
    shape = random_shape(40)
    share = pick([0.0, 0.01, 0.1])
    x, y = np.zeros(drop_axes(shape), s), np.zeros(drop_axes(shape), t)
    if chance(0.4):
        x, y = np.asfortranarray(x), pick([np.asfortranarray, np.asarray])(y)
    if x.ndim > 1 and chance(0.3):
        x = np.zeros(x.shape[::-1], s).T
    fill(x, share)
    fill(y, share)
    op = pick(["==", "!="])
    record(op, OPERATORS[op], x, y)


def clip_case():
    shape = random_shape(60)
    first = pick(DTYPES)
    bounds = []
    used = [first]
    for _ in range(2):
        if chance(0.6):
            integer = np.dtype(first).kind in "iu"
            w = number(first)
            if not integer or type(w) is not int or chance(0.7):
                bounds.append(pick([None, w, w]))
                if type(w) in (int, complex) and first == "g":
                    return
                continue
        used.append(first if chance(0.5) else pick(DTYPES))
        bounds.append(arrange(used[-1], drop_axes(shape)))
    a = arrange(first, drop_axes(shape))
    full = np.broadcast_shapes(*(np.shape(x) for x in (a, *bounds) if x is not None))
    if len(full) > 1:
        a, *bounds = (one_zero(x) for x in (a, *bounds))
    lo, hi = bounds
    kwargs = {}
    if chance(0.3):
        kwargs["casting"] = pick(["no", "safe", "unsafe", "unsafe"])
    if chance(0.3):
        used.append(first if chance(0.5) else pick(DTYPES))
        kwargs["out"] = a if a.shape == full and chance(0.4) else arrange(used[-1], full)
    if chance(0.1):
        kwargs["dtype"] = np.dtype(pick("bHilfdD"))
        used.append(kwargs["dtype"].char)
    if chance(0.2) and "out" in kwargs:
        kwargs["where"] = arrange("?", drop_axes(shape))
    if mixes_badly(used, bounds):
        return
    if a.dtype.kind in "iu":
        lo = None if type(lo) is int and lo <= np.iinfo(a.dtype).min else lo
        hi = None if type(hi) is int and hi >= np.iinfo(a.dtype).max else hi
    if lo is None and hi is None:
        return  # `positive`
    if a.dtype.kind not in "iu" and any(type(b) is int and not -(2**63) <= b < 2**64 for b in bounds):
        return  # objects
    if chance(0.5):
        record("clip", np.clip, a, *bounds, **kwargs)
    else:
        record("clip", np.clip, a, min=bounds[0], max=bounds[1], **kwargs)


def reduction_case():
    """Vectors only: the test calls the loops itself."""
    name = pick(EXTREMA * 3 + LOGICAL[:3])
    n = int(pick([rng.integers(1, 20), rng.integers(20, 300), rng.integers(300, 1500)]))
    if CASES and chance(0.1):
        n = int(rng.integers(1500, 9000))
    dt = pick("?bBhHiIlLqQefdefdefdFDgG")
    step = pick([1, 1, 1, -1, 2, -3])
    x = elements(dt, n * abs(step))[::step]
    if name in EXTREMA and n < 300 and chance(0.4):
        record(f"accumulate {name}", getattr(um, name).accumulate, x)
    else:
        record(f"reduce {name}", getattr(um, name).reduce, x)


# Found by large sweeps: which zero wins at the end of an accumulation, the steps along axes of
# length 1, and the warnings of a call that `np.clip` repeats after an error.
for n in range(1, 13):
    x = np.zeros(n, "f4")
    x[1::2] = -0.0
    for name in EXTREMA:
        record(f"accumulate {name}", getattr(um, name).accumulate, x)
        record(f"accumulate {name}", getattr(um, name).accumulate, (-x)[::-1])
for s, shapes in [
    ("(1,)u2,i8,i4", [(1, 5), (4, 1, 5)]), (">i2,i8", [(1, 5, 3), (1, 5, 1)]),
    ("f8,(1,)i2", [(3, 5, 1), (3, 1, 1)]),
]:
    for f in (np.asarray, np.asfortranarray):
        x, y = (f(np.zeros(shape, s)) for shape in shapes)
        for op in ("==", "!="):
            record(op, OPERATORS[op], x, y)
for x in (np.ones(3, "f4"), np.ones(3, ">f2"), np.array(1.5, "f4")):
    record("clip", np.clip, x, None, 1e39 + 1e39j, out=np.zeros(x.shape, "f4"))
    record("clip", np.clip, x, 1e39, None, casting="no")

while len(g.lines) < (CASES or 900):
    pick([ufunc_case, ufunc_case, operator_case, struct_case, clip_case, reduction_case])()
g.save()
