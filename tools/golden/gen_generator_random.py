"""Random calls of the methods of `numpy.random.Generator`, for `rustynumpy_random::generator`.

Parameters are numbers, NumPy scalars and arrays of any dtype, shape and memory layout, `size` fits
or not, and many values are out of range. Every case ends with the next raw value of the bit
generator. `REPEAT=20` makes twenty times as many cases, for a file that should not be committed.
"""

from golden import *  # must come before numpy
import os
import numpy as np

nan, inf = float("nan"), float("inf")
BITS = ("PCG64", "MT19937", "PCG64DXSM", "Philox", "SFC64")
REPEAT = float(os.environ.get("REPEAT", 1))

g = Golden("random", "generator_random", duplicates="skip")
rng = g.rng
pick = lambda options: options[rng.integers(len(options))]
chance = lambda p: rng.random() < p


def call(method):
    def run(*args, bits, seed, half, **kwargs):
        gen = np.random.Generator(getattr(np.random, bits)(seed))
        if half:
            gen.integers(0, 2**32, dtype=np.uint32)  # leaves the other half of a word
        result = getattr(gen, method)(*args, **kwargs)
        if kwargs.get("dtype") == np.float32:
            result = np.asarray(result, np.float32)
        if method not in ("shuffle", "bytes") and not isinstance(result, np.ndarray):
            # A single element does not tell the dtype of the array that it comes from.
            chosen = method == "choice" and np.ndim(args[0]) > 0
            result = np.asarray(result, args[0].dtype if chosen else None)
        return result, np.uint64(gen.bit_generator.random_raw())

    return run


def case(method, /, *args, mutates=(), **kwargs):
    if method == "integers" and not all(np.size(a) for a in args):
        if np.prod(kwargs.get("size") or 1, dtype=int):
            return  # NumPy draws from whatever is behind the empty array.
    seed = int(rng.integers(2**63)) if chance(0.5) else int(rng.integers(100))
    g.case(method, call(method), *args, bits=str(pick(BITS)), seed=seed, half=chance(0.4),
           mutates=mutates, **kwargs)


def times(n):
    return range(max(1, round(n * REPEAT)))


# ---------------------------------------------------------------------------------------------
# shapes, layouts and values


def shape(max_ndim=3):
    dims = (1, 2, 3, 4) if chance(0.9) else (0, 1, 2)
    return tuple(int(pick(dims)) for _ in range(rng.integers(max_ndim + 1)))


def part(common):
    """A shape that can be broadcast to another one."""
    made = [1 if chance(0.3) else n for n in common[rng.integers(len(common) + 1):]]
    if made and chance(0.02):
        made[0] += 1
    return tuple(made)


def size(common):
    kind = rng.integers(10)
    if kind < 4:
        return None
    if kind < 7:
        return common if len(common) != 1 or chance(0.5) else common[0]
    if kind < 9:
        return shape(2) + common
    return shape()


def layout(a):
    """The same elements in another order or with gaps."""
    if a.dtype.hasobject or a.dtype.char in "Tg":
        return a
    kind = rng.integers(8)
    if kind == 0:
        return np.asfortranarray(a)
    if kind == 1 and a.ndim:
        made = np.zeros(a.shape[:-1] + (2 * a.shape[-1],), a.dtype)
        made[..., ::2] = a
        return made[..., ::2]
    if kind == 2 and a.ndim:
        return a[::-1].copy()[::-1]
    if kind == 3 and a.dtype.kind in "iufcMm":
        return a.astype(a.dtype.newbyteorder())
    if kind == 4 and a.dtype.itemsize > 1:
        made = np.zeros(a.nbytes + 1, np.uint8)[1:].view(a.dtype).reshape(a.shape)
        made[...] = a
        return made
    if kind == 5 and a.ndim > 1:
        return np.ascontiguousarray(a.T).T
    return a


def filled(shape, value):
    n = int(np.prod(shape, dtype=int))
    return np.array([value() for _ in range(n)], dtype=object).reshape(shape)


def parameter(shape, value, integer=False):
    """A number or an array for a distribution."""
    if shape == () and chance(0.7):
        x = value()
        if chance(0.2):
            with np.errstate(all="ignore"):
                kinds = (np.float32, np.float64) + (np.int64,) * (abs(x) < 1e15)
                return pick(kinds)(x)
        return x
    values = filled(shape, value)
    if integer:
        kinds = "l" * 8 + "ihbLHq" + "d"
    else:
        kinds = "d" * 10 + "fel"
    kind = pick(kinds)
    if shape == ():
        # NumPy tells scalars and arrays without dimensions apart, the port does not.
        fits = 0 <= values.item() < 100 or kind in "dfe"
        return np.array(values.item(), kind if fits else "d")[()]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return layout(values.astype(float).astype(kind) if not integer else values.astype(kind))
        except (OverflowError, ValueError):
            return layout(values.astype(float))


EDGES = (0.0, -0.0, 1.0, 5e-324, 1e-300, 1e-17, 1e300, inf, nan, -1.0, -5e-324, 0.5, 10.0)


def around(low, high, edges=0.04, extra=EDGES):
    """Values with a random order of magnitude, sometimes a strange one."""
    def value():
        if chance(edges):
            return float(pick(extra))
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    return value


def signed(low, high):
    value = around(low, high)
    return lambda: -value() if chance(0.5) else value()


def probability(edges=0.04):
    def value():
        if chance(edges):
            return float(pick((0.0, 1.0, -0.0, 1.0 + 2**-52, 1.0 - 2**-53, -1e-300, nan)))
        p = rng.random() if chance(0.6) else 10.0 ** rng.uniform(-12, 0)
        return float(1 - p) if chance(0.2) else float(p)

    return value


def count(top, edges=0.03):
    def value():
        if chance(edges):
            return int(pick((0, -1, 1)))
        return int(np.exp(rng.uniform(0, np.log(top))))

    return value


positive = around(1e-3, 1e4)
WIDE = around(1e-30, 1e30)
FINITE = tuple(x for x in EDGES if np.isfinite(x))

DISTRIBUTIONS = {
    "beta": (WIDE, positive),
    "exponential": (WIDE,),
    "normal": (signed(1e-3, 1e3), WIDE),
    "gamma": (positive, WIDE),
    "f": (positive, positive),
    "noncentral_f": (positive, positive, positive),
    "chisquare": (WIDE,),
    "noncentral_chisquare": (positive, around(1e-3, 1e8, extra=FINITE)),
    "standard_t": (WIDE,),
    "vonmises": (signed(1e-3, 1e3), around(1e-12, 1e9)),
    "pareto": (WIDE,),
    "weibull": (WIDE,),
    "power": (WIDE,),
    "laplace": (signed(1e-3, 1e3), WIDE),
    "gumbel": (signed(1e-3, 1e3), WIDE),
    "logistic": (signed(1e-3, 1e3), WIDE),
    "lognormal": (signed(1e-3, 1e1), positive),
    "rayleigh": (WIDE,),
    "wald": (WIDE, positive),
    "uniform": (signed(1e-3, 1e3), around(1e3, 1e308)),
    "poisson": (around(1e-5, 9.3e18, extra=FINITE),),
    "zipf": (lambda: 1 + around(1e-14, 1e4)(),),
    "geometric": (probability(),),
    "logseries": (probability(),),
    "negative_binomial": (around(1e-3, 1e10, extra=FINITE), probability()),
    "binomial": (count(2**62), probability()),
    "hypergeometric": (count(1_000_000_010), count(1_000_000_010), count(3000)),
}


def distributions():
    for method, values in DISTRIBUTIONS.items():
        integer = {"binomial": 1, "hypergeometric": 3}.get(method, 0)
        for _ in times(30):
            common = shape() if chance(0.7) else ()
            args = [parameter(part(common), v, i < integer) for i, v in enumerate(values)]
            case(method, *args, size=size(common))
    for _ in times(40):
        common = shape()
        left = filled(common, signed(1e-3, 1e3)).astype(float)
        mode = left + filled(common, around(1e-3, 1e3, extra=(0.0, 0.0, -1.0, inf))).astype(float)
        right = mode + filled(common, around(1e-3, 1e3, extra=(0.0, 0.0, -1.0))).astype(float)
        case("triangular", *map(layout, (left, mode, right)), size=size(common))
    for method in ("random", "standard_normal", "standard_exponential", "standard_gamma"):
        for _ in times(25):
            dtype = pick((np.float32, np.float64))
            common = shape()
            options = {"dtype": dtype}
            args = [parameter(part(common), WIDE)] if method == "standard_gamma" else []
            if method == "standard_exponential":
                options["method"] = str(pick(("inv", "zig")))
            out = None
            if chance(0.4):
                out = np.zeros(common, dtype)
                out = layout(out) if chance(0.6) else out
            if out is None or chance(0.3):
                options["size"] = size(common)
            if out is not None:
                case(method, *args, out=out, mutates="out", **options)
            else:
                case(method, *args, **options)


# ---------------------------------------------------------------------------------------------
# integers

KINDS = [np.dtype(c) for c in "bBhHiIlL?"]


def limits(dt):
    if dt == bool:
        return 0, 1
    return int(np.iinfo(dt).min), int(np.iinfo(dt).max)


def integers():
    for dt in KINDS:
        lowest, highest = limits(dt)
        near = [lowest + d for d in (-1, 0, 1, 2)] + [highest + d for d in (-1, 0, 1, 2)]

        def limit():
            if chance(0.25):
                return int(pick(near))
            if chance(0.3):
                return int(rng.integers(-3, 6))
            width = min(highest, int(2 ** rng.uniform(0, 64)))
            return width if lowest == 0 or chance(0.5) else -width

        def argument(values, bound):
            """A number, or an array of a dtype that holds all values."""
            if values.ndim == 0 and chance(0.6):
                x = values.item()
                return float(x) + 0.25 if chance(0.1) and abs(x) < 2**50 else x
            fits = [t for t in KINDS + [np.dtype("d")] if t != bool
                    and all((abs(v) < 2**53) if t.kind == "f" else
                            limits(t)[0] <= v <= limits(t)[1] for v in values.ravel())]
            if not fits:
                values = np.asarray(np.clip(values, lowest, highest), object)
                fits = [dt] if dt != bool else [np.dtype("l")]
            made = values.astype(pick(fits))
            if made.dtype.kind == "f" and chance(0.5):
                made = made + 0.5
            return layout(made)[()]

        for _ in times(45):
            common = shape() if chance(0.6) else ()
            a, b = filled(part(common), limit), filled(part(common), limit)
            try:
                if chance(0.93):  # mostly in the right order
                    pair = np.broadcast_arrays(a, b)
                    a, b = np.minimum(*pair), np.maximum(*pair) + 1
            except ValueError:
                pass
            a, b = np.asarray(a, object), np.asarray(b, object)
            high = argument(b, highest) if chance(0.93) else None
            low = argument(a if high is not None else b, lowest)
            case("integers", low, high, size=size(common), dtype=dt, endpoint=chance(0.4))
    # Numbers together with others that have another type.
    for low, high in (
        (0.0, 2**70), (-(2**70), 5.0), (np.int8(0), 2**64), (0, float(2**63)), (-(2.0**63), 0),
        (0.5, 2**63), (np.uint64(3), 2**65), (-(2**64), np.float32(1)), (2**64, 2**70), (0.0, 1e40),
        (-1e40, 1), (np.float16(0), 2**63 - 1), (-(2**70), -(2**69) * 1.0), (np.int64(1), 1e30),
    ):
        for dtype in (np.int64, np.uint64, np.int32, np.bool):
            for endpoint in (False, True):
                case("integers", low, high, size=None, dtype=dtype, endpoint=endpoint)


# ---------------------------------------------------------------------------------------------
# choice, and orders of elements


STRUCT = np.dtype({"names": ["a", "b"], "formats": ["i2", "f8"], "offsets": [1, 5], "itemsize": 15})


def elements(shape):
    n = int(np.prod(shape, dtype=int))
    kind = pick(("i1", "i2", "i4", "i8", "f8", "c16", "U1", "U3", "S3", "S7", "O", "m8[D]", "?", "e", "g",
                 "T", "V", "V3", "sub"))
    if kind == "V":
        a = np.zeros(n, STRUCT)
        a["a"], a["b"] = np.arange(n), np.arange(n) / 2
    elif kind == "V3":
        a = np.frombuffer(np.arange(3 * n, dtype=np.uint8).tobytes(), "V3").copy()
    elif kind == "T":
        a = np.array([f"{i} " * (i % 13) for i in range(n)], np.dtypes.StringDType())
    elif kind == "sub":
        a = np.zeros(n, [("x", "i2", (2, 2))])
        a["x"] = np.arange(4 * n).reshape(n, 2, 2)
    elif kind == "g":
        a = np.arange(n).astype("f4")
    else:
        a = np.arange(n).astype(kind)
    return layout(a.reshape(shape))


def population():
    for _ in times(130):
        size_ = size(shape(2))
        n_wanted = int(np.prod(size_ if size_ is not None else 1))
        options = {"size": size_, "replace": chance(0.4), "shuffle": chance(0.6)}
        if chance(0.5):
            n = n_wanted + int(rng.integers(-1, 6)) if chance(0.7) else int(2 ** rng.uniform(0, 62))
            a = pick((n, n, np.int64(n), np.uint64(max(n, 0))))
            a = int(a) if type(a) is np.int64 and chance(0.7) else a
        else:
            common = list(shape()) or [3]
            axis = int(rng.integers(-len(common), len(common)))
            if chance(0.03):
                axis += len(common)
            else:
                common[axis] = n_wanted + int(rng.integers(0, 4))
            a = elements(tuple(common))
            n = a.shape[axis] if -a.ndim <= axis < a.ndim else 0
            options["axis"] = axis
        if chance(0.5) and 0 <= n < 1000:
            p = rng.random(n) ** 4 * (rng.random(n) < 0.8)
            if chance(0.95) and p.sum() > 0:
                p = p / p.sum()
            options["p"] = layout(p.astype(pick("dddfe")))
        case("choice", a, **options)
    for value in (np.True_, np.False_):
        case("choice", value, size=3)
        case("choice", value, size=0, replace=False)
    for _ in times(12):
        # Both ways to get many of many.
        n = int(rng.integers(9_990, 10_020)) if chance(0.5) else int(rng.integers(10_000, 30_000))
        shuffle = chance(0.5)
        k = min(n // (50 if shuffle else 20) + int(rng.integers(-2, 3)), 600)
        case("choice", n, size=k, replace=False, shuffle=shuffle)


def orders():
    for _ in times(70):
        x = elements(shape(4))
        # Reading object arrays with a layout of their own is not what this is about.
        axis = int(rng.integers(-x.ndim, x.ndim)) if x.ndim and chance(0.95) else int(rng.integers(-5, 5))
        case("shuffle", x.copy(order="K") if chance(0.5) else x, axis=axis, mutates=0)
        if x.ndim or x.dtype.kind != "m":
            # The port takes numbers without dimensions for scalars.
            case("permutation", x if x.ndim or x.dtype.kind in "SUT" else x[()], axis=axis)
        case("permuted", x, axis=axis if chance(0.6) else None)
        if x.dtype.kind in "iufcOmSU":
            out = layout(np.zeros(x.shape, x.dtype.newbyteorder("=")))
            if x.dtype.kind == "m":
                out = np.zeros_like(x)
            if chance(0.2):
                out = np.zeros(x.shape, pick("dli"))
            case("permuted", x[...], axis=axis if chance(0.6) else None, out=out, mutates="out")
    # Parts of the same memory.
    for _ in times(8):
        a = np.arange(40)
        n = int(rng.integers(2, 30))
        case("permuted", a[:n], axis=0, out=a[5 : 5 + n], mutates=(0, "out"))
        case("permuted", a[n::-1], axis=None, out=a[: n + 1], mutates=(0, "out"))
    case("permutation", np.arange(8)[8:])
    # More than an array or the address space can hold.
    for n in (2**59, 2**62, 10**20):
        case("permutation", n)
    case("choice", 2**59, size=2**58, replace=False)
    case("choice", 2**59, size=2**58, replace=False, shuffle=False)
    case("bytes", 2**60)
    for n in (0, 1, 2, 5, 9):
        case("permutation", n)
        case("bytes", int(rng.integers(50)))


# ---------------------------------------------------------------------------------------------
# vectors


def pvals(d, dtype):
    p = rng.random(d) ** 3 * (rng.random(d) < 0.8)
    total = p.sum()
    if total > 0:
        p /= total * (1 if chance(0.8) else rng.uniform(0.9999, 1.2))
    return p.astype(dtype)


def vectors():
    for _ in times(110):
        d = int(rng.integers(1, 7))
        outer = shape(2) if chance(0.6) else ()
        dtype = pick("dddfe")
        rows = part(outer)
        p = np.array([pvals(d, dtype) for _ in range(int(np.prod(rows, dtype=int)))], dtype)
        n = parameter(part(outer), count(2**pick((3, 6, 40))), True)
        case("multinomial", n, layout(p.reshape(rows + (d,))), size=size(outer))
    for _ in times(70):
        d = int(rng.integers(0, 6))
        top = pick((3, 50, 1000, 400_000_000))
        colors = np.array([count(top)() for _ in range(d)], pick("llllid"))
        total = max(0, int(colors.sum()))
        method = str(pick(("count", "marginals")))
        if total > 10**6:
            method = "marginals"
        nsample = int(rng.integers(0, total + 2)) if chance(0.7) else min(total, int(rng.integers(0, 40)))
        case("multivariate_hypergeometric", layout(colors), nsample, size=size(shape(2)), method=method)
    for _ in times(70):
        k = int(rng.integers(0, 6))
        value = around(1e-3, 1e3, extra=(0.0, 5e-324, 1e-300, inf, nan, -1.0))
        if chance(0.6):
            value = around(1e-6, 0.12, extra=(0.0, 0.1, 5e-324, 1e-17, nan))
        alpha = filled((k,), value).astype(float)
        if chance(0.05):
            alpha = alpha.reshape(1, -1).astype(pick("dD"))
        case("dirichlet", layout(alpha), size=size(shape(2)))


distributions()
integers()
population()
orders()
vectors()
g.save()
