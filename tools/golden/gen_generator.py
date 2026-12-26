"""Golden cases for `rustynumpy_random::generator`: methods of `numpy.random.Generator`.

`generator` has small calls of all methods: every form of `size`, broadcast parameters, dtypes,
`out`, and errors. `generator_objects` has those with arrays of objects as limits of `integers`
or as `out` of `permuted`.
`generator_streams` has long streams from all bit generators: the first values
and a hash of all of them. Every record ends with the next raw value of the bit generator, which
shows how many bits the method has used.
"""

from golden import *  # must come before numpy
import golden
from golden import raw
import numpy as np

nan, inf = float("nan"), float("inf")
BITS = ("PCG64", "MT19937", "PCG64DXSM", "Philox", "SFC64")


def make(bits, seed, half):
    rng = np.random.Generator(getattr(np.random, bits)(seed))
    if half:
        rng.integers(0, 2**32, dtype=np.uint32)  # leaves the other half of a word
    return rng


def fixed(x):
    """What draws `float32` or integers returns Python numbers for single ones."""
    return x if isinstance(x, np.ndarray) else np.asarray(x)


def call(method, dtype=None):
    def run(*args, bits, seed, half=False, **kwargs):
        rng = make(bits, seed, half)
        result = getattr(rng, method)(*args, **kwargs)
        if method in ("shuffle", "bytes"):
            return result, np.uint64(rng.bit_generator.random_raw())
        if kwargs.get("dtype") is not None and np.dtype(kwargs["dtype"]) == np.float32:
            result = np.asarray(result, np.float32)
        return fixed(result), np.uint64(rng.bit_generator.random_raw())

    return run


g = Golden("random", "generator", duplicates="skip")
objects = Golden("random", "generator_objects", duplicates="skip")
count = 0


def case(method, /, *args, mutates=(), **kwargs):
    global count
    count += 1
    bits, half = BITS[count % 5], count % 3 == 0
    # Limits of any size, whose comparisons need operations of objects.
    any_size = method == "integers" and any(getattr(a, "dtype", None) == object for a in args)
    (objects if any_size else g).case(
        method, call(method), *args, bits=bits, seed=count, half=half, mutates=mutates, **kwargs
    )


SIZES = (None, 4, (2, 3), (), 0, (0, 3), (2, 1, 2))
F, I = np.float64, np.int64


def distributions():
    # Valid parameters, and for each parameter wrong ones.
    positive, not_negative = (0.0, -1.0, -0.0), (-1.0, -0.0)
    bad_scale = (-0.5, -0.0)
    table = {
        "beta": (([0.1, 0.2], [1.5, 1.2], [2.0, 0.3]), (positive, positive)),
        "exponential": (([1.12], [0.0], [1e300]), (not_negative,)),
        "normal": (([-0.12, 2.0], [3.0, 0.0], [nan, 1.0]), ((), bad_scale)),
        "gamma": (([5.0, 3.0], [0.3, 2.0], [0.0, 1.0], [1.0, 0.0]), (not_negative, not_negative)),
        "f": (([12.0, 77.0], [0.5, 1.0]), (positive, positive)),
        "noncentral_f": (
            ([5.0, 2.0, 1.0], [0.5, 20.0, 0.0], [5.0, 2.0, nan]),
            (positive, positive, not_negative),
        ),
        "chisquare": (([50.0], [0.5]), (positive,)),
        "noncentral_chisquare": (([5.0, 5.0], [0.5, 0.2], [5.0, 0.0]), (positive, not_negative)),
        "standard_t": (([10.0], [0.5]), (positive,)),
        "vonmises": (([1.23, 1.54], [0.0, 0.0], [2.0, 1e7], [0.0, 1e-9]), ((), not_negative)),
        "pareto": (([0.123456789], [3.0]), (positive,)),
        "weibull": (([1.23], [0.0]), (not_negative,)),
        "power": (([0.123456789], [7.0]), (positive,)),
        "laplace": (([0.123456789, 2.0], [0.0, 0.0]), ((), bad_scale)),
        "gumbel": (([0.123456789, 2.0], [0.0, 0.0]), ((), bad_scale)),
        "logistic": (([0.123456789, 2.0], [0.0, 0.0]), ((), bad_scale)),
        "lognormal": (([0.123456789, 2.0], [0.0, 0.0]), ((), bad_scale)),
        "rayleigh": (([10.0], [0.0]), (not_negative,)),
        "wald": (([1.23, 1.54], [3.0, 0.1]), (positive, positive)),
        "triangular": (([5.12, 10.23, 20.34], [0.0, 0.0, 1.0]), ((), (6.5,), (5.0,))),
        "uniform": (([1.23, 10.54], [2.0, 2.0], [-inf, 1.0], [0.0, nan], [2.0, 1.0]), ((), ())),
        "poisson": (([0.123456789], [12.0], [0.0], [1e10]), ((-1.0, nan, 1e19, inf),)),
        "zipf": (([1.23], [5.0]), ((1.0, 0.5, nan),)),
        "geometric": (([0.123456789], [1.0], [0.9]), ((0.0, 1.1, nan, -1.0),)),
        "logseries": (([0.923456789], [0.0], [0.3]), ((1.0, -0.1, nan),)),
        "negative_binomial": (
            ([100, 0.12345], [0.3, 1.0], [5.5, 0.5]),
            ((0.0, -1.0, nan, 1e18), (0.0, 1.1, nan, -0.1, 1e-300)),
        ),
        "binomial": (([100, 0.123456], [0, 0.5], [40, 0.9], [7, 0.0]), ((-1,), (-1.0, 1.5, nan))),
        "hypergeometric": (
            ([10, 10, 14], [15, 15, 26], [0, 3, 2], [5, 0, 3], [10**8, 10**8, 1000]),
            ((-1, 10**9), (-1, 10**9), (-1, 1000)),
        ),
    }
    for method, (valid, wrong) in table.items():
        integers = method in ("hypergeometric",)
        for params in valid:
            for size in SIZES if params is valid[0] else (None, 3):
                case(method, *params, size=size)
        first = list(valid[0])
        for i, values in enumerate(wrong):
            for value in values:
                params = first.copy()
                params[i] = value
                case(method, *params, size=None)
                case(method, *params, size=2)
                params[i] = np.array([first[i], value])
                case(method, *params, size=None)
        dtypes = [None] * len(first)
        if method == "binomial":
            dtypes[0] = I
        if integers:
            dtypes = [I] * 3
        n = len(first)
        for i in range(n):
            # One array and numbers; also with a size.
            params = first.copy()
            params[i] = np.array([first[i]] * 3, dtypes[i])
            case(method, *params, size=None)
            case(method, *params, size=(2, 3))
            case(method, *params, size=(3, 1))
            case(method, *params, size=2)
            case(method, *params, size=(1,))
            params[i] = np.array([[first[i]]], dtypes[i])
            case(method, *params, size=None)
            case(method, *params, size=1)
            params[i] = np.empty((0, 2), dtypes[i])
            case(method, *params, size=None)
        if n > 1:
            shapes = ((2, 1), (1, 3), (3,))
            params = [np.full(s, x, d) for s, x, d in zip(shapes, first, dtypes)]
            case(method, *params, size=None)
            case(method, *params, size=(4, 2, 3))
            params[0] = np.full((4,), first[0], dtypes[0])
            params[1] = np.full((3,), first[1], dtypes[1])
            case(method, *params, size=None)
            case(method, *params, size=(3, 4))
        # Other dtypes, layouts and byte orders.
        a = np.array(first[0], dtypes[0])
        for dtype in ("f4", "i4", "u1", "?", "c16", "O", "f2", ">f8", ">i8", "u8", "U3", "M8[s]"):
            params = [np.array([x, x], dtypes[i]) for i, x in enumerate(first)]
            try:
                params[0] = np.array([5, 5]).astype(dtype)
            except (TypeError, ValueError):
                continue
            case(method, *params, size=None)
        params = [np.array([[x, x], [x, x]], dtypes[i], order="F") for i, x in enumerate(first)]
        case(method, *params, size=None)
        params[-1] = np.repeat(params[-1], 3, axis=1)[::-1, ::3]
        case(method, *params, size=(2, 2))

    # Different values in each element.
    case("normal", np.arange(6.0).reshape(2, 3), np.array([0.0, 1.0, 100.0]), size=None)
    case("binomial", np.array([0, 5, 100]), np.array([[0.1], [0.9], [0.5]]), size=(2, 3, 3))
    case("poisson", np.array([0.0, 1.0, 20.0, 1e15]), size=(3, 4))
    case("hypergeometric", np.array([5, 50]), np.array([[7], [70]]), 6, size=None)
    case("hypergeometric", np.array([5, 50]), np.array([[7], [70]]), 13, size=None)
    case("hypergeometric", np.array([5, 10**9]), 5, 3, size=None)
    case("uniform", np.array([0.0, 1.0]), np.array([1.0, 0.0]), size=None)
    case("uniform", np.array([0.0, 1.0]), np.array([1.0, inf]), size=None)
    case("uniform", -1.7e308, 1.7e308, size=None)
    case("uniform", np.array([-1.7e308]), 1.7e308, size=None)
    case("triangular", np.array([0.0, 3.0]), 2.0, 5.0, size=None)
    case("triangular", 0.0, np.array([1.0, 6.0]), 5.0, size=None)
    case("triangular", np.array([0.0, 5.0]), 5.0, 5.0, size=None)
    case("negative_binomial", np.array([1.0, 1e18]), 0.5, size=None)
    case("negative_binomial", np.array([1.0, 1e18]), 1e-3, size=None)
    case("binomial", 2**63, 0.5, size=None)
    case("binomial", 1.7, 0.5, size=None)
    case("binomial", nan, 0.5, size=None)
    case("binomial", inf, 0.5, size=None)
    case("binomial", np.uint64(2**63), 0.5, size=None)
    case("binomial", np.float32(3.5), 0.5, size=2)
    case("binomial", 3, 10**400, size=None)
    case("binomial", 1j, 0.5, size=None)
    case("binomial", 3, 1j, size=None)
    case("normal", 10**400, 1.0, size=None)
    case("normal", np.array([1.5, 2.0]), 1j, size=None)
    for size in SIZES:
        case("standard_cauchy", size=size)
    # Extreme parameters, most of them from NumPy's regression tests.
    for method, *params in (
        ("geometric", 1e-30),
        ("zipf", 10000.0),
        ("zipf", 1 + 1e-13),
        ("logseries", 1e-20),
        ("logseries", 1 - 2.0**-53),
        ("beta", 1e-49, 1e-40),
        ("beta", 1e-320, 1e-315),
        ("beta", 1e-3, 1e300),
        ("vonmises", 10.0, 1e-300),
        ("vonmises", -100.0, 1e300),
        ("gamma", 1e-300, 1e300),
        ("wald", 1e300, 1e-300),
        ("power", 1e-300),
        ("weibull", 1e-300),
        ("pareto", 1e-300),
        ("standard_t", 1e300),
        ("noncentral_chisquare", 1.0, 1e300),
        ("negative_binomial", 1e-300, 0.5),
        ("binomial", 2**63 - 1, 0.5),
        ("binomial", 2**62, 1e-19),
        ("hypergeometric", 999999999, 999999999, 1999999998),
        ("hypergeometric", 999999999, 1, 10),
    ):
        case(method, *params, size=None)
        case(method, *params, size=8)


def fills():
    for method in ("random", "standard_normal", "standard_exponential", "standard_gamma"):
        first = (2.5,) if method == "standard_gamma" else ()
        for dtype in (None, np.float32, np.float64, np.dtype(">f8"), np.dtype("i4"), np.dtype("O")):
            for size in SIZES:
                case(method, *first, size=size, dtype=dtype)
        for dtype in (np.float32, np.float64):
            for shape in ((3,), (2, 3), (), (0,), (1, 1)):
                case(method, *first, dtype=dtype, out=np.zeros(shape, dtype), mutates="out")
            good = np.zeros((2, 3), dtype)
            case(method, *first, dtype=dtype, size=(2, 3), out=good, mutates="out")
            case(method, *first, dtype=dtype, size=(3, 2), out=good)
            case(method, *first, dtype=dtype, size=6, out=good)
            case(method, *first, dtype=dtype, size=(3,), out=np.zeros((1, 3), dtype))
            case(method, *first, dtype=dtype, out=np.zeros((3, 2), dtype, order="F"), mutates="out")
            case(method, *first, dtype=dtype, out=np.zeros((3, 4), dtype)[:, ::2])
            locked = np.zeros(3, dtype)
            locked.flags.writeable = False
            case(method, *first, dtype=dtype, out=locked)
            case(method, *first, dtype=dtype, out=np.zeros(3, np.dtype(dtype).newbyteorder()))
            other = np.float64 if dtype == np.float32 else np.float32
            case(method, *first, dtype=dtype, out=np.zeros(3, other))
            case(method, *first, dtype=dtype, out=np.zeros(3, np.int32))
        if method == "standard_exponential":
            for dtype in (np.float32, np.float64):
                for size in (None, 4, (2, 3), 0):
                    for way in ("inv", "zig"):
                        case(method, size=size, dtype=dtype, method=way)
    for dtype in (np.float32, np.float64):
        for shape in (0.0, 0.3, 1.0, -1.0, -0.0, nan):
            case("standard_gamma", shape, size=None, dtype=dtype)
            case("standard_gamma", np.array([shape, 2.0]), size=None, dtype=dtype)
        shapes = np.array([[0.5], [3.0], [1.0]])
        case("standard_gamma", shapes, size=None, dtype=dtype)
        case("standard_gamma", shapes, size=(3, 2), dtype=dtype)
        case("standard_gamma", shapes, size=(3, 1), dtype=dtype)
        case("standard_gamma", shapes, size=3, dtype=dtype)
        case("standard_gamma", shapes, dtype=dtype, out=np.zeros((3, 2), dtype), mutates="out")
        case("standard_gamma", shapes, dtype=dtype, out=np.zeros((3,), dtype))
        case("standard_gamma", shapes[::2], dtype=dtype, size=None)
        case("standard_gamma", np.array([1, 2]), dtype=dtype, size=None)
        case("standard_gamma", np.array([1, 2j]), dtype=dtype, size=None)
    # The shape and the result can be the same array.
    a = np.array([1.0, 2.0, 3.0])
    case("standard_gamma", a, dtype=np.float64, out=a, mutates=(0, "out"))


def integers():
    kinds = [np.dtype(c) for c in "bBhHiIlL?"]
    for dt in kinds:
        low, high = (0, 1) if dt == bool else (np.iinfo(dt).min, np.iinfo(dt).max)
        low, high = int(low), int(high)
        kw = {"dtype": dt}
        for endpoint in (False, True):
            kw["endpoint"] = endpoint
            top = high + (not endpoint)
            for size in SIZES:
                case("integers", low, top, size=size, **kw)
            for a, b in ((0, min(high, 10)), (0, 1), (high, top), (low, low + 1), (0, top)):
                case("integers", a, b, size=9, **kw)
                case("integers", a, b, size=None, **kw)
            for a, b in ((low - 1, 1), (low, top + 1), (1, 0), (0, 0), (0, -1), (1, 1), (5, 2)):
                case("integers", a, b, size=None, **kw)
                case("integers", np.array([a]), b, size=None, **kw)
                case("integers", a, np.array([b, b]), size=2, **kw)
            case("integers", low, 2**70, size=None, **kw)
            case("integers", -(2**70), high, size=None, **kw)
            # Arrays of limits.
            case("integers", np.zeros(3, dt), high, size=None, **kw)
            case("integers", np.zeros(3, dt), high, size=(2, 3), **kw)
            case("integers", np.zeros(3, dt), high, size=(3, 2), **kw)
            case("integers", np.zeros(3, dt), high, size=(1,), **kw)
            case("integers", 0, np.array([[1], [high]], dt), size=None, **kw)
            case("integers", np.array([low, 0]), np.array([[1], [high]], dt), size=(4, 2, 2), **kw)
            case("integers", np.array([low, 0], "O"), np.array([[1], [top]], "O"), size=None, **kw)
            case("integers", np.array([0, 1], "O"), np.array([1, 2**80], "O"), size=None, **kw)
            case("integers", np.array([-(2**80), 1], "O"), np.array([1, 2]), size=None, **kw)
            case("integers", np.array([0.0, 0.7]), np.array([1.9, 1.2]), size=None, **kw)
            case("integers", np.array([0.0, nan]), 1, size=None, **kw)
            case("integers", 0, np.array([1.0, inf]), size=None, **kw)
            case("integers", np.empty(0, dt), 1, size=None, **kw)
            case("integers", np.zeros((2, 1)), np.ones((3, 1)), size=None, **kw)
            case("integers", 0, np.array([[1, 1], [1, 1], [1, 1]], ">i8"), size=None, **kw)
        case("integers", 0, None, size=None, dtype=dt)
        case("integers", 1, None, size=3, dtype=dt)
        case("integers", 1, None, size=3, dtype=dt, endpoint=True)
    # Limits in Fortran order get mixed up if they have to be converted.
    low = np.asfortranarray(np.arange(6.0).reshape(2, 3))
    case("integers", low, np.asfortranarray(low + 2), size=None)
    case("integers", low, np.array(low + 2), size=(3, 2, 3))
    case("integers", low.astype("O"), 100, size=None)
    for a, b in ((0.5, 5.5), (nan, 5), (0, nan), (0, inf), (-inf, 0), (1j, 5), (np.float32(1.5), 3)):
        case("integers", a, b, size=None)
        case("integers", a, b, size=2, dtype=np.int8)
    case("integers", np.uint64(2**64 - 5), np.uint64(2**64 - 1), size=5, dtype=np.uint64)
    case("integers", np.int8(-3), np.int8(3), size=5)
    for dt in (np.float64, np.dtype(">i4"), np.dtype("O"), np.dtype("S3"), np.complex64):
        case("integers", 0, 5, size=None, dtype=dt)
        case("integers", 0, 5, size=0, dtype=dt)
    # Every width of the masks, and both ways to reject numbers.
    for shift in range(1, 64, 5):
        for more in (0, 1):
            case("integers", 0, 2**shift + more, size=6)


def choice():
    for size in SIZES:
        case("choice", 5, size=size)
        case("choice", 5, size=size, p=np.array([0.1, 0, 0.3, 0.6, 0]))
        case("choice", np.array([10, 20, 30]), size=size)
        case("choice", np.arange(12).reshape(3, 4), size=size)
        case("choice", np.arange(12).reshape(3, 4), size=size, axis=1)
        case("choice", np.arange(12).reshape(3, 4), size=size, axis=-2, p=np.array([0.5, 0.5, 0]))
        case("choice", 12, size=size, replace=False)
        case("choice", 12, size=size, replace=False, shuffle=False)
        case("choice", np.arange(24.0).reshape(2, 12), size=size, replace=False, axis=1)
        case("choice", 12, size=size, replace=False, p=np.full(12, 1 / 12))
        case("choice", 0, size=size)
        case("choice", -1, size=size)
        case("choice", -1, size=size, replace=False)
        case("choice", np.zeros((0, 3)), size=size)
        case("choice", np.zeros((0, 3)), size=size, axis=1)
        case("choice", 2**70, size=size)
        case("choice", 2**70, size=size, replace=False)
    # A shuffle of the end, or Floyd's method.
    for n, k in ((10001, 201), (10001, 200), (10000, 9000), (20000, 401), (20000, 400), (3, 3)):
        for shuffle in (True, False):
            case("choice", n, size=k if k < 1000 else 0, replace=False, shuffle=shuffle)
    case("choice", 10**12, size=20, replace=False)
    case("choice", 10**12, size=20)
    ps = {
        "dimensions": np.array([[0.5, 0.5, 0.0]]),
        "size": np.array([0.5, 0.5]),
        "sum": np.array([0.4, 0.5, 0.0]),
        "negative": np.array([1.5, -0.5, 0.0]),
        "nan": np.array([nan, 1.0, 0.0]),
        "zero": np.array([0.0, 0.0, 1.0]),
        "single": np.array([0.1, 0.2, 0.7], np.float32),
        "wrong single": np.array([0.1, 0.201, 0.7], np.float32),
        "half": np.array([0.1, 0.2, 0.7], np.float16),
        "wrong half": np.array([0.1, 0.24, 0.7], np.float16),
        "wrong double": np.array([0.1, 0.2, 0.7 + 1e-7]),
        "integers": np.array([0, 1, 0]),
        "complex": np.array([0, 1j, 0]),
        "empty": np.array([]),
    }
    for p in ps.values():
        case("choice", 3, size=3, p=p)
        case("choice", 3, size=2, p=p, replace=False)
        case("choice", 3, size=1, p=p, replace=False)
    case("choice", 3, size=4, replace=False)
    case("choice", np.array([1, 2]), size=(2, 2), replace=False)
    for a in (5.0, 1j, np.array(["a", "bc", "d"]), np.array([None, 1, "x"]), np.array([True, False])):
        case("choice", a, size=3)
    for axis in (2, -3):
        case("choice", np.arange(12).reshape(3, 4), size=2, axis=axis)
    case("choice", np.arange(24).reshape(4, 6)[::-2, ::2], size=5, axis=1)


STRUCT = np.dtype([("a", "i4"), ("b", "u1"), ("c", "f8")])


def arrays():
    base = np.arange(24)
    for dtype in ("i1", "i2", "i4", "i8", "f8", "c16", "U1", "U5", "S3", "O", "M8[s]", "?", ">i4"):
        case("shuffle", base[:9].astype(dtype), mutates=0)
        case("permutation", base[:9].astype(dtype))
        case("permuted", base[:12].reshape(3, 4).astype(dtype), axis=1)
        case("shuffle", base[:12].reshape(4, 3).astype(dtype), mutates=0)
        case("permuted", base[:12].reshape(3, 4).astype(dtype))
    structured = np.zeros(7, STRUCT)
    structured["a"] = structured["c"] = np.arange(7)
    case("shuffle", structured, mutates=0)
    case("permutation", structured)
    case("shuffle", base[:20][::-2].copy()[::-1], mutates=0)
    case("shuffle", base.reshape(4, 6)[::2, 1::2].copy(), mutates=0)
    for axis in (0, 1, 2, -1, -3, 3, -4):
        x = base.reshape(2, 3, 4)
        case("shuffle", x.copy(), axis=axis, mutates=0)
        case("shuffle", np.asfortranarray(x), axis=axis, mutates=0)
        case("shuffle", np.asfortranarray(x)[:, ::-1], axis=axis, mutates=0)
        case("permutation", x, axis=axis)
        case("permutation", x[:, ::-2], axis=axis)
        case("permuted", x, axis=axis)
        case("permuted", np.asfortranarray(x), axis=axis)
        case("permuted", x[:, ::-2], axis=axis)
        case("shuffle", base[:5].copy(), axis=axis, mutates=0)
        case("permutation", base[:5], axis=axis)
        case("permuted", base[:5], axis=axis)
        case("shuffle", np.zeros((2, 0, 3)), axis=axis)
        case("permutation", np.zeros((2, 0, 3)), axis=axis)
        case("permuted", np.zeros((2, 0, 3)), axis=axis)
        case("permutation", 5, axis=axis)
    for n in (0, 1, -3, 10, np.int8(4), np.uint64(5), np.uint8(3)):
        case("permutation", n)
    for x in (np.zeros(0), np.zeros(1), np.zeros((1, 3)), np.zeros((0, 3))):
        case("shuffle", x)
        case("permutation", x)
        case("permuted", x)
    case("permutation", 1.5)
    case("shuffle", np.array(3))
    locked = np.arange(3)
    locked.flags.writeable = False
    case("shuffle", locked)
    case("shuffle", locked, axis=5)
    x = base.reshape(4, 6)
    for y in (np.asfortranarray(x), x[::-1, ::2], np.asfortranarray(x)[::2], x.T[::-1]):
        case("permuted", y)
    case("permuted", x, out=np.zeros((6, 4), int).T, mutates="out")
    case("permuted", x, out=np.zeros((4, 6), int), mutates="out")
    case("permuted", x, axis=0, out=np.zeros((4, 6)), mutates="out")
    case("permuted", x, axis=1, out=np.zeros((6, 4), int).T, mutates="out")
    case("permuted", x, out=np.zeros((4, 12), int)[:, ::2], mutates="out")
    case("permuted", x, out=np.zeros((6, 4), int))
    case("permuted", x, out=np.zeros((4, 6), np.int32))
    case("permuted", x, out=np.zeros((4, 6), bool), axis=9)
    case("permuted", x, axis=9, out=np.zeros((4, 6), int), mutates="out")
    locked = np.zeros((4, 6), int)
    locked.flags.writeable = False
    case("permuted", x, out=locked)
    y = x.copy()
    case("permuted", y, axis=1, out=y, mutates=(0, "out"))
    for n in (0, 1, 3, 4, 5, 8, 31):
        case("bytes", n)


def vectors():
    dice = np.full(6, 1 / 6)
    pvals = np.array([[0.2, 0.3, 0.5], [0.0, 1.0, 0.0]])
    for size in SIZES:
        case("multinomial", 20, dice, size=size)
        case("multinomial", 100, np.array([0.2, 0.8]), size=size)
        case("multinomial", np.array([5, 50]), pvals, size=size)
        case("dirichlet", np.array([51.72840233779265, 39.74494232180944]), size=size)
        case("dirichlet", np.array([0.02, 0.05, 0.01]), size=size)
        for method in ("count", "marginals"):
            colors = np.array([10, 5, 0, 7])
            case("multivariate_hypergeometric", colors, 8, size=size, method=method)
        case("multivariate_hypergeometric", np.array([], int), 0, size=size, method="marginals")
    case("multinomial", 0, dice, size=None)
    case("multinomial", np.empty((3, 0), int), pvals[:1], size=None)
    case("multinomial", 2**40, dice, size=2)
    case("multinomial", 5, np.array([1.0]), size=2)
    case("multinomial", -1, dice, size=None)
    case("multinomial", np.array([1, -1]), dice, size=None)
    case("multinomial", np.array([[1], [30]]), pvals, size=None)
    case("multinomial", np.array([[1], [30]]), pvals, size=(3, 2, 2))
    case("multinomial", np.array([[1], [30]]), pvals, size=(2, 1))
    case("multinomial", np.array([1, 30]), pvals[:1], size=(1,))
    case("multinomial", np.array([1, 30, 4]), pvals, size=None)
    case("multinomial", 7, pvals, size=None)
    case("multinomial", np.array([5, 6]), dice, size=(3, 2))
    case("multinomial", np.array([5, 6]), dice, size=(2, 3))
    case("multinomial", np.empty(0, int), dice, size=None)
    case("multinomial", 2.7, dice, size=None)
    case("multinomial", np.array([2.7]), dice, size=None)
    for p in (
        np.array([0.6, 0.6, 0.1]),
        np.array([[0.6, 0.6, 0.1]]),
        np.array([1.2, -0.2]),
        np.array([nan, 0.5]),
        np.array([]),
        np.zeros((2, 0)),
        np.array(0.5),
        np.array([0.5, 0.5, 0.0], np.float32),
        np.array([0.6, 0.6, 0.1], np.float32),
        np.array([0.99, 0.0101, 0.0], np.float16),
        np.array([[0.99, 0.0101, 0.0]], np.float16),
        np.array([1, 0]),
        np.array([1, 1, 0]),
        np.array([1j]),
        np.array([0.3, 0.3]),
    ):
        case("multinomial", 10, p, size=None)
        case("multinomial", np.array([10]), p, size=None)

    for alpha in (
        np.array([0.54, 1e-16]),
        np.array([0.0, 0.0]),
        np.array([0.0, 5.0, 0.0]),
        np.array([1e-20, 0.0, 1e-20, 0.0]),
        np.array([nan, 1.0]),
        np.array([nan, 0.01]),
        np.array([1.0, -1.0]),
        np.array([]),
        np.array([3, 4, 5]),
        np.array([[1.0, 2.0]]),
        np.array([1j]),
        np.array([0.09, 0.09, 0.0999]),
        np.array([0.1, 0.01]),
        np.array([2.0]),
    ):
        case("dirichlet", alpha, size=None)
        case("dirichlet", alpha, size=(2, 2))

    big = 2**62
    for method in ("count", "marginals"):
        for colors, nsample in (
            (np.array([3, 4, 5]), 0),
            (np.array([3, 4, 5]), 12),
            (np.array([3, 4, 5]), 13),
            (np.array([3, 4, 5]), -1),
            (np.array([3, 4, 5]), 2**64),
            (np.array([3, 4, 5]), 2.0),
            (np.array([3, 4, 5], np.uint8), 2),
            (np.array([3, -4, 5]), 2),
            (np.array([3.0, 4.0]), 2),
            (np.array([True, False]), 1),
            (np.array([[3, 4]]), 2),
            (np.array(3), 2),
            (np.array([], int), 1),
            (np.array([], float), 0),
            (np.array([big, big]), 2),
            (np.array([big, big // 4]), 2),
            (np.array([2**63, 1], np.uint64), 2),
            (np.array([999999999, 1]), 2),
            (np.array([999999998, 1]), 2),
            (np.array([100000, 200000, 5]), 100),
        ):
            if method == "count" and nsample == 2 and colors.sum() == 999999999:
                continue  # needs 8 GB
            if method == "count" and colors.size == 2 and colors.sum() == 10**9:
                continue
            case("multivariate_hypergeometric", colors, nsample, size=None, method=method)
            if colors.size == 3:
                case("multivariate_hypergeometric", colors, nsample, size=(2, 2), method=method)
    case("multivariate_hypergeometric", np.array([1, 2]), 1, size=None, method="other")
    case("multivariate_hypergeometric", np.array([1, 2]), 10, size=None, method="other")

    # Errors that come before anything is calculated.
    mean, cov = np.zeros(2), np.eye(2)
    for args in ((mean, np.eye(3)), (mean, np.ones((2, 3))), (np.eye(2), cov), (mean, mean),
                 (mean * 1j, cov), (mean, cov * 1j)):
        case("multivariate_normal", *args)
    case("multivariate_normal", mean, np.array([[1.0, 2.0], [2.0, 1.0]]), method="cholesky")


def spawn():
    def run(*, bits, seed, n):
        children = np.random.Generator(getattr(np.random, bits)(seed)).spawn(n)
        return [child.random(3) for child in children]

    for i, bits in enumerate(BITS):
        g.case("spawn", run, bits=bits, seed=i, n=i)


distributions()
fills()
integers()
choice()
arrays()
vectors()
spawn()
for x in (np.arange(6), np.array([[1.5, 2.5], [3.5, 4.5]]), np.array([b"a", b"bc", b""])):
    out = np.zeros(x.shape, object)
    objects.case(
        "permuted", call("permuted"), x, bits="PCG64", seed=x.size, half=False, out=out, mutates="out"
    )
g.save()
objects.save()

# ----------------------------------------------------------------------------------------------

MULTIPLIER = 0x9E3779B97F4A7C15
powers = np.cumprod(np.full(4000, MULTIPLIER, np.uint64))
records = []


def element_bits(a):
    """The bits of each element as `uint64`, with one representation of NaN."""
    a = np.asarray(a).ravel()
    if a.dtype.kind == "f":
        a = np.where(np.isnan(a), a.dtype.type(nan), a)
    return a.view(f"u{a.itemsize}").astype(np.uint64)


def digest(bits):
    """sum(bits[i] * MULTIPLIER**(i + 1)) modulo 2**64"""
    return f"{int((bits * powers[: len(bits)]).sum()):016x}"


def stream(method, /, *params, **options):
    """1000 values with each bit generator, in two parts so that the buffers matter."""
    for i, bits in enumerate(BITS):
        rng = np.random.Generator(getattr(np.random, bits)(1000 + i))
        draw = getattr(rng, method)
        parts = [np.asarray(draw(*params, size=n, **options)) for n in (1, 3, 996)]
        out = element_bits(np.concatenate(parts))
        dtype = options.pop("dtype", None)
        record = {
            "name": method,
            "bits": bits,
            "seed": 1000 + i,
            "params": [float(p) for p in params],
            "dtype": np.dtype(dtype).name if dtype is not None else None,
            **options,
            "head": raw(out[:8]),
            "hash": digest(out),
            "next": f"{int(rng.bit_generator.random_raw()):x}",
        }
        if dtype is not None:
            options["dtype"] = dtype
        records.append(record)


for dtype in (np.float64, np.float32):
    stream("random", dtype=dtype)
    stream("standard_normal", dtype=dtype)
    for method in ("zig", "inv"):
        stream("standard_exponential", dtype=dtype, method=method)
    for shape in (0.0, 0.4, 1.0, 3.7, 200.0):
        stream("standard_gamma", shape, dtype=dtype)
for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, bool):
    top = 1 if dtype is bool else np.iinfo(dtype).max
    for low, high in ((0, top), (0, 1), (0, min(top, 100)), (3 % (top + 1), top // 3 * 2 + 1)):
        # Limits are recorded as float64, so only those that it can hold.
        high = high if high < 2**53 else 2**53
        stream("integers", low, high, dtype=dtype, endpoint=True)
stream("integers", 0, 2**40 + 1, dtype=np.int64, endpoint=False)
for method, params in (
    ("beta", ((0.3, 0.7), (2.0, 5.0), (1.0, 1.0), (1e-3, 1e-3))),
    ("exponential", ((3.0,),)),
    ("uniform", ((-3.0, 8.0),)),
    ("normal", ((1.0, 2.0),)),
    ("gamma", ((0.5, 2.0), (30.0, 0.1))),
    ("f", ((3.0, 4.0),)),
    ("noncentral_f", ((3.0, 4.0, 1.5), (0.5, 4.0, 0.0))),
    ("chisquare", ((7.0,), (0.4,))),
    ("noncentral_chisquare", ((7.0, 2.0), (0.7, 2.0), (3.0, 0.0))),
    ("standard_cauchy", ((),)),
    ("standard_t", ((2.5,),)),
    ("vonmises", ((0.5, 1e-9), (0.5, 0.1), (1.0, 4.0), (-3.0, 1e6), (1.0, 1e9))),
    ("pareto", ((2.0,),)),
    ("weibull", ((1.7,),)),
    ("power", ((0.4,), (3.0,))),
    ("laplace", ((1.0, 2.0),)),
    ("gumbel", ((1.0, 2.0),)),
    ("logistic", ((1.0, 2.0),)),
    ("lognormal", ((1.0, 0.5),)),
    ("rayleigh", ((2.0,),)),
    ("wald", ((1.0, 3.0), (1e3, 1e-2))),
    ("triangular", ((-1.0, 0.0, 4.0),)),
    ("poisson", ((0.0,), (0.7,), (9.99,), (10.0,), (300.0,), (1e15,))),
    ("zipf", ((1.1,), (2.0,), (20.0,))),
    ("geometric", ((0.01,), (0.333333,), (0.5,), (1.0,))),
    ("logseries", ((0.1,), (0.9999,))),
    ("negative_binomial", ((3.5, 0.4), (100.0, 0.01))),
    ("binomial", ((10, 0.3), (10, 0.9), (1000, 0.3), (10**9, 0.77), (0, 0.5), (30, 1.0))),
    ("hypergeometric", ((5, 7, 6), (300, 200, 400), (10**8, 10**8, 10**8), (15, 3, 11))),
):
    for p in params:
        stream(method, *p)
golden.write_records("random", "generator_streams", records)
