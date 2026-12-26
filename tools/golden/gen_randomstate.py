"""Golden cases for `rustynumpy_random::mtrand`: methods of `numpy.random.RandomState`.

`randomstate` has small calls of all methods: every form of `size`, broadcast parameters, dtypes,
layouts, errors, seeds and states. `randomstate_objects` has those with arrays of objects as
limits of `randint`. `randomstate_streams` has long streams: the first values and a hash of all of
them. Every record of a call ends with the normal variate that is left over and the
next raw value of the bit generator.
"""

from golden import *  # must come before numpy
import golden
from golden import raw
import numpy as np
import numpy.matlib

nan, inf = float("nan"), float("inf")
BITS = ("MT19937", "MT19937", "PCG64", "MT19937", "MT19937", "SFC64", "MT19937", "Philox")


def make(bits, seed, gauss):
    if bits == "MT19937":
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState(getattr(np.random, bits)(seed))
    if gauss:
        rng.standard_normal()  # leaves another variate for the next call
    return rng


def left_over(rng):
    state = rng.get_state(legacy=False)
    return state["has_gauss"], float(state["gauss"])


# These draw before they look at everything.
DRAWS_FIRST = {"multivariate_normal", "choice"}


def call(method):
    def run(*args, bits, seed, gauss=False, **kwargs):
        rng = make(bits, seed, gauss)
        before = rng.get_state(legacy=False)
        pick = args and getattr(args[0], "ndim", 0)
        with np.printoptions(threshold=10**6):
            before = repr(before)
        try:
            result = getattr(rng, method)(*args, **kwargs)
        except Exception:
            with np.printoptions(threshold=10**6):
                if method not in DRAWS_FIRST and repr(rng.get_state(legacy=False)) != before:
                    raise SystemExit(f"{method}{args} {kwargs} has drawn in spite of an error")
            raise
        if not isinstance(result, (np.ndarray, bytes, type(None))):
            # An element of an array of another byte order or of objects is no array any more.
            result = np.asarray(result, args[0].dtype if method == "choice" and pick else None)
        return (result, *left_over(rng), np.uint64(rng._bit_generator.random_raw()))

    return run


g = Golden("random", "randomstate", duplicates="skip")
objects = Golden("random", "randomstate_objects", duplicates="skip")
count = 0


def case(method, /, *args, mutates=(), **kwargs):
    global count
    count += 1
    bits = BITS[count % len(BITS)]
    # Limits of any size, whose comparisons need operations of objects.
    any_size = method == "randint" and any(getattr(a, "dtype", None) == object for a in args)
    (objects if any_size else g).case(
        method, call(method), *args, bits=bits, seed=count, gauss=count % 3 == 0, mutates=mutates,
        **kwargs
    )


SIZES = (None, 4, (2, 3), (), 0, (0, 3), (2, 1, 2))
I = np.int64
HUGE = np.uint64(2**63)


def distributions():
    # Valid parameters, and for each parameter wrong ones. NaN is no wrong value of most of them.
    positive, not_negative = (0.0, -1.0, -0.0), (-1.0, -0.0)
    bad_scale = (-0.5, -0.0)
    table = {
        "beta": (
            ([0.1, 0.2], [1.5, 1.2], [2.0, 0.3], [1.0, 1.0], [0.3, 1.0]),
            (positive, positive),
        ),
        "exponential": (([1.12], [0.0], [1e300], [nan]), (not_negative,)),
        "normal": (([-0.12, 2.0], [3.0, 0.0], [nan, 1.0], [1.0, nan]), ((), bad_scale)),
        "standard_gamma": (([3.0], [0.4], [1.0], [0.0]), (not_negative,)),
        "gamma": (([5.0, 3.0], [0.3, 2.0], [0.0, 1.0], [1.0, 0.0]), (not_negative, not_negative)),
        "f": (([12.0, 77.0], [0.5, 1.0]), (positive, positive)),
        "noncentral_f": (
            ([5.0, 2.0, 1.0], [0.5, 20.0, 0.0], [5.0, 2.0, nan]),
            (positive, positive, not_negative),
        ),
        "chisquare": (([50.0], [0.5]), (positive,)),
        "noncentral_chisquare": (
            ([5.0, 5.0], [0.5, 0.2], [5.0, 0.0], [1.0, 3.0], [3.0, nan]),
            (positive, not_negative),
        ),
        "standard_t": (([10.0], [0.5]), (positive,)),
        "vonmises": (
            ([1.23, 1.54], [0.0, 0.0], [2.0, 1e7], [0.0, 1e-9], [0.5, nan]),
            ((), not_negative),
        ),
        "pareto": (([0.123456789], [3.0], [nan]), (positive,)),
        "weibull": (([1.23], [0.0], [nan]), (not_negative,)),
        "power": (([0.123456789], [7.0], [nan]), (positive,)),
        "laplace": (([0.123456789, 2.0], [0.0, 0.0], [nan, 1.0]), ((), bad_scale)),
        "gumbel": (([0.123456789, 2.0], [0.0, 0.0], [1.0, nan]), ((), bad_scale)),
        "logistic": (([0.123456789, 2.0], [0.0, 0.0], [1.0, nan]), ((), bad_scale)),
        "lognormal": (([0.123456789, 2.0], [0.0, 0.0], [1.0, nan]), ((), bad_scale)),
        "rayleigh": (([10.0], [0.0], [nan]), (not_negative,)),
        "wald": (([1.23, 1.54], [3.0, 0.1], [nan, 1.0]), (positive, positive)),
        "triangular": (([5.12, 10.23, 20.34], [0.0, 0.0, 1.0]), ((), (6.5,), (5.0,))),
        "uniform": (([1.23, 10.54], [2.0, 2.0], [-inf, 1.0], [0.0, nan], [2.0, 1.0]), ((), ())),
        "poisson": (([0.123456789], [12.0], [0.0], [1e10]), ((-1.0, nan, 1e19, inf),)),
        "zipf": (([1.23], [5.0]), ((1.0, 0.5, nan),)),
        "geometric": (([0.123456789], [1.0], [0.9]), ((0.0, 1.1, nan, -1.0),)),
        "logseries": (([0.923456789], [0.0], [0.3]), ((1.0, -0.1, nan),)),
        "negative_binomial": (
            ([100, 0.12345], [0.3, 1.0], [5.5, 0.5]),
            ((0.0, -1.0), (1.1, nan, -0.1)),
        ),
        "binomial": (([100, 0.123456], [0, 0.5], [40, 0.9], [7, 0.0]), ((-1,), (-1.0, 1.5, nan))),
        "hypergeometric": (
            ([10, 10, 14], [15, 15, 26], [0, 3, 2], [5, 0, 3], [10**8, 10**8, 1000]),
            ((-1,), (-1,), (-1, 0, 1000)),
        ),
    }
    for method, (valid, wrong) in table.items():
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
        if method == "hypergeometric":
            dtypes = [I] * 3
        n = len(first)
        for i in range(n):
            # One array and numbers; also with a size.
            params = first.copy()
            params[i] = np.array([first[i]] * 3, dtypes[i])
            for size in (None, (2, 3), (3, 1), 2, (1,)):
                case(method, *params, size=size)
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
        for dtype in ("f4", "i4", "u1", "?", "c16", "O", "f2", ">f8", ">i8", "u8", "U3", "M8[s]"):
            params = [np.array([x, x], dtypes[i]) for i, x in enumerate(first)]
            params[0] = np.array([5, 5]).astype(dtype)
            case(method, *params, size=None)
        params = [np.array([[x, x], [x, x]], dtypes[i], order="F") for i, x in enumerate(first)]
        case(method, *params, size=None)
        params[-1] = np.repeat(params[-1], 3, axis=1)[::-1, ::3]
        case(method, *params, size=(2, 2))

    # Different values in each element.
    case("normal", np.arange(6.0).reshape(2, 3), np.array([0.0, 1.0, 100.0]), size=None)
    case("binomial", np.array([0, 5, 100]), np.array([[0.1], [0.9], [0.5]]), size=(2, 3, 3))
    case("poisson", np.array([0.0, 1.0, 20.0, 1e15]), size=(3, 4))
    for nsample in (6, 13, 200):
        case("hypergeometric", np.array([5, 50]), np.array([[7], [70]]), nsample, size=None)
    case("hypergeometric", np.array([2**40, 5]), 5, 3, size=None)
    case("hypergeometric", 2.7, 3.2, 4.9, size=None)
    case("hypergeometric", np.array([2.7]), 3, 4, size=None)
    case("hypergeometric", nan, 3, 4, size=None)
    case("hypergeometric", 2**63 - 1, 3, 4, size=None)
    case("hypergeometric", 2**63, 3, 4, size=None)
    case("uniform", np.array([0.0, 1.0]), np.array([1.0, 0.0]), size=None)
    case("uniform", np.array([0.0, 1.0]), np.array([1.0, inf]), size=None)
    case("uniform", -1.7e308, 1.7e308, size=None)
    case("uniform", np.array([-1.7e308]), 1.7e308, size=None)
    case("triangular", np.array([0.0, 3.0]), 2.0, 5.0, size=None)
    case("triangular", 0.0, np.array([1.0, 6.0]), 5.0, size=None)
    case("triangular", np.array([0.0, 5.0]), 5.0, 5.0, size=None)
    for n in (2**63, 1.7, nan, inf, np.uint64(2**63), np.float32(3.5), 1j, True, np.array([2.5])):
        case("binomial", n, 0.5, size=None)
        case("binomial", n, 0.5, size=2)
    case("binomial", 3, 10**400, size=None)
    case("binomial", 3, 1j, size=None)
    case("normal", 10**400, 1.0, size=None)
    case("normal", np.array([1.5, 2.0]), 1j, size=None)
    for size in SIZES:
        for method in ("standard_cauchy", "standard_exponential", "standard_normal", "tomaxint",
                       "random_sample", "random"):
            case(method, size=size)
    for shape in ((), (3,), (2, 3), (0, 2)):
        case("rand", *shape)
        case("randn", *shape)
    # Extreme parameters, most of them from NumPy's regression tests.
    for method, *params in (
        ("logseries", 1e-20),
        ("logseries", 1 - 2.0**-53),
        ("beta", 1e-49, 1e-40),
        ("beta", 1e-3, 1e300),
        ("vonmises", 10.0, 1e-300),
        ("gamma", 1e-300, 1e300),
        ("wald", 1e300, 1e-300),
        ("power", 1e-300),
        ("weibull", 1e-300),
        ("pareto", 1e-300),
        ("standard_t", 1e300),
        ("noncentral_chisquare", 1.0, 1e300),
        ("negative_binomial", 1e-300, 0.5),
        ("binomial", 2**62, 1e-19),
        ("hypergeometric", 999999999, 999999999, 1999999998),
        ("hypergeometric", 999999999, 1, 10),
    ):
        case(method, *params, size=None)
        case(method, *params, size=8)


def randint():
    for dt in (np.dtype(c) for c in "bBhHiIlLqQ?"):
        low, high = (0, 1) if dt == bool else (np.iinfo(dt).min, np.iinfo(dt).max)
        low, high = int(low), int(high)
        kw = {"dtype": dt}
        for size in SIZES:
            case("randint", low, high + 1, size=size, **kw)
        for a, b in ((0, min(high, 10)), (0, 1), (high, high + 1), (low, low + 1), (0, high + 1)):
            case("randint", a, b, size=9, **kw)
            case("randint", a, b, size=None, **kw)
        for a, b in ((low - 1, 1), (low, high + 2), (1, 0), (0, 0), (0, -1), (1, 1), (5, 2)):
            case("randint", a, b, size=None, **kw)
            case("randint", np.array([a]), b, size=None, **kw)
            case("randint", a, np.array([b, b]), size=2, **kw)
        case("randint", np.array([low, 0], "O"), np.array([[1], [high + 1]], "O"), size=None, **kw)
        case("randint", np.array([0, 1], "O"), np.array([1, 2**80], "O"), size=None, **kw)
        case("randint", low, 2**70, size=None, **kw)
        case("randint", -(2**70), high, size=None, **kw)
        # Arrays of limits.
        case("randint", np.zeros(3, dt), high, size=None, **kw)
        case("randint", np.zeros(3, dt), high, size=(2, 3), **kw)
        case("randint", np.zeros(3, dt), high, size=(3, 2), **kw)
        case("randint", np.zeros(3, dt), high, size=(1,), **kw)
        case("randint", 0, np.array([[1], [high]], dt), size=None, **kw)
        case("randint", np.array([low, 0]), np.array([[1], [high]], dt), size=(4, 2, 2), **kw)
        case("randint", np.array([0.0, 0.7]), np.array([1.9, 1.2]), size=None, **kw)
        case("randint", np.array([0.0, nan]), 1, size=None, **kw)
        case("randint", 0, np.array([1.0, inf]), size=None, **kw)
        case("randint", np.empty(0, dt), 1, size=None, **kw)
        case("randint", np.zeros((2, 1)), np.ones((3, 1)), size=None, **kw)
        case("randint", 0, np.array([[1, 1], [1, 1], [1, 1]], ">i8"), size=None, **kw)
        case("randint", 0, None, size=None, **kw)
        case("randint", 1, None, size=3, **kw)
        case("randint", np.array([1, 1]), None, size=None, **kw)
    # Limits in Fortran order get mixed up if they have to be converted.
    low = np.asfortranarray(np.arange(6.0).reshape(2, 3))
    case("randint", low, np.asfortranarray(low + 2), size=None)
    case("randint", low, np.array(low + 2), size=(3, 2, 3))
    for a, b in ((0.5, 5.5), (nan, 5), (0, nan), (0, inf), (-inf, 0), (1j, 5), (np.float32(1.5), 3)):
        case("randint", a, b, size=None)
        case("randint", a, b, size=2, dtype=np.dtype("i1"))
    case("randint", np.uint64(2**64 - 5), np.uint64(2**64 - 1), size=5, dtype=np.dtype("u8"))
    case("randint", np.int8(-3), np.int8(3), size=5)
    for dt in ("f8", ">i4", ">u2", ">i8", ">f4", "O", "S3", "c8", "M8[s]"):
        case("randint", 0, 5, size=None, dtype=np.dtype(dt))
        case("randint", 0, 5, size=3, dtype=np.dtype(dt))
    # Every width of the masks.
    for shift in range(1, 64, 5):
        for more in (0, 1):
            case("randint", 0, 2**shift + more, size=6)


def random_integers():
    for size in SIZES:
        case("random_integers", 1, 6, size=size)
        case("random_integers", 6, size=size)
    for low, high in (
        (1.5, 5.7), (np.float32(2.5), 7), (np.array([1]), np.array([5])), (np.array(1), np.array(5)),
        (1, nan), (1, inf), (1, -inf), (1, 2**63 - 1), (1, 2**63), (2**70, 2**71), (1, 3j),
        (1, np.array([3, 4])), (np.array([1, 2]), 5), (True, np.True_), (np.arange(2000), 5000),
        (1, 1e300), (1, 1e22), (1, np.array([], int)), (1, np.array([5.5])), (5, 2), (5, 4), (4, 4),
        (-(2**63), 2**63 - 1), (np.uint64(3), np.uint64(2**64 - 1)), (np.int8(-7), np.int8(127)),
        (np.array([[1.5, 2.0]]), 9), (1, np.complex64(3)), (1, np.array("7")), (1, np.array(b"8")),
        (1, np.array("x")), (0.1, np.float16(4.3)), (1, -0.5),
    ):
        case("random_integers", low, high, size=None)
        case("random_integers", low, high, size=2)
    for low in (3.9, np.uint8(200), np.array([3]), 0, -1, 1, 2**63 - 1):
        case("random_integers", low, size=None)


def choice():
    for size in SIZES:
        case("choice", 5, size=size)
        case("choice", 5, size=size, p=np.array([0.1, 0, 0.3, 0.6, 0]))
        case("choice", np.array([10, 20, 30]), size=size)
        case("choice", np.array([10, 20, 30]), size=size, p=np.array([0.5, 0.5, 0]))
        case("choice", 12, size=size, replace=False)
        case("choice", np.arange(12.0), size=size, replace=False)
        case("choice", 12, size=size, replace=False, p=np.full(12, 1 / 12))
        for n in (0, -1, 2**70, 2**62):
            case("choice", n, size=size)
        for n in (0, -1, 2**70):
            case("choice", n, size=size, replace=False)
        case("choice", np.zeros(0), size=size)
        case("choice", np.zeros((0, 3)), size=size)
        case("choice", 0, size=size, p=np.array([]))
    ps = {
        "dimensions": np.array([[0.5, 0.5, 0.0]]),
        "none": np.array(0.5),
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
        case("choice", np.array([1, 2, 3]), size=None, p=p)
    # Drawn again and again, as most of the probability belongs to one element.
    p = np.array([0.99, 0.004, 0.003, 0.002, 0.001])
    for k in (3, 5):
        for _ in range(4):
            case("choice", 5, size=k, p=p, replace=False)
    case("choice", 3, size=4, replace=False)
    case("choice", np.array([1, 2]), size=(2, 2), replace=False)
    for a in (5.0, 1j, np.array(["a", "bc", "d"]), np.array([None, 1, "x"]), np.array([True, False]),
              True, np.True_, np.array(5), np.array(5.0), np.uint8(4), np.array("a"),
              np.zeros((2, 2)), np.arange(20)[::-3], np.arange(5, dtype=">i4"), HUGE):
        case("choice", a, size=3)
        case("choice", a, size=None)
        if a is not HUGE:
            case("choice", a, size=(), replace=False)  # calls `arange`


STRUCT = np.dtype([("a", "i4"), ("b", "u1"), ("c", "f8")])


def shuffled_list(n, **kwargs):
    x = list(range(n))
    rng = make(kwargs["bits"], kwargs["seed"], kwargs["gauss"])
    rng.shuffle(x)
    return (x, *left_over(rng), np.uint64(rng._bit_generator.random_raw()))


def arrays():
    base = np.arange(24)
    for dtype in ("i1", "i2", "i4", "i8", "f8", "c16", "U1", "U5", "S3", "O", "M8[s]", "?", ">i4"):
        case("shuffle", base[:9].astype(dtype), mutates=0)
        case("permutation", base[:9].astype(dtype))
        case("shuffle", base[:12].reshape(4, 3).astype(dtype), mutates=0)
        case("permutation", base[:12].reshape(4, 3).astype(dtype))
    structured = np.zeros(7, STRUCT)
    structured["a"] = structured["c"] = np.arange(7)
    case("shuffle", structured, mutates=0)
    case("permutation", structured)
    case("shuffle", base[:20][::-2].copy()[::-1], mutates=0)
    case("permutation", base[:20][::-2])
    case("shuffle", base.reshape(4, 6)[::2, 1::2].copy(), mutates=0)
    x = base.reshape(4, 3, 2)
    for y in (x, np.asfortranarray(x), np.asfortranarray(x)[:, ::-1], x[::-1, 1:]):
        case("shuffle", y.copy(order="K"), mutates=0)
        case("permutation", y)
    for x in (np.zeros(0), np.zeros(1), np.zeros((1, 3)), np.zeros((0, 3)), np.zeros((2, 0, 3))):
        case("shuffle", x)
        case("permutation", x)
    for n in (0, 1, -3, 10, np.int8(4), np.uint64(5), np.uint8(3), np.True_, np.array(4.0)):
        case("permutation", n)
    # Neither `True`, which counts as 1, nor arrays of integers without dimensions, which are errors:
    # they are the same in Rust as `np.True_` and integers. And not 2**63, for which `arange`
    # converts a number to an integer that it is too large for.
    for n in (1.5, 2**70, -(2**70), 1j, np.array("a"), np.float64(2)):
        case("permutation", n)
    case("shuffle", np.array(3))
    locked = np.arange(3)
    locked.flags.writeable = False
    case("shuffle", locked)
    case("permutation", locked)
    for n in (0, 1, 3, 4, 5, 8, 31):
        case("bytes", n)
    for n in (0, 1, 2, 7, 40):
        g.case("shuffle_slice", shuffled_list, n, bits="MT19937", seed=n, gauss=n > 5)


def vectors():
    dice = np.full(6, 1 / 6)
    for size in SIZES:
        case("multinomial", 20, dice, size=size)
        case("multinomial", 100, np.array([0.2, 0.8]), size=size)
        case("multinomial", 100, np.array([0.2, 0.8, 0.0, 0.0, 0.0]), size=size)
        case("dirichlet", np.array([51.72840233779265, 39.74494232180944]), size=size)
        case("dirichlet", np.array([0.02, 0.05, 0.01]), size=size)
    for n in (0, 2**40, -1, 2.7, nan, inf, 2**63, 1j, True, np.array(2.5), np.float32(2.5),
              np.uint64(2**63), np.array([2]), np.array([2.5]), np.array([2, 3]), 100.5):
        case("multinomial", n, dice, size=None)
        case("multinomial", n, np.array([1.0]), size=2)
    for p in (
        np.array([0.6, 0.6, 0.1]),
        np.array([[0.6, 0.6, 0.1]]),
        np.array([1.2, -0.2]),
        np.array([1.1, 0.2]),
        np.array([-0.1, 0.9]),
        np.array([nan, 0.5]),
        np.array([]),
        np.zeros((2, 0)),
        np.array(0.5),
        0.5,
        np.array([0.5, 0.5, 0.0], np.float32),
        np.array([0.6, 0.6, 0.1], np.float32),
        np.array([0.99, 0.0101, 0.0], np.float16),
        np.array([1, 0]),
        np.array([1, 1, 0]),
        np.array([1j]),
        np.array([0.3, 0.3]),
        np.arange(3.0)[::2] / 2,
    ):
        case("multinomial", 10, p, size=None)
        case("multinomial", 10, p, size=(2, 2))
    for alpha in (
        np.array([0.54, 1e-16]),
        np.array([0.0, 0.0]),
        np.array([0.0, 5.0, 0.0]),
        np.array([1.0, -1.0]),
        np.array([]),
        np.array([3, 4, 5]),
        np.array([[1.0, 2.0]]),
        np.array([1j]),
        np.array([0.09, 0.09, 0.0999]),
        np.array([2.0]),
        np.array([0.5, 9.0, 1.5, 9.0])[::2],
        np.array(2.0),
        2.0,
        2,
        1j,
    ):
        case("dirichlet", alpha, size=None)
        case("dirichlet", alpha, size=(2, 2))

    mean, cov = np.array([0.123456789, 10.0]), np.array([[1.0, 0.0], [0.0, 1.0]])
    rows = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    not_definite = np.array([[1.0, 2.0], [2.0, 1.0]])
    for size in SIZES:
        case("multivariate_normal", mean, cov, size=size)
        case("multivariate_normal", np.arange(3), rows, size=size)
    case("multivariate_normal", np.array([1.0]), np.array([[4.0]]), size=3)
    case("multivariate_normal", np.zeros(3), rows.astype("f4"), size=3)
    for valid in ("warn", "raise", "ignore"):
        case("multivariate_normal", mean, not_definite, size=None, check_valid=valid)
        case("multivariate_normal", mean, not_definite, size=2, check_valid=valid, tol=5.0)
        case("multivariate_normal", mean, cov, size=2, check_valid=valid)
    for args in ((mean, np.eye(3)), (mean, np.ones((2, 3))), (np.eye(2), cov), (mean, mean),
                 (mean * 1j, cov), (mean, cov * 1j), (np.array(1.0), cov)):
        case("multivariate_normal", *args)


def numpy_tests():
    """The calls whose results are written in `test_randomstate.py`, with its seed."""

    def seeded(method, /, *args, **kwargs):
        seed = kwargs.pop("seed", 1234567890)
        g.case(method, call(method), *args, bits="MT19937", seed=seed, **kwargs)

    size = (3, 2)
    seeded("rand", 3, 2)
    seeded("randn", 3, 2)
    seeded("randint", -99, 99, size=size)
    seeded("random_integers", -99, 99, size=size)
    seeded("random_integers", 198, size=size)
    seeded("tomaxint", size=size)
    seeded("random_sample", size=size)
    seeded("choice", 4, size=4)
    seeded("choice", 4, size=4, p=np.array([0.4, 0.4, 0.1, 0.1]))
    seeded("choice", 4, size=3, replace=False)
    seeded("choice", 4, size=3, replace=False, p=np.array([0.1, 0.3, 0.5, 0.1]))
    seeded("choice", np.array(["a", "b", "c", "d"]), size=4)
    seeded("choice", np.ones(3) / 3, size=(2, 3), replace=True, p=np.array([0.1, 0.8, 0.1]))
    seeded("bytes", 10)
    for x in (np.arange(1, 10), np.arange(0), np.arange(20)[::-1].copy(), np.arange(5.0) * 1j):
        seeded("shuffle", x, mutates=0)
        seeded("permutation", x)
    seeded("permutation", 10)
    for method, *params in (
        ("beta", 0.1, 0.9), ("binomial", 100.123, 0.456), ("chisquare", 50.0),
        ("dirichlet", np.array([51.72840233779265104, 39.74494232180943953])),
        ("exponential", 1.1234), ("f", 12.0, 77.0), ("gamma", 5.0, 3.0), ("geometric", 0.123456789),
        ("gumbel", 0.123456789, 2.0), ("hypergeometric", 10.1, 5.5, 14.0),
        ("hypergeometric", 5, 0, 3), ("hypergeometric", 15, 0, 12), ("hypergeometric", 0, 5, 3),
        ("hypergeometric", 0, 15, 12), ("laplace", 0.123456789, 2.0),
        ("logistic", 0.123456789, 2.0), ("lognormal", 0.123456789, 2.0),
        ("logseries", 0.923456789), ("multinomial", 20, np.full(6, 1 / 6.0)),
        ("negative_binomial", 100.0, 0.12345), ("noncentral_chisquare", 5.0, 5.0),
        ("noncentral_chisquare", 0.5, 0.2), ("noncentral_f", 5.0, 2.0, 1.0),
        ("normal", 0.123456789, 2.0), ("pareto", 0.123456789), ("poisson", 0.123456789),
        ("power", 0.123456789), ("rayleigh", 10.0), ("standard_cauchy",), ("standard_exponential",),
        ("standard_gamma", 3.0), ("standard_t", 10.0), ("triangular", 5.12, 10.23, 20.34),
        ("uniform", 1.23, 10.54), ("vonmises", 1.23, 1.54), ("vonmises", 0.0, 1.1e-8),
        ("vonmises", 2.0, 1e7), ("wald", 1.23, 1.54), ("weibull", 1.23), ("zipf", 1.23),
        ("multivariate_normal", np.array([0.123456789, 10.0]), np.eye(2)),
    ):
        seeded(method, *params, size=size)
    # From `test_regression.py` and `test_randomstate_regression.py`.
    seeded("hypergeometric", 3, 18, 11, size=10, seed=0)
    seeded("logseries", 0.8, size=20, seed=0)
    seeded("beta", 0.0001, 0.0001, size=100, seed=1)
    seeded("choice", 100, size=10, p=np.ones(100) / 100, seed=1)
    seeded("randint", 10, 20, size=(2,), seed=12345)
    seeded("multivariate_normal", np.array([0]), np.array([[0]]), size=1)
    seeded("multivariate_normal", np.array([0]), np.array([[0]]), size=(4, 5))
    seeded("permutation", np.array([np.nan, None, 2.5]))


def words(state):
    return state[1], state[2], state[3], float(state[4])


def seeds():
    def new(seed):
        return words(np.random.RandomState(seed).get_state())

    def again(seed, bits="MT19937"):
        rng = make(bits, 5, True)
        rng.seed(seed)
        return words(rng.get_state())

    def module(seed, bits):
        old = np.random.get_bit_generator()
        np.random.set_bit_generator(getattr(np.random, bits)(3))
        np.random.standard_normal()
        try:
            np.random.seed(seed)
            return np.random.standard_normal(3), np.random.random_sample(3)
        finally:
            np.random.set_bit_generator(old)

    for seed in (
        0, 1, 42, 2**32 - 1, 2**32, -1, 2**70, -(2**70), [0], [1, 2, 3], [2**32 - 1], [], [-1],
        [2**32], [1, 2, 2**32], [1, -2, 2**32], list(range(700)), np.arange(10), np.array([7]),
        np.array(7), np.uint8(9), np.array([], int), np.array([[1, 2, 3]]), np.array([[5]]),
        np.array([-1]), np.array([1.0, 2.0]), np.array([0.5]), np.array(0.5), np.array([2**63, 1], "u8"),
        np.array([1, 2], ">u4"), np.array([True, False]), np.array([True]), np.array([3, 2**32]),
        np.arange(12)[::-3],
    ):
        g.case("new", new, seed)
        g.case("seed", again, seed)
        g.case("seed", again, seed, bits="PCG64")
        for bits in ("MT19937", "PCG64", "SFC64"):
            g.case("module_seed", module, seed, bits=bits)


def states():
    key = np.random.RandomState(3).get_state()[1]

    def restore(*state, bits="MT19937"):
        rng = make(bits, 5, True)
        rng.set_state(state)
        rng.set_state(rng.get_state())
        rng.set_state(rng.get_state(legacy=False))
        return (*words(rng.get_state()), rng.standard_normal(3), rng.random_sample(2))

    for state in (
        ("MT19937", key, 0),
        ("MT19937", key, 624, 1, 0.25),
        ("MT19937", key, 17, 0, 0.25),
        ("MT19937", key, 623, 5, -1.5),
        # Not 625, which NumPy accepts, but then reads beyond the end of the key.
        ("MT19937", key[:-1], 3),
        ("MT19937", key[:0], 3),
        ("PCG64", key, 3),
        ("mt19937", key, 3),
    ):
        g.case("set_state", restore, *state)
        g.case("set_state", restore, *state, bits="PCG64")

    def snapshot(bits, seed, n, legacy):
        rng = make(bits, seed, False)
        rng.standard_normal(n)
        state = rng.get_state(legacy=legacy)
        if isinstance(state, tuple):
            return state[0], words(state)
        assert state["bit_generator"] == bits
        return bits, state["has_gauss"], float(state["gauss"])

    for bits in BITS:
        for n in (0, 1, 2, 500):
            for legacy in (True, False):
                g.case("get_state", snapshot, bits, 1, n, legacy)


def matlib():
    def run(method, size, seed):
        # Undo the change of the global state.
        old = np.random.get_state()
        np.random.seed(seed)
        try:
            made = getattr(numpy.matlib, method)(*(() if size is None else (size,)))
            return np.asarray(made)
        finally:
            np.random.set_state(old)

    for method in ("rand", "randn"):
        for seed, size in enumerate(
            (None, (), (3,), (2, 3), (1, 1), (0, 3), (0,), (2, 1, 3), (1, 1, 1), (1, 4, 1),
             (2, 2, 2), (1, 0, 3), (2, 0, 3), (1, 2, 1, 2))
        ):
            g.case("matlib", run, method, size, seed=seed)


distributions()
randint()
random_integers()
choice()
arrays()
vectors()
numpy_tests()
seeds()
states()
matlib()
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


def stream(method, /, *params, dtype=None):
    """1000 values in three parts, so that the variate that is left over matters."""
    options = {} if dtype is None else {"dtype": np.dtype(dtype)}
    for i, bits in enumerate(("MT19937", "PCG64")):
        rng = make(bits, 1000 + i, False)
        draw = getattr(rng, method)
        out = element_bits(np.concatenate([draw(*params, size=n, **options) for n in (1, 3, 996)]))
        has_gauss, gauss = left_over(rng)
        records.append({
            "name": method,
            "bits": bits,
            "seed": 1000 + i,
            "params": [float(p) for p in params],
            "dtype": np.dtype(dtype).name if dtype is not None else None,
            "head": raw(out[:8]),
            "hash": digest(out),
            "has_gauss": has_gauss,
            "gauss": raw([gauss]),
            "next": f"{int(rng._bit_generator.random_raw()):x}",
        })


for method in ("random_sample", "standard_normal", "standard_exponential", "tomaxint"):
    stream(method)
for dt in "bBhHiIlL":
    dt = np.dtype(dt)
    for low, high in ((0, 100), (0, 2 ** (8 * dt.itemsize - 1) - 1), (3, 67), (0, 65)):
        stream("randint", low, high, dtype=dt)
stream("randint", 0, 2, dtype=bool)
stream("randint", -(2**62), 2**62, dtype=np.int64)
stream("randint", 0, 2**32, dtype=np.uint32)
stream("randint", 0, 2**32, dtype=np.int64)
for method, params in (
    ("standard_gamma", ((0.0,), (0.3,), (1.0,), (2.5,), (100.0,))),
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
    ("vonmises", ((0.5, 1e-9), (0.5, 0.1), (1.0, 4.0), (-3.0, 1e6))),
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
golden.write_records("random", "randomstate_streams", records)
