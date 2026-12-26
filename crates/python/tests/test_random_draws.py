"""`numpy.random.Generator` and `RandomState`: every method with random parameters draws the bits
that NumPy draws, and leaves the same state behind."""

import random

import pytest

from conftest import compiled, lines, same, same_line

compiled("numpy.random")


def draw(owner, engine, seed, calls):
    """The results of some calls and the state after them. Arrays are ("array", values, dtype,
    order) in the arguments."""
    def made(x):
        if isinstance(x, tuple) and x and x[0] == "array":
            values, dtype, order = x[1:]
            return np.array(values, dtype=dtype, order=order)
        if isinstance(x, tuple) and x and x[0] == "strided":
            return np.array(x[1])[::2]
        return x

    rng = getattr(np.random, owner)(getattr(np.random, engine)(seed))
    results = []
    for name, args, kwargs in calls:
        arguments = [made(x) for x in args]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = getattr(rng, name)(*arguments, **{k: made(v) for k, v in kwargs.items()})
            except Exception as e:
                result = type(e).__name__, str(e)
        results.append((name, result, [(w.category.__name__, str(w.message)) for w in caught]))
    state = rng._bit_generator.state
    return results, state, rng.get_state(legacy=False) if owner == "RandomState" else None


ENGINES = ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"]


def positive(r):
    return r.choice([r.uniform(0.01, 1), r.uniform(1, 20), 1.0, r.randint(1, 40), 10 ** r.uniform(-5, 5)])


def anything(r):
    return r.choice([r.uniform(-5, 5), 0.0, r.randint(-9, 9), r.uniform(-1e6, 1e6)])


def probability(r):
    return r.choice([r.uniform(0.001, 1), r.uniform(0.001, 1), 0.5, 0.3333, 0.9])


def number(r):
    return r.choice([r.randint(0, 5), r.randint(0, 60), r.randint(0, 100000)])


def inner(r):
    return r.uniform(0.001, 0.999)


def above_one(r):
    return r.choice([r.uniform(1.01, 3), r.uniform(1.5, 20)])


def edge(r):
    """Values that most methods refuse."""
    return r.choice([0.0, -0.0, -1.0, float("nan"), float("inf"), -3, 0, 2, "a", 1e300, 1j, 2**63, True])


def huge(x):
    """Whether legacy methods never find a number for one of these parameters."""
    return any(map(huge, x)) if isinstance(x, list) else isinstance(x, (int, float)) and x > 1e7


CONTINUOUS = {
    "beta": [positive, positive],
    "exponential": [positive],
    "gamma": [positive, positive],
    "standard_gamma": [positive],
    "f": [positive, positive],
    "noncentral_f": [positive, positive, positive],
    "chisquare": [positive],
    "noncentral_chisquare": [positive, positive],
    "standard_t": [positive],
    "vonmises": [anything, positive],
    "pareto": [positive],
    "weibull": [positive],
    "power": [positive],
    "laplace": [anything, positive],
    "gumbel": [anything, positive],
    "logistic": [anything, positive],
    "lognormal": [anything, inner],
    "normal": [anything, positive],
    "rayleigh": [positive],
    "wald": [positive, positive],
    "uniform": [anything, anything],
    "triangular": [anything, anything, anything],
}
DISCRETE = {
    "binomial": [number, probability],
    "negative_binomial": [positive, probability],
    "poisson": [positive],
    "zipf": [above_one],
    "geometric": [probability],
    "hypergeometric": [number, number, number],
    "logseries": [inner],
}
SIZES = [None, None, None, (), 1, 4, (3,), [2, 3], (0,), (2, 0, 3), (2, 1, 2)]


def parameters(r, kinds, odd):
    """Arguments for one call: numbers or arrays that can be broadcast, and a size."""
    shape = [r.randint(1, 3) for _ in range(r.randint(1, 3))]
    arrays = r.random() < 0.5
    args = []
    for kind in kinds:
        one = lambda: edge(r) if odd and r.random() < 0.3 else kind(r)  # noqa: B023
        if arrays and r.random() < 0.7:
            own = [n if r.random() < 0.7 else 1 for n in shape[r.randint(0, len(shape)) :]]

            def nest(own, one=one):
                return [nest(own[1:]) for _ in range(own[0])] if own else one()

            values = nest(own)
            integral = kind is number
            dtype = r.choice(["i8", "i4", "u2", ">i8"] if integral else [None, "f8", "f4", ">f8", "f2"])
            if odd or dtype == "f2":
                args.append(values)
            else:
                args.append(("array", values, dtype, r.choice("CF")))
        else:
            args.append(one())
    size = r.choice(SIZES)
    if arrays and r.random() < 0.5:
        size = r.choice([None, tuple(shape), (2, *shape), (1,)])
    return args, size


def calls_of(r, name, kinds, odd=False, n=12):
    calls = []
    for _ in range(n):
        args, size = parameters(r, kinds, odd)
        if name == "triangular" and not odd and r.random() < 0.8:
            numbers = sorted(r.uniform(-9, 9) for _ in range(3))
            args = [("array", [x], None, "C") if r.random() < 0.3 else x for x in numbers]
        if name in ("vonmises", "zipf") and huge(args):
            continue
        calls.append((name, args, {} if size is None and r.random() < 0.5 else {"size": size}))
    return calls


@pytest.mark.parametrize("owner", ["Generator", "RandomState"])
@pytest.mark.parametrize("name", [*CONTINUOUS, *DISCRETE])
def test_distributions(owner, name):
    kinds = (CONTINUOUS | DISCRETE)[name]
    r = random.Random(name)
    for i in range(14):
        engine = r.choice(ENGINES)
        same(draw, owner, engine, r.getrandbits(40), calls_of(r, name, kinds, odd=i % 3 == 2))


NO_PARAMETERS = {
    "Generator": ["standard_cauchy", "standard_normal", "standard_exponential", "random"],
    "RandomState": ["standard_cauchy", "standard_normal", "standard_exponential", "random",
                    "random_sample", "tomaxint"],
}


@pytest.mark.parametrize("owner", ["Generator", "RandomState"])
@pytest.mark.parametrize("engine", ENGINES)
def test_mixed(owner, engine):
    """All methods from one state, which includes the halves of numbers that are left over."""
    r = random.Random(engine)
    for _ in range(12):
        calls = []
        for name, kinds in (CONTINUOUS | DISCRETE).items():
            calls += calls_of(r, name, kinds, n=1)
        for name in NO_PARAMETERS[owner]:
            calls.append((name, [], {}))
            for size in r.sample(SIZES, 3):
                calls.append((name, [], {"size": size}))
        method = "integers" if owner == "Generator" else "randint"
        for dtype in ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "?"]:
            calls.append((method, [0, 2], {"dtype": dtype, "size": r.choice([None, 3, 7])}))
        r.shuffle(calls)
        same(draw, owner, engine, r.getrandbits(100), calls)


LIMITS = {"i1": (-128, 127), "u1": (0, 255), "i2": (-(2**15), 2**15 - 1), "u2": (0, 2**16 - 1),
          "i4": (-(2**31), 2**31 - 1), "u4": (0, 2**32 - 1), "i8": (-(2**63), 2**63 - 1),
          "u8": (0, 2**64 - 1), "?": (0, 1)}


@pytest.mark.parametrize("owner", ["Generator", "RandomState"])
@pytest.mark.parametrize("dtype", LIMITS)
def test_integers(owner, dtype):
    r = random.Random(dtype)
    lowest, highest = LIMITS[dtype]
    method = "integers" if owner == "Generator" else "randint"

    def limits():
        kind = r.random()
        if kind < 0.25:
            low, high = lowest, highest
        elif kind < 0.5:
            low = r.randint(lowest, highest)
            high = min(highest, low + r.choice([0, 1, 2, 5, 100, 2**32 - 1, 2**32]))
        else:
            low, high = sorted((r.randint(lowest, highest), r.randint(lowest, highest)))
        return low, high + (r.random() < 0.8)

    for _ in range(25):
        calls = []
        for _ in range(10):
            kwargs = {"dtype": dtype}
            if owner == "Generator" and r.random() < 0.4:
                kwargs["endpoint"] = True
            kind = r.random()
            if kind < 0.5:
                args = list(limits())
                kwargs["size"] = r.choice([None, 1, 5, (2, 3), (0,), ()])
            else:
                pairs = [limits() for _ in range(r.randint(1, 4))]
                low, high = map(list, zip(*pairs))
                args = [low, high]
                if kind < 0.6:
                    args = [min(low), high]
                elif kind < 0.7:
                    args = [low, max(high)]
                elif kind < 0.8:
                    args = [[[x] for x in low], high]
                if kind > 0.9:
                    kwargs["size"] = r.choice([len(low), (2, len(low)), (1,), (3, 5)])
            calls.append((method, args, kwargs))
        same(draw, owner, r.choice(ENGINES), r.getrandbits(40), calls)


@pytest.mark.parametrize("name", ["random", "standard_normal", "standard_exponential", "standard_gamma"])
def test_floats_and_out(name):
    def f(engine, name, seed, dtype, shape, order, method):
        rng = np.random.Generator(getattr(np.random, engine)(seed))
        args = [2.5] if name == "standard_gamma" else []
        kwargs = {"method": method} if method else {}
        results = [getattr(rng, name)(*args, dtype=dtype, size=size, **kwargs)
                   for size in (None, 3, (2, 5), (), 0)]
        out = np.zeros(shape, dtype=dtype, order=order)
        made = getattr(rng, name)(*args, dtype=dtype, out=out, **kwargs)
        results += [made is out, out]
        made = getattr(rng, name)(*args, dtype=dtype, out=out, size=shape, **kwargs)
        results += [made is out, out]
        return results, rng.bit_generator.state

    r = random.Random(name)
    for dtype in ["f4", "f8", "float32", "float64", "<f4", "d"]:
        for engine in ENGINES:
            for method in ["zig", "inv", None] if name == "standard_exponential" else [None]:
                same(f, engine, name, r.getrandbits(40), dtype, r.choice([(4,), (3, 2), (2, 0), ()]),
                     r.choice("CF"), method)


def test_float_parameters_as_arrays():
    def f(seed, dtype):
        rng = np.random.Generator(np.random.PCG64(seed))
        shape = np.array([[1.0, 2, 0], [3, 4, 0.5]])
        out = np.zeros((2, 3), dtype=dtype)
        made = rng.standard_gamma(shape, dtype=dtype, out=out)
        return (made is out, out, rng.standard_gamma(shape, dtype=dtype),
                rng.standard_gamma(shape.T, size=(4, 3, 2), dtype=dtype),
                rng.standard_gamma([2.0], dtype=dtype), rng.bit_generator.state)

    for seed in range(5):
        same(f, seed, "f4")
        same(f, seed, "f8")


def test_out_errors():
    def f(name, which):
        rng = np.random.Generator(np.random.PCG64(1))
        args = [2.5] if name == "standard_gamma" else []
        readonly = np.zeros(3)
        readonly.flags.writeable = False
        kwargs = [
            {"out": np.zeros(3), "dtype": "f4"}, {"out": np.zeros(3, "f4")}, {"out": np.zeros(3, ">f8")},
            {"out": np.zeros(6)[::2]}, {"out": np.zeros((3, 4))[:, :2]}, {"out": np.zeros(3), "size": 4},
            {"out": np.zeros(3), "size": (3,)}, {"out": np.zeros(3), "size": (3, 1)}, {"out": [1.0]},
            {"out": readonly}, {"dtype": "i4"}, {"dtype": int}, {"dtype": ">f8"}, {"dtype": ">f4"},
            {"dtype": "nonsense"}, {"dtype": None}, {"size": -1}, {"size": 2.5}, {"size": "a"},
            {"size": (2, -1)}, {"size": (2**40, 2**40)}, {"size": [1.5]}, {"out": np.zeros(0)},
            {"out": np.zeros(8, "u1")[1:].view(np.dtype("u1"))}, {"out": np.zeros((2, 3), order="F")},
        ][which]
        return getattr(rng, name)(*args, **kwargs), rng.bit_generator.state

    for name in ["random", "standard_normal", "standard_exponential", "standard_gamma"]:
        for which in range(25):
            same(f, name, which)


def test_saved_normal_variate():
    """`RandomState` makes two normal variates at once."""
    calls = [("standard_normal", [], {})] * 3 + [("get_state", [], {"legacy": False})]
    calls += [("normal", [1, 2], {}), ("standard_normal", [], {"size": 5}), ("standard_cauchy", [], {}),
              ("chisquare", [0.5], {}), ("randn", [], {}), ("randn", [2, 3], {}), ("seed", [3], {}),
              ("standard_normal", [], {}), ("get_state", [], {})]
    for seed in range(20):
        same(draw, "RandomState", "MT19937", seed, calls)


@pytest.mark.parametrize("method", ["__array__", "__float__"])
def test_saved_normal_variate_in_a_conversion(method):
    """The conversion of an argument can use or seed the generator that the numbers come from."""
    def f(name, method, seed, reseed):
        rng, seen = np.random.RandomState(seed), []

        def convert(self, dtype=None, copy=None):
            if reseed:
                rng.seed(5)
            seen.append(rng.standard_normal())
            return 0.75 if method == "__float__" else np.array([0.75, 0.5])

        value = type("Draws", (), {method: convert})()
        if name == "dirichlet" and method == "__float__":
            value = [value, 0.5]
        results = [rng.standard_normal()] if seed % 2 else []
        others = {"normal": [1.0], "negative_binomial": [0.5], "beta": [2.0]}.get(name, [])
        for _ in range(3):
            try:
                results.append(getattr(rng, name)(value, *others))
            except TypeError as error:  # `dirichlet` asks for the length first
                results.append(str(error))
        return results, seen, rng.standard_normal(), rng.get_state()

    for name in ["normal", "standard_gamma", "chisquare", "beta", "negative_binomial", "dirichlet"]:
        for seed in range(4):
            for reseed in (False, True):
                same(f, name, method, seed, reseed)


def test_multivariate():
    calls = {
        "multinomial": [
            [[20, [1 / 6] * 6], {}], [[20, [0.2, 0.3, 0.5]], {"size": 3}], [[0, [0.5, 0.5]], {"size": (2, 2)}],
            [[100, [1.0]], {}], [[100, [0.7, 0.0, 0.3]], {"size": 2}], [[100, [0.1, 0.1, 0.1]], {}],
            [[100, [0.5, 0.6]], {}], [[100, [0.5, 0.6, 0.1]], {}], [[-1, [0.5, 0.5]], {}],
            [[100, [-0.1, 0.5]], {}], [[100, [float("nan"), 0.5]], {}], [[100, []], {}],
            [[[10, 20], [0.2, 0.8]], {}], [[[[10], [20]], [[0.2, 0.8], [0.4, 0.6]]], {}],
            [[[10, 20], [0.2, 0.8]], {"size": (3, 2)}], [[[10, 20], [0.2, 0.8]], {"size": 3}],
            [[[10, -20], [0.2, 0.8]], {}], [[10, 0.5], {}], [[10, [[0.5, 0.5], [0.1, 0.9]]], {}],
            [[10, [[0.5, 0.7, 0.1], [0.1, 0.9, 0.0]]], {}], [["a", [0.5, 0.5]], {}], [[2.7, [0.5, 0.5]], {}],
            [[10, ("array", [0.5, 0.5], "f4", "C")], {}],
            [[10, [0.5, 0.5]], {"size": (0,)}], [[10, [0.5, 0.5]], {"size": (2, 0)}],
            [[10, ("strided", [0.5, 9, 0.5, 9])], {"size": 2}],
        ],
        "multivariate_hypergeometric": [
            [[[16, 8, 4], 6], {}], [[[16, 8, 4], 6], {"size": 3}], [[[16, 8, 4], 6], {"size": (2, 2)}],
            [[[16, 8, 4], 6], {"method": "count"}], [[[16, 8, 4], 26], {"method": "count", "size": 4}],
            [[[16, 8, 4], 28], {}], [[[16, 8, 4], 29], {}], [[[16, 8, 4], 0], {"size": 2}], [[[16, 8, 4], -1], {}],
            [[[16, -8, 4], 1], {}], [[[], 0], {}], [[[], 0], {"size": 3}], [[[], 1], {}], [[[[1, 2]], 1], {}],
            [[[16, 8, 4], 6], {"method": "x"}], [[[2**62, 2**62], 5], {}], [[[2**30, 5], 5], {}],
            [[[2**62, 2**62], 5], {"method": "count"}], [[[1.5, 2], 1], {}], [[[16, 8, 4], 6.5], {}],
            [[[16, 8, 4], 6], {"size": (0,)}], [[[5000, 300, 20, 1], 700], {"size": 6}],
            [[[2**40], 1], {"method": "count"}], [[5, 1], {}], [["a", 1], {}], [[[0, 0], 0], {"size": 2}],
            [[("array", [3, 4], "u1", "C"), 5], {}], [[[16, 8, 4], 27], {"size": 2, "method": "marginals"}],
        ],
        "dirichlet": [
            [[[1, 2, 3]], {}], [[[0.01, 0.02, 0.05]], {"size": 4}], [[[0.01, 0.02, 0]], {"size": 4}],
            [[[0.0, 0.0]], {"size": 2}], [[[1.0]], {}], [[[]], {}], [[[[1, 2]]], {}], [[[-1, 2]], {}],
            [[[float("nan"), 2]], {}], [[3.0], {}], [[[5, 5]], {"size": (2, 3)}], [[[5, 5]], {"size": (0,)}],
            [[("strided", [0.5, 9, 0.5, 9])], {"size": 2}], [["a"], {}], [[[1e-5, 1e-5]], {"size": 3}],
            [[("array", [1, 2], "i4", "C")], {}], [[[0.05, 0.05, 0.1]], {"size": (2, 2)}],
        ],
    }
    for owner in ["Generator", "RandomState"]:
        for name, cases in calls.items():
            if owner == "RandomState" and name == "multivariate_hypergeometric":
                continue
            for seed, (args, kwargs) in enumerate(cases):
                same(draw, owner, "MT19937", seed, [(name, args, kwargs)] * 2)
                same(draw, owner, "PCG64", seed, [(name, args, kwargs)] * 2)


SHUFFLED = [
    [], [1], [1, 2, 3, 4, 5], ["a", None, 2.5, (1,)], ("array", list(range(20)), "i8", "C"),
    ("array", list(range(20)), "u1", "C"), ("array", list(range(9)), "f2", "C"), ("array", [], None, "C"),
    ("array", [[1, 2, 3], [4, 5, 6]], "i4", "C"), ("array", [[1, 2, 3], [4, 5, 6]], "f8", "F"),
    ("array", [[[1, 2], [3, 4], [5, 6]], [[7, 8], [9, 10], [11, 12]]], ">i4", "C"),
    ("array", [["a", None], [1, 2], [3, 4]], "O", "C"), ("array", ["abc", "de", "f", "gh"], "U7", "C"),
    ("strided", list(range(30))), ("array", [(1, 2.5), (3, 4.5), (5, 6.5)], "i4,f8", "C"),
    ("array", ["abcdefghijklmnop", "b", "c"], "S33", "C"),
]


def test_shuffle_and_permutation():
    calls = []
    for x in SHUFFLED:
        for axis in [None, 0, 1, -1, 5, "a"]:
            kwargs = {} if axis is None else {"axis": axis}
            if isinstance(x, tuple) and x[1] and isinstance(x[1][0], list):
                # Permutations of these are below.
                calls += [(name, [x], kwargs) for name in ("shuffle", "permuted")]
                continue
            calls += [(name, [x], kwargs) for name in ("permutation", "shuffle", "permuted")]
    calls += [("permutation", [n], {}) for n in (0, 1, 10, 2**8, 1e3, "a", None, -3, 2.5, True, ())]
    calls += [("permutation", [5], {"axis": 1}), ("permuted", [5], {}), ("shuffle", [5], {}),
              ("permuted", [[1, 2, 3]], {"axis": None}), ("permutation", [("array", [[1, 2]], None, "C")], {"axis": 2}),
              ("shuffle", [(1, 2)], {}), ("shuffle", ["ab"], {}),
              ("shuffle", [{1: 2}], {}), ("shuffle", [{0: 1, 1: 2, 2: 3}], {})]
    for i, (name, args, kwargs) in enumerate(calls):
        same(draw, "Generator", ENGINES[i % 5], i, [(name, args, kwargs)] * 2)
        if name != "permuted":
            same(draw, "RandomState", ENGINES[i % 5], i, [(name, args, kwargs)] * 2)


def test_shuffle_in_place():
    def f(owner, seed, axis, dtype, order):
        rng = getattr(np.random, owner)(np.random.PCG64(seed))
        x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=dtype, order=order)
        view, plain = x[::-1], list(range(9))
        results = []
        kwargs = {} if owner == "RandomState" else {"axis": axis}
        for part in (x, view, x[0], x[:, 1], x[:0]):
            if part.ndim > axis:
                results.append(rng.shuffle(part, **kwargs))
        rng.shuffle(plain)
        results += [x, view, plain]
        if owner == "Generator":
            out = np.zeros((3, 3), dtype=dtype, order=order)
            results += [rng.permuted(x, axis=axis, out=out) is out, out, rng.permuted(x), x]
            results += [rng.permuted(x, axis=axis, out=x) is x, x]
        return results

    for seed in range(4):
        for dtype in ["i8", "f4", "O", "U3", "c16", ">u2"]:
            for order in "CF":
                same(f, "RandomState", seed, 0, dtype, order)
                same(f, "Generator", seed, seed % 2, dtype, order)


def test_permuted_errors():
    def f(which):
        rng = np.random.Generator(np.random.PCG64(which))
        x = np.array([[1, 2, 3], [4, 5, 6]])
        readonly = np.zeros((2, 3), "i8")
        readonly.flags.writeable = False
        kwargs = [{"out": np.zeros(3)}, {"out": [1]}, {"out": readonly}, {"out": np.zeros((2, 3), "i4")},
                  {"axis": 2}, {"axis": 1.5}, {"out": np.zeros((2, 3)), "axis": 1},
                  {"out": np.zeros((2, 3), "c16"), "axis": 0}, {"axis": -1, "out": x}][which]
        return rng.permuted(x, **kwargs)

    for which in range(9):
        same(f, which)


def test_bytes():
    calls = [("bytes", [n], {}) for n in (0, 1, 2, 3, 4, 5, 17, -1, -5, -6, "a", None, 2.7)]
    for owner in ["Generator", "RandomState"]:
        for engine in ENGINES:
            for call in calls:
                same(draw, owner, engine, 5, [call, ("random", [], {})])


def test_global_functions():
    def f(seed):
        r = np.random
        r.seed(seed)
        results = [r.rand(), r.rand(2, 3), r.randn(3), r.random(), r.random_sample(3), r.sample(2), r.ranf((2,)),
                   r.randint(5), r.randint(3, 9, 4), r.beta(1, 2), r.standard_normal(), r.get_state(),
                   r.bytes(5), r.get_state(legacy=False)]
        state = r.get_state()
        results += [r.normal(size=3), r.set_state(state), r.normal(size=3)]
        old = r.mtrand._rand._bit_generator
        new = np.random.PCG64(seed)
        r.set_bit_generator(new)
        results += [r.get_bit_generator() is new, r.random(), r.seed(5), r.random(), r.seed(), new is
                    r.get_bit_generator()]
        r.set_bit_generator(old)
        return results + [r.get_bit_generator() is old, r.random()]

    for seed in (0, 1, [1, 2, 3], 2**32 - 1):
        same(f, seed)


OTHER = r"""
g.permutation(x), g.random()
g.permutation(x, axis=1), g.random()
g.permutation(x.T, axis=-2), g.random()
r.permutation(x), r.random()
r.permutation([[1, 2], [3, 4]]), r.random()
g.choice([5, 6, 7, 8], 2, axis=1)
r.choice([5, 6, 7, 8]), r.choice([5, 6, 7, 8], 3), r.choice(["a", "bc"]), r.random()
r.choice([5, 6, 7, 8], ()), r.choice([5, 6, 7, 8], (2, 2), False), r.choice([5, 6], 1, False, [0.1, 0.9])
r.choice([5, 6, 7, 8], (2, 2), True, [0.1, 0.2, 0.3, 0.4]), r.random()
r.choice(np.array([None, (1, 2), "a"]), ())

g.multinomial(10, np.array([0.4, 0.7, 0.1], "f4"))
g.multinomial(10, np.array([[0.4, 0.7, 0.1]], "f2"))
g.multinomial(10, np.array([0.4, 0.60004, 0.1], "f4"))
g.multinomial(10, np.array([0.5, 0.50001, 0.0], "f4"))
r.multinomial(10, np.array([0.5, 0.50001, 0.0], "f4"))

# late: needs Y3 (Y3 is there, but the method take is not)
g.choice([5, 6, 7, 8]), g.choice([5, 6, 7, 8], 3), g.choice(x, 2), g.choice(x, (2, 2), axis=1), g.random()
g.choice([5, 6, 7, 8], ()), g.choice(["a", "bc"]), g.choice(x), g.choice(x, axis=1, size=1), g.random()
g.choice([5, 6, 7, 8], (2, 2), replace=False), g.choice(x, 2, False, [0.2, 0.3, 0.5])
g.choice([5, 6, 7, 8], 2, True, [0.1, 0.2, 0.3, 0.4]), g.choice(x, 2, False, shuffle=False)
g.choice([], 0), r.choice([], 0)
g.choice(np.array([["a", None], [1, 2]]), ())

g.permutation(np.array([["a", None], [1, 2], [3, 4]]), axis=1)
g.permuted([1, None, "a"], out=np.array([None] * 3))
g.beta(None, 1)
g.beta([None], 1)
g.beta(2**70, 1)
g.beta([1, 2**70], 1)
g.integers([1, 2**70], 2**71)
g.binomial([1, 2**70], 0.5)
r.beta(None, 1)
g.uniform([0, -2**70], 1)
g.triangular(None, 1, 2)
g.standard_gamma([1, 2**70], dtype="f4")
RandomState([None])
"""


@lines(OTHER)
def test_other_packages(line, late):
    """Methods whose results come from indexing or sums."""
    setup = "from random_setup import names ;; globals().update(names(np)) ;; x = np.arange(12).reshape(3, 4) ;; "
    same_line(setup + line, late)


@lines(r"""
g.multivariate_normal([[1, 2]], [[2, 1], [1, 2]])
g.multivariate_normal([1, 2], [2, 1])
g.multivariate_normal([1, 2], [[2, 1]])
g.multivariate_normal([1, 2, 3], [[2, 1], [1, 2]])
g.multivariate_normal([1, 2], [[2, 1], [1, 2]], method="x")
g.multivariate_normal([1, 2], [[2, 1], [1, 2]], method=[])
g.multivariate_normal([1, 2j], [[2, 1], [1, 2]])
g.multivariate_normal([1, 2], [[2, 1], [1, 2j]])
g.multivariate_normal([1, 2], [[2, 1], [1, 2]], None, "warn", 1e-8, "svd")
g.multivariate_normal([1, 2], [[2, 1], [1, 2]], 2.5)
g.multivariate_normal([1, 2], [[2, 1], [1, 2]], "ab")
g.multivariate_normal([1, 2], [[2, 1], [1, 2]], -1)
r.multivariate_normal([[1, 2]], [[2, 1], [1, 2]])
r.multivariate_normal([1, 2], [2, 1])
r.multivariate_normal([1, 2, 3], [[2, 1], [1, 2]])
""")
def test_multivariate_normal_arguments(line, late):
    same_line("from random_setup import names ;; globals().update(names(np)) ;; " + line, late)


@lines(r"""
(g.multivariate_normal([1, 2], [[2, 1], [1, 2]])).round(10), g.random()
(g.multivariate_normal([1, 2], [[2, 1], [1, 2]], 3)).round(10), g.random()
(g.multivariate_normal([1, 2], [[2, 1], [1, 2]], (2, 2), method="eigh")).round(10), g.random()
(g.multivariate_normal([1, 2], [[2, 1], [1, 2]], [2, 0], method="cholesky")).round(10), g.random()
(g.multivariate_normal([1, 2, 3], [[2, 1, 0], [1, 2, 0.5], [0, 0.5, 1]], 4, "raise", 1e-5)).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]])).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], method="eigh")).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], check_valid="raise")).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], check_valid="raise", method="eigh")).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], check_valid="ignore")).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], check_valid="ignore", method="eigh")).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], method="cholesky")).round(10)
(g.multivariate_normal([1, 2], [[1, 2], [2, 1]], check_valid="other")).round(10)
(r.multivariate_normal([1, 2], [[2, 1], [1, 2]])).round(10), r.random()
(r.multivariate_normal([1, 2], [[2, 1], [1, 2]], 3)).round(10), r.random()
(r.multivariate_normal([1, 2, 3], [[2, 1, 0], [1, 2, 0.5], [0, 0.5, 1]], (4, 1))).round(10)
(r.multivariate_normal([1, 2], [[1, 2], [2, 1]])).round(10)
(r.multivariate_normal([1, 2], [[1, 2], [2, 1]], None, "raise")).round(10)
(r.multivariate_normal([1, 2], [[1, 2], [2, 1]], None, "ignore")).round(10)
(r.multivariate_normal([1, 2], [[1, 2], [2, 1]], None, "other")).round(10)
""")
def test_multivariate_normal(line, late):
    """The last digits of the results depend on the library for linear algebra."""
    same_line("from random_setup import names ;; globals().update(names(np)) ;; " + line, late)


def test_choice():
    """Samples of a range, by all methods."""
    r = random.Random(5)
    calls = [
        [[5], {}], [[5, 3], {}], [[5, (2, 2)], {}], [[5, ()], {}], [[5, 0], {}], [[0, 0], {}], [[0], {}], [[-1], {}],
        [[-1, 0], {}], [[5, -1], {}], [[5, (2, -1)], {}], [[5, 6, False], {}], [[5, 5, False], {}], [[5, -1, False], {}],
        [[5, 0, False], {}], [[0, 0, False], {}], [[5, (2, 2), False], {}], [[5, None, False], {}], [[5, (), False], {}],
        [[20000, 500, False], {}], [[20000, 300, False], {}], [[20000, 1500, False], {}], [[10000, 10000, False], {}],
        [[20000, 20000, False], {}], [[2**40, 50, False], {}], [[2**40, 3], {}], [[2**63 - 1, 3], {}], [[2**70, 3], {}],
        [["abc"], {}], [[2.5], {}], [[None], {}], [[[]], {}], [[5, 2.5], {}], [[5, "a"], {}],
        [[3, 2, True, [0.2, 0.3, 0.5]], {}], [[3, None, True, [0.2, 0.3, 0.5]], {}], [[3, 2, False, [0.2, 0.3, 0.5]], {}],
        [[3, 3, False, [0.2, 0.3, 0.5]], {}], [[3, (3, 1), False, [0.2, 0.3, 0.5]], {}], [[3, 3, False, [0.0, 0.5, 0.5]], {}],
        [[3, 2, False, [0.0, 0.5, 0.5]], {}], [[3, 2, True, [0.2, 0.3, 0.6]], {}], [[3, 2, True, [0.2, 0.8]], {}],
        [[3, 2, True, [[0.2, 0.3, 0.5]]], {}], [[3, 2, True, [-0.5, 1.0, 0.5]], {}], [[3, 2, True, [float("nan"), 1, 0]], {}],
        [[3, 2, True, 1.0], {}], [[3, 2, True, "a"], {}], [[3, 2, True, []], {}], [[0, 0, True, []], {}],
        [[3, 2, True, ("array", [0.2, 0.3, 0.5], "f4", "C")], {}], [[3, 2, True, ("array", [0.2, 0.3, 0.5005], "f4", "C")], {}],
        [[3, 2, True, ("array", [0.2, 0.3, 0.50004], "f8", "C")], {}], [[3, 2, True, [0.2, 0.3, 0.50000001]], {}],
        [[3, 2, True, [0, 1, 0]], {}], [[3, 2, True, [0.0, 0.0, 1.0]], {}], [[3, 2, True, [1e-300, 0.0, 1.0]], {}],
        [[1000, 900, False, [0.001] * 1000], {}], [[4, 3, False, [0.97, 0.01, 0.01, 0.01]], {}], [[3, 2, "x"], {}],
    ]
    calls = [(args, kwargs) for args, kwargs in calls]
    for shuffle in (True, False):
        for n, size in [(20000, 1500), (20000, 300), (50, 20), (10001, 201), (10001, 200), (7, 7), (1, 1)]:
            calls.append(([n, size, False], {"shuffle": shuffle}))
    for args, kwargs in calls:
        for owner in ("Generator", "RandomState"):
            if owner == "RandomState" and (kwargs or args[1:] and args[0] in (2**40,)):
                continue  # these would need as many numbers as there are
            for engine in ("PCG64", "MT19937"):
                same(draw, owner, engine, r.getrandbits(40), [("choice", args, kwargs), ("random", [], {})])
    same(draw, "Generator", "PCG64", 1, [("choice", [5, 3], {"axis": axis}) for axis in (0, 1, "a", None)])
