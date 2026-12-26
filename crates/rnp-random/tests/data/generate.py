"""Writes the *.txt files of this directory with NumPy 2.5.3 on x86-64 Linux.

    python generate.py

The *.csv files are copies of those in numpy/random/tests/data. One line of the
*.txt files is one case. Most end with a digest of everything that was drawn
and of the state afterwards, and the first few values in plain text.
"""

import ctypes
import itertools
import math
import os
import struct

import numpy as np
from numpy.random import (
    MT19937, PCG64, PCG64DXSM, SFC64, Generator, Philox, RandomState, SeedSequence,
)

assert np.__version__ == "2.5.3"
HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {"mt19937": MT19937, "pcg64": PCG64, "pcg64dxsm": PCG64DXSM, "philox": Philox, "sfc64": SFC64}
MASK = 2**64 - 1
ERRORS = (ValueError, OverflowError)
nan, inf = math.nan, math.inf


def digest(words):
    h = 0
    for w in words:
        h = ((h ^ (int(w) & MASK)) * 0x9E3779B97F4A7C15) & MASK
        h ^= h >> 32
    return f"{h:016x}"


def bits(values):
    """The bit patterns of an array as integers, with a single kind of NaN."""
    a = np.array(values).ravel()
    if a.dtype.kind == "f":
        a[np.isnan(a)] = nan
        a = a.view(f"u{a.itemsize}")
    return a.astype(object)


def text(*args):
    """Arguments separated by commas; '-' if there are none."""
    plain = (int(a) if isinstance(a, np.bool) else a.item() if isinstance(a, np.generic) else a for a in args)
    return ",".join(map(str, plain)) or "-"


def raw(bit_generator):
    return [bit_generator.random_raw()]


def write(name, lines):
    with open(os.path.join(HERE, name), "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


# --- bit generators ----------------------------------------------------------

def state_words(state):
    name, inner = state["bit_generator"], state["state"]
    if name == "MT19937":
        return [*inner["key"], inner["pos"]]
    if name == "Philox":
        words = [*inner["counter"], *inner["key"], *state["buffer"], state["buffer_pos"]]
    elif name == "SFC64":
        words = list(inner["state"])
    else:
        words = [w for v in (inner["state"], inner["inc"]) for w in (v >> 64, v & MASK)]
    return words + [state["has_uint32"], state["uinteger"]]


def mixed_draws(bg, n=400):
    """Alternates between the functions of bitgen_t to exercise their buffers."""
    f, p = bg.ctypes, bg.ctypes.state
    for i in range(n):
        yield from (f.next_uint32(p), f.next_uint64(p), f.next_uint32(p), f.next_uint32(p))
        yield struct.unpack("<Q", struct.pack("<d", f.next_double(p)))[0]


def streams():
    seeds = [0, 1, 12345, 2**32 - 1, 2**32, 2**64 + 7, 3**200, [0], [1, 2, 3], [2**40, 0, 5], [7] * 9]

    def line(name, seed, op, arg, bg):
        words = [*state_words(bg.state), *mixed_draws(bg), *state_words(bg.state)]
        return " ".join([name, text(*seed) if isinstance(seed, list) else str(seed), op, arg, digest(words)])

    for (name, kind), seed in itertools.product(KINDS.items(), seeds):
        yield line(name, seed, "seed", "-", kind(seed))
        if seed not in (12345, [1, 2, 3]):
            continue
        for used, jumps in ((0, 1), (3, 1), (3, 2), (4, 5)):
            if name != "sfc64":
                bg = kind(seed)
                bg.ctypes.next_uint32(bg.ctypes.state)
                bg.random_raw(used)
                yield line(name, seed, "jumped", f"{used},{jumps}", bg.jumped(jumps))
        for delta in (0, 1, 2, 3, 4, 5, 1000, 2**64 + 3, 2**127 + 9, 2**200 + 1, -1):
            if name in ("pcg64", "pcg64dxsm", "philox"):
                bg = kind(seed)
                bg.ctypes.next_uint32(bg.ctypes.state)
                bg.advance(delta)
                yield line(name, seed, "advance", str(delta % 2**(256 if name == "philox" else 128)), bg)
    for op, seed in (
        *(("legacy", s) for s in (0, 1, 5489, 2**32 - 1)), *(("legacy_array", s) for s in ([0], [1, 2, 3], [2**32 - 1] * 5)),
        *(("legacy_range", s) for s in (623, 624, 625, 1300)),
    ):
        bg = RandomState(range(seed) if op == "legacy_range" else seed)._bit_generator
        yield line("mt19937", seed, op, "-", bg)


def seed_sequences():
    for entropy, key, size in (
        (0, (), 4), (42, (), 4), (42 << 32, (), 4), (42, (0,), 4), (5**100, (), 4), ([], (), 4),
        ([1, 2, 3], (7,), 4), ([1, 2**32, 3], (2**33, 1), 4), (range(20), (), 4), (range(20), (3, 4, 5), 8),
        (7, (), 5), (1, (2,), 16), (range(3), range(30), 6),
    ):
        seq = SeedSequence(entropy, spawn_key=key, pool_size=size)
        values = [entropy] if isinstance(entropy, int) else entropy
        states = [digest(seq.generate_state(n, t)) for t in (np.uint32, np.uint64) for n in (1, 8, 101)]
        yield " ".join([text(*values), text(*key), str(size), text(*seq.pool), *states])


# --- distributions -----------------------------------------------------------

COMMON = {
    "random": [()],
    "standard_normal": [()],
    "standard_exponential": [()],
    "standard_cauchy": [()],
    "standard_gamma": [(0.0,), (0.02,), (0.7,), (1.0,), (1.01,), (5.5,), (1e6,), (-1.0,), (nan,)],
    "gamma": [(2.5, 3.0), (0.4, 0.0), (-1.0, 1.0), (1.0, -1.0)],
    "exponential": [(2.5,), (0.0,), (-0.5,), (nan,)],
    "normal": [(-3.0, 2.5), (1.0, 0.0), (inf, 1.0), (0.0, -1.0)],
    "lognormal": [(0.5, 0.25), (1.0, 40.0), (0.0, -1.0)],
    "beta": [(0.5, 0.5), (1.0, 1.0), (3.0, 2.0), (0.01, 20.0), (1e-3, 2e-3), (0.0, 1.0), (1.0, nan)],
    "chisquare": [(1.0,), (50.0,), (0.0,)],
    "f": [(3.0, 7.0), (0.5, 100.0), (0.0, 1.0), (1.0, -1.0)],
    "pareto": [(2.5,), (0.0,)],
    "weibull": [(1.5,), (0.1,), (0.0,), (-1.0,)],
    "power": [(0.5,), (6.0,), (0.0,)],
    "laplace": [(1.0, 2.0), (0.0, -1.0)],
    "gumbel": [(1.0, 2.0), (0.0, -1.0)],
    "logistic": [(1.0, 2.0), (0.0, -1.0)],
    "rayleigh": [(3.0,), (-1.0,)],
    "standard_t": [(3.5,), (0.0,)],
    "noncentral_chisquare": [(0.5, 2.0), (1.0, 3.0), (6.0, 2.5), (3.0, 0.0), (2.0, nan), (0.0, 1.0), (1.0, -1.0)],
    "noncentral_f": [(3.0, 5.0, 2.0), (0.5, 4.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, -1.0)],
    "wald": [(3.0, 2.0), (1e5, 0.1), (0.0, 1.0), (1.0, 0.0)],
    "vonmises": [(1.0, 0.0), (0.5, 1e-9), (0.5, 3e-6), (-3.0, 4.0), (3.0, 150.0), (2.0, 5e6), (0.0, nan), (0.0, -1.0)],
    "triangular": [(0.0, 3.0, 10.0), (-2.0, -2.0, 1.0), (1.0, 0.0, 2.0), (0.0, 3.0, 2.0), (1.0, 1.0, 1.0)],
    "uniform": [(-1.5, 7.25), (3.0, 3.0), (2.0, 1.0), (0.0, inf), (-1.5e308, 1.5e308)],
    "poisson": [(0.0,), (0.5,), (9.99,), (10.0,), (50.5,), (1e6,), (1e17,), (-1.0,), (nan,), (1e19,)],
    "geometric": [(1.0,), (0.5,), (0.3,), (0.05,), (1e-10,), (1e-30,), (0.0,), (1.5,)],
    "zipf": [(1.05,), (2.0,), (4.5,), (30.0,), (1.0,), (nan,)],
    "logseries": [(0.0,), (0.05,), (0.6,), (0.97,), (0.99999,), (1.0,), (-0.1,)],
    "negative_binomial": [(5.0, 0.3), (0.3, 0.02), (1e5, 0.5), (3.0, 1.0), (0.0, 0.5), (1.0, 1.5)],
    "binomial": [(10, 0.3), (10, 0.8), (100, 0.4), (100, 0.9), (0, 0.5), (7, 0.0), (7, 1.0), (10**9, 0.3), (10**15, 1e-14),
                 (61, 0.5), (3000, 0.5), (10**17, 0.7), (-1, 0.5), (5, -0.5), (5, nan)],
    "hypergeometric": [(10, 5, 3), (50, 60, 40), (15, 3, 17), (3, 15, 17), (10**6, 10**4, 10**5), (10**6, 10**4, 1009999), (5, 0, 4),
                       (0, 5, 4), (100, 9000, 3000), (-1, 5, 1), (5, -1, 1), (5, 5, 11), (5, 5, -1)],
}
GENERATOR = {
    "random_f32": [()], "standard_normal_f32": [()], "standard_exponential_f32": [()],
    "standard_exponential_inv": [()], "standard_exponential_inv_f32": [()],
    "standard_gamma_f32": [(0.0,), (0.7,), (1.0,), (1.01,), (5.5,), (-1.0,)],
    "beta": [(1e-200, 1e-200), (1e-110, 3e-110)],
    "zipf": [(1025.0,), (inf,)],
    "negative_binomial": [(1.0, 0.0), (1e18, 1e-3), (nan, 0.5)],
    "hypergeometric": [(5, 5, 0), (10**9, 1, 1)],
}
LEGACY = {
    "tomaxint": [()],
    "negative_binomial": [(1.0, 0.0)],
    "hypergeometric": [(5, 5, 0), (10**12, 10**13, 10**11)],
}
# The rare branches of the ziggurat need many draws.
MANY = {"standard_normal", "standard_exponential", "standard_normal_f32", "standard_exponential_f32"}
# Neither the C library nor the compiler can influence these.
EXACT = {"random", "random_f32", "uniform", "triangular", "tomaxint"}


def draw(rng, name, args, n):
    if name.endswith("_f32"):
        kwargs = {"dtype": np.float32}
        if "_inv" in name:
            kwargs["method"] = "inv"
        return getattr(rng, name.removesuffix("_f32").removesuffix("_inv"))(*args, size=n, **kwargs)
    if name == "standard_exponential_inv":
        return rng.standard_exponential(n, method="inv")
    return getattr(rng, name)(*args, size=n)


def distributions():
    yield "libm " + math_library()
    seed = 0
    for api, special in (("Generator", GENERATOR), ("RandomState", LEGACY)):
        names = [*COMMON, *(n for n in special if n not in COMMON)]
        for name, args in ((n, a) for n in names for a in COMMON.get(n, []) + special.get(n, [])):
            seed += 1
            n = 100_000 if name in MANY and api == "Generator" else 10_000
            kind = list(KINDS)[seed % 5] if api == "Generator" else "mt19937"
            rng = Generator(KINDS[kind](seed)) if api == "Generator" else RandomState(seed)
            head = " ".join([api, kind, str(seed), name, text(*args), str(n)])
            try:
                values = draw(rng, name, args, n)
            except ERRORS as e:
                yield f"{head} ! {type(e).__name__} {e}"
                continue
            tail = raw(rng.bit_generator if api == "Generator" else rng._bit_generator)
            if api == "RandomState":
                state = rng.get_state(legacy=False)
                tail += [state["has_gauss"], *bits([state["gauss"]])]
            exact = "exact" if name in EXACT else "libm"
            yield f"{head} {exact} {digest([*bits(values), *tail])} {text(*values[:3])}"


def math_library():
    """Identifies the functions of the C library that the distributions call."""
    lib = ctypes.CDLL("libm.so.6")

    def function(name, real, arity):
        f = lib[name]
        f.argtypes, f.restype = [real] * arity, real
        return f

    words = []
    for suffix, real, code in (("", ctypes.c_double, "<Q<d"), ("f", ctypes.c_float, "<I<f")):
        f = {n: function(n + suffix, real, 1) for n in ("exp", "log", "log1p", "expm1", "sin", "cos", "tan", "acos")}
        power = function("pow" + suffix, real, 2)
        for i in range(1, 1000):
            x = i / 64
            for y in (f["exp"](-x), f["log"](x), f["log1p"](-i / 1000), f["expm1"](x), f["sin"](x), f["cos"](x), f["tan"](x),
                      f["acos"](i / 1000), power(x, 0.3), power(i / 1000, 7.7), power(2.0, x)):
                words.append(struct.unpack(code[:2], struct.pack(code[2:], y))[0])
    return digest(words)


# --- integers, permutations, samples and multivariate distributions ----------

def weights(n):
    """Reproducible probabilities, some of them zero."""
    w = (np.arange(n) * 7919 + 3) % 101 % 30.0
    return w / w.sum()


def sampling():
    seed = 1000

    def case(name, args, function, exact=True):
        nonlocal seed
        for api in ("Generator", "RandomState"):
            seed += 1
            kind = list(KINDS)[seed % 5]
            bg = KINDS[kind](seed)
            head = f"{api} {kind} {seed} {name} {' '.join(args)}"
            try:
                values = function(Generator(bg) if api == "Generator" else RandomState(bg), api == "RandomState")
            except NotImplementedError:
                continue
            except ERRORS as e:
                yield f"{head} ! {type(e).__name__} {e}"
                continue
            values = np.asarray(values)
            yield f"{head} {'exact' if exact else 'libm'} {digest([*bits(values), *raw(bg)])} {text(*values.ravel()[:3])}"

    def integers(low, high, size, dtype):
        """Both bounds are inclusive."""
        return lambda rng, legacy: (
            rng.randint(low, high + 1, size, dtype) if legacy else rng.integers(low, high, size, dtype, endpoint=True))

    for dtype in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        info = np.iinfo(dtype) if dtype != "bool" else None
        lo, hi = (info.min, info.max) if info else (0, 1)
        ranges = [(lo, hi), (lo, hi - 1), (0, 0), (0, 1), (hi, hi)]
        ranges += [r for r in ((3, 100), (0, 127), (0, 128), (-100, 27), (0, 1000), (0, 2**32 - 1), (0, 2**32), (-5, 2**40), (0, 2**63))
                   if lo <= r[0] and r[1] < hi]
        for r in ranges:
            yield from case("integers", [dtype, text(*r)], integers(*r, 1000, dtype))
        low = [max(lo, v) for v in (0, 5, -7, lo, hi)] if info else [0, 0, 1]
        high = [min(hi, v) for v in (3, 260, 7, hi, hi)] if info else [0, 1, 1]
        arrays = [np.array(bound * 200, object) for bound in (low, high)]
        yield from case("integers_array", [dtype, text(*low), text(*high)], integers(*arrays, None, dtype))
    for length in (0, 1, 3, 4, 5, 18):
        yield from case("bytes", [str(length)], lambda rng, _: np.frombuffer(rng.bytes(length), np.uint8))
    for n in (0, 1, 2, 7, 1000):
        yield from case("permutation", [str(n)], lambda rng, _: rng.permutation(n))
        yield from case("shuffle", [str(n)], lambda rng, _: shuffled(rng, n))

    def choice(pop, size, replace, p, shuffle):
        def f(rng, legacy):
            if legacy:
                return unsupported() if not shuffle else rng.choice(pop, size, replace, weights(pop) if p else None)
            return rng.choice(pop, size, replace, weights(pop) if p else None, shuffle=shuffle)
        return f

    for args in (
        (10, 1000, True, False, True), (10, 1000, True, True, True), (1, 5, True, False, True), (0, 0, True, False, True), (0, 1, True, False, True),
        (10, 10, False, False, True), (10, 10, False, False, False), (10, 4, False, False, True), (10, 4, False, False, False),
        # The algorithm changes at 1/50 or, without shuffling, 1/20 of a population of more than 10000.
        *((12000, size, False, False, True) for size in (100, 240, 241, 5000)), *((12000, size, False, False, False) for size in (100, 600, 601, 5000)),
        (10000, 501, False, False, True), (10001, 501, False, False, True),
        (10**7, 50, False, False, True), (10**7, 50, False, False, False), (300, 100, False, True, True), (300, 280, False, True, True),
        (300, 299, False, True, True), (5, 6, False, False, True), (5, 6, False, True, True),
    ):
        yield from case("choice", [text(*(int(a) for a in args))], choice(*args))

    for n, pvals, rows in ((20, [1 / 6] * 6, 300), (100, [0.1, 0.2, 0.7], 300), (10**6, [0.5, 0.0, 0.25, 0.25], 300), (5, [1.0, 0.0], 3), (0, [0.5, 0.5], 3),
                           (7, [0.3], 3), (-1, [0.5, 0.5], 1), (5, [0.6, 0.6, 0.1], 1), (5, [-0.1, 0.5], 1), (5, [0.1, nan], 1)):
        yield from case("multinomial", [str(n), text(*pvals), str(rows)], lambda rng, _: rng.multinomial(n, pvals, rows), exact=False)

    def hypergeometric(colors, nsample, method, rows):
        return lambda rng, legacy: unsupported() if legacy else rng.multivariate_hypergeometric(colors, nsample, rows, method=method)

    for method, (colors, nsample, rows) in itertools.product(("marginals", "count"), (
            ([20, 30, 50], 10, 300), ([20, 30, 50], 80, 300), ([8, 0, 3, 5], 16, 3), ([4, 4], 0, 2), ([0, 1], 1, 2), ([3, 5, 2], 11, 1), ([-1, 5], 2, 1), ([3, 5, 2], -1, 1))):
        yield from case("multivariate_hypergeometric", [text(*colors), str(nsample), method, str(rows)], hypergeometric(colors, nsample, method, rows), exact=False)
    for alpha, rows in (([1.0, 2.0, 5.0], 300), ([0.05, 0.02, 0.08], 300), ([0.05, 0.0, 0.0], 5), ([0.3, 0.0, 9.0], 5), ([1e-300, 1e-300], 5), ([0.0, 0.0], 2), ([1.0, -1.0], 1), ([2.0, nan], 1)):
        yield from case("dirichlet", [text(*alpha), str(rows)], lambda rng, _: rng.dirichlet(alpha, rows), exact=False)


def unsupported():
    raise NotImplementedError


def shuffled(rng, n):
    a = np.arange(n)
    rng.shuffle(a)
    return a


if __name__ == "__main__":
    write("streams.txt", streams())
    write("seed_sequences.txt", seed_sequences())
    write("distributions.txt", distributions())
    write("sampling.txt", sampling())
