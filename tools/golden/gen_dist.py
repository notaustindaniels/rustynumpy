"""Golden records for `rustynumpy_random::dist`: what real NumPy makes of recorded bits.

Three sources of bits drive NumPy:

* `pcg`: PCG64, whose raw output is recorded once; a case starts at raw value `at`,
* `mt`: MT19937, likewise,
* `script`: a bit generator made of ctypes callbacks that plays back a list of words
  full of values that are rare in real streams (0, 1 - 2**-53, ziggurat tails, ..).

`dist_streams` holds the raw streams, `dist` the cases: function, parameters, the first
results, a hash of all of them and how many raw values were consumed. `dist_misc` has
functions that draw nothing, broadcasting integers, matrices of counts and errors.
`dist_flips` locates the limits of the rejection methods exactly.

Functions without a public entry point are called in `libnpyrandom.a`, the compiled C
library that is part of the NumPy wheel (this needs a C compiler).
"""

import ctypes
import itertools
import math
import pathlib
import subprocess
import tempfile
import threading

import golden
import numpy as np
import numpy.random._common as common
from golden import raw

N_RAW = 20000  # length of the recorded streams
rng = np.random.Generator(np.random.PCG64(20240607))  # chooses offsets and parameters


# --- sources ------------------------------------------------------------------


class Pcg:
    name = "pcg"

    def __init__(self):
        bg = np.random.PCG64(1234567)
        self.start = bg.state
        state, inc = self.start["state"]["state"], self.start["state"]["inc"]
        self.index = {}
        for i in range(N_RAW + 1):
            self.index[state] = i
            state = (state * 0x2360ED051FC65DA44385DF649FCCF645 + inc) % 2**128
        self.raw = bg.random_raw(N_RAW)

    def begin(self, at):
        bg = np.random.PCG64()
        bg.state = self.start
        return bg.advance(at)

    def end(self, bg):
        """Index of the next raw value and whether half of the last one is left."""
        state = bg.state
        return self.index.get(state["state"]["state"]), state["has_uint32"]


class Mt:
    name = "mt"

    def __init__(self):
        bg = np.random.MT19937(7654321)
        self.start = bg.state
        self.raw = bg.random_raw(N_RAW).astype(np.uint32)
        bg.state = self.start
        self.blocks = {bg.state["state"]["key"].tobytes(): 0}
        for block in range(1, N_RAW // 624 + 2):
            bg.random_raw(624)
            self.blocks[bg.state["state"]["key"].tobytes()] = block

    def begin(self, at):
        bg = np.random.MT19937()
        bg.state = self.start
        bg.random_raw(at, output=False)
        return bg

    def end(self, bg):
        state = bg.state["state"]
        block = self.blocks.get(state["key"].tobytes())
        if block is None:
            return None, 0
        index = 624 * block + state["pos"] - self.start["state"]["pos"]
        return (index if index <= N_RAW else None), 0


class BitGen(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_void_p),
        ("next_uint64", ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)),
        ("next_uint32", ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)),
        ("next_double", ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p)),
        ("next_raw", ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)),
    ]


capsule_new = ctypes.pythonapi.PyCapsule_New
capsule_new.restype = ctypes.py_object
capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


class ScriptBitGenerator:
    """Every call consumes one word; when they run out they start over."""

    def __init__(self, words, at):
        words = [int(w) for w in words]
        self.pos = at

        def word(_state=None):
            w = words[self.pos % len(words)]
            self.pos += 1
            return w

        kinds = dict(BitGen._fields_)
        self.struct = BitGen(
            None,
            kinds["next_uint64"](word),
            kinds["next_uint32"](lambda _: word() & 0xFFFFFFFF),
            kinds["next_double"](lambda _: (word() >> 11) * 2.0**-53),
            kinds["next_raw"](word),
        )
        self.lock = threading.Lock()
        self.capsule = capsule_new(ctypes.addressof(self.struct), b"BitGenerator", None)
        self.state = {"bit_generator": "script"}


class Script:
    name = "script"

    def __init__(self):
        special = np.array(
            [
                0,  # double 0.0
                2**64 - 1,  # double 1 - 2**-53
                1 << 11,  # double 2**-53
                3 << 11,
                1 << 40,
                1 << 63,  # double 0.5
                (1 << 63) + (1 << 11),
                (1 << 63) - 1,
                1 << 62,
                0xFFFFFFFFFFFFFF00,  # tail of the normal ziggurat, both precisions
                0xFFFFFFFFFFFEFE00,
                0xFFFFFFFFFFFFF807,  # tail of the exponential ziggurat
                0xFFFFFFFFFFFFFE01,  # the same in single precision
                0x123456789ABCFF01,  # edges of the upper layers
                0x7FFFFFFFFFFFF802,
                0xFFFFFFFFFFFFF80F,
            ],
            dtype=np.uint64,
        )
        words = rng.integers(0, 2**64, 4001, dtype=np.uint64)
        # Runs without special values, so that no rejection method starves.
        where = rng.random(len(words)) < np.where(np.arange(len(words)) // 100 % 2, 0.3, 0.02)
        words[where] = rng.choice(special, where.sum())
        # The doubles 0.0, 0.5 in a row crash NumPy's hypergeometric (0 / 0 as an index).
        zero, half = words >> np.uint64(11) == 0, words >> np.uint64(11) == 2**52
        words[zero & np.roll(half, -1)] = 1 << 11
        self.raw = words

    def begin(self, at):
        return ScriptBitGenerator(self.raw, at)

    def end(self, bg):
        return bg.pos, 0


PCG, MT, SCRIPT = Pcg(), Mt(), Script()


# --- cases --------------------------------------------------------------------

MULTIPLIER = 0x9E3779B97F4A7C15
powers = np.cumprod(np.full(2**16, MULTIPLIER, dtype=np.uint64))


def digest(a):
    """sum(bits[i] * MULTIPLIER**(i + 1)) modulo 2**64, with one representation of NaN."""
    a = np.asarray(a).ravel()
    if a.dtype.kind == "f":
        a = np.where(np.isnan(a), a.dtype.type(np.nan), a)
    bits = a.view(f"u{a.itemsize}").astype(np.uint64)
    return f"{int((bits * powers[: len(bits)]).sum()):016x}"


records = []


def case(f, call, p=(), i=(), n=1000, sources=(PCG,), legacy=False):
    """Record `call(object with the methods, n)`.

    `p` and `i` are the float and integer parameters the Rust test passes to `f`.
    """
    for source in sources:
        count = min(n, 150) if source is SCRIPT else n
        at = int(rng.integers(0, 4000))
        while True:
            bg = source.begin(at)
            obj = np.random.RandomState(bg) if legacy else np.random.Generator(bg)
            out = np.asarray(call(obj, count))
            end, buffered = source.end(bg)
            if end is not None:
                break
            if count == 1:
                print("skipped, one draw needs more than the recorded bits:", f, p, i)
                break
            count = max(count // 3, 1)
        if end is None:
            continue
        record = {"f": f, "src": source.name, "at": at, "n": count, "used": end - at}
        if len(p):
            record["p"] = raw(p, "f8")
        if len(i):
            record["i"] = raw(i, "i8")
        if buffered:
            record["buffered"] = 1
        if legacy:
            state = obj.get_state(legacy=False)
            if state["has_gauss"]:
                record["gauss"] = raw(state["gauss"])
        record["head"] = raw(out.ravel()[:3])
        record["hash"] = digest(out)
        records.append(record)


ALL = (PCG, MT, SCRIPT)
LEGACY = (MT, SCRIPT)
nan, inf, tiny = math.nan, math.inf, 5e-324
f4 = np.float32


def continuous():
    for n in (0, 1, 5001):
        case("standard_uniform", lambda g, n: g.random(n), n=n, sources=ALL)
        case("standard_uniform_f32", lambda g, n: g.random(n, dtype=f4), n=n, sources=ALL)
        case("standard_normal", lambda g, n: g.standard_normal(n), n=n, sources=ALL)
        case("standard_normal_f32", lambda g, n: g.standard_normal(n, dtype=f4), n=n, sources=ALL)
        for method, suffix in (("zig", ""), ("inv", "_inv")):
            for dtype, end in ((None, ""), (f4, "_f32")):
                case(
                    "standard_exponential" + suffix + end,
                    lambda g, n: g.standard_exponential(n, dtype=dtype or float, method=method),
                    n=n,
                    sources=ALL,
                )
    # Long runs through the rare branches of the ziggurats.
    for _ in range(3):
        case("standard_normal", lambda g, n: g.standard_normal(n), n=15000)
        case("standard_normal_f32", lambda g, n: g.standard_normal(n, dtype=f4), n=30000)
        case("standard_exponential", lambda g, n: g.standard_exponential(n), n=15000)
        case(
            "standard_exponential_f32", lambda g, n: g.standard_exponential(n, dtype=f4), n=30000
        )

    shapes = [0.0, 1e-300, 1e-5, 0.01, 0.1, 0.5, 0.9, 0.999999, 1.0, 1.0000001, 1.5, 2.0, 3.0]
    shapes += [10.0, 1234.5, 1e8, 1e300, inf, nan]
    for shape in shapes:
        case("standard_gamma", lambda g, n: g.standard_gamma(shape, n), [shape], sources=ALL)
        case("legacy.standard_gamma", lambda g, n: g.standard_gamma(shape, n), [shape],
             sources=LEGACY, legacy=True)  # fmt: skip
        with np.errstate(all="ignore"):
            narrow = float(f4(shape))
        case("standard_gamma_f32", lambda g, n: g.standard_gamma(shape, n, dtype=f4), [narrow],
             sources=ALL)  # fmt: skip
        if shape != shape or shape < 1e300:
            case("standard_t", lambda g, n: g.standard_t(shape + 1e-9, n), [shape + 1e-9])
            case("legacy.standard_t", lambda g, n: g.standard_t(shape + 1e-9, n), [shape + 1e-9],
                 sources=LEGACY, legacy=True)  # fmt: skip
        if shape > 0:
            case("chisquare", lambda g, n: g.chisquare(shape, n), [shape])
            case("legacy.chisquare", lambda g, n: g.chisquare(shape, n), [shape],
                 sources=LEGACY, legacy=True)  # fmt: skip

    def both(f, name, p, sources=(PCG, SCRIPT), args=None):
        """The same method of Generator and RandomState, with separate algorithms."""
        args = p if args is None else args
        case(f, lambda g, n: getattr(g, name)(*args, size=n), p, sources=sources)
        case("legacy." + f, lambda g, n: getattr(g, name)(*args, size=n), p, sources=LEGACY,
             legacy=True)  # fmt: skip

    def shared(f, name, p, args=None):
        """The same method, which has one implementation for both."""
        args = p if args is None else args
        call = lambda g, n: getattr(g, name)(*args, size=n)  # noqa: E731
        case(f, call, p, sources=ALL)
        case(f, call, p, sources=(MT,), legacy=True)

    for p in [(0.0, 1.0), (-3.5, 0.0), (1e300, 1e300), (2.0, inf), (nan, 1.0), (1.0, nan)]:
        both("normal", "normal", p)
        both("lognormal", "lognormal", p)
        shared("laplace", "laplace", p)
        shared("gumbel", "gumbel", p)
        shared("logistic", "logistic", p)
        if math.isfinite(p[0]) and 0 < p[1] < 1e200:
            shared("uniform", "uniform", (p[0], p[1]), (p[0], p[0] + p[1]))
    for low, high in [(-1.0, 1.0), (3.0, 3.0), (1e-310, 2e-310), (-8e307, 8e307)]:
        shared("uniform", "uniform", (low, high - low), (low, high))
    both("lognormal", "lognormal", (0.5, 0.25))
    both("normal", "normal", (0.1, 0.7))
    for scale in (0.0, 1.0, 0.3, 1e300, inf, nan):
        both("exponential", "exponential", [scale])
        both("rayleigh", "rayleigh", [scale])
    both("standard_cauchy", "standard_cauchy", ())
    case("legacy.gauss", lambda g, n: g.standard_normal(n), n=5001, sources=LEGACY, legacy=True)
    case("legacy.gauss", lambda g, n: g.standard_normal(n), n=1, sources=LEGACY, legacy=True)
    case("legacy.standard_exponential", lambda g, n: g.standard_exponential(n), n=5000,
         sources=LEGACY, legacy=True)  # fmt: skip

    for a in (tiny, 1e-3, 0.2, 1.0, 1.5, 3.0, 250.0, 1e300, inf, nan):
        both("pareto", "pareto", [a])
        both("weibull", "weibull", [a])
        both("power", "power", [a])
    both("weibull", "weibull", [0.0])
    for shape, scale in [(0.3, 2.0), (1.0, 0.0), (7.7, 1e-3), (0.0, 5.0), (2.0, inf)]:
        both("gamma", "gamma", (shape, scale))

    small = [1e-300, 1e-105, 2.9e-103, 3.1e-103, 1e-5, 1e-3, 0.1, 0.5, 0.999, 1.0]
    for a, b in itertools.product(small, [1e-300, 3.1e-103, 1e-4, 0.4, 1.0]):
        both("beta", "beta", (a, b), sources=ALL)
    for a, b in [(1.0, 1.0000001), (0.5, 2.0), (3.0, 0.1), (5.0, 7.0), (1e8, 1e8), (nan, 0.5)]:
        both("beta", "beta", (a, b))

    for d1, d2 in [(1.0, 1.0), (0.3, 5.0), (10.0, 0.01), (2.0, 4.0), (1e5, 33.3), (nan, 2.0)]:
        both("f", "f", (d1, d2))
        for nonc in (0.0, 1e-9, 0.7, 20.5, 5000.0, nan):
            both("noncentral_f", "noncentral_f", (d1, d2, nonc))
    for df in (1e-3, 0.5, 1.0, 1.0000001, 3.0, 1e4):
        for nonc in (0.0, 1e-9, 0.7, 19.99, 20.0, 1e4, 1e12, nan):
            both("noncentral_chisquare", "noncentral_chisquare", (df, nonc))
    both("noncentral_chisquare", "noncentral_chisquare", (3.0, inf))

    for mean, scale in [(1.0, 1.0), (0.1, 100.0), (1e3, 1e-3), (1e8, 1e8), (1e-300, 1e300),
                        (1e200, 1e-200), (inf, 1.0), (1.0, inf), (nan, 1.0)]:  # fmt: skip
        both("wald", "wald", (mean, scale))

    for left, mode, right in [(0.0, 0.5, 1.0), (-5.0, -5.0, 3.0), (0.0, 2.0, 2.0),
                              (1e-3, 1.0, 1e6), (-1e300, 0.0, 1e300)]:  # fmt: skip
        shared("triangular", "triangular", (left, mode, right))

    kappas = [0.0, 1e-9, 9.99e-9, 1e-8, 5e-7, 9.99e-6, 1e-5, 1e-3, 0.5, 1.0, 4.0, 100.0]
    kappas += [1e5, 1e6, 1000000.0000001, 1e8, 1e15, nan]
    for mu, kappa in itertools.product([0.0, 1.0, -math.pi, 3.5, -100.0], kappas):
        if kappa < 1e14 or kappa != kappa:
            both("vonmises", "vonmises", (mu, kappa))
        else:
            case("vonmises", lambda g, n: g.vonmises(mu, kappa, n), (mu, kappa), sources=ALL)
    case("vonmises", lambda g, n: g.vonmises(1.0, inf, n), (1.0, inf), sources=ALL)
    case("vonmises", lambda g, n: g.vonmises(nan, 2.0, n), (nan, 2.0), sources=ALL)


def discrete():
    def both(f, p, i=(), args=None, legacy=True, modern=True, script=(SCRIPT,), n=600):
        args = tuple(p) + tuple(i) if args is None else args
        if modern:
            case(f, lambda g, n: getattr(g, f)(*args, size=n), p, i, n, (PCG, *script))
        if legacy:
            case("legacy." + f, lambda g, n: getattr(g, f)(*args, size=n), p, i, n,
                 (MT, *script), legacy=True)  # fmt: skip

    lam_max = 2.0**63 - math.sqrt(2.0**63) * 10
    for lam in [0.0, 1e-300, 1e-10, 0.5, 1.0, 5.0, 9.999999999, 10.0, 10.0000001, 12.5, 30.0, 125.0,
                1e3, 1e5, 1e10, 1e15, 1e18, lam_max * (1 - 1e-15)]:  # fmt: skip
        case("poisson", lambda g, n: g.poisson(lam, n), [lam], sources=ALL)
        case("poisson", lambda g, n: g.poisson(lam, n), [lam], sources=(MT,), legacy=True)

    for n, p in itertools.product([1e-3, 0.5, 1.0, 4.5, 100.0, 1e6], [1e-4, 0.02, 0.5, 0.99, 1.0]):
        both("negative_binomial", (n, p))

    counts = [0, 1, 7, 29, 60, 61, 100, 151, 1000, 10**5, 10**9, 2**40, 2**53 + 1, 2**62, 2**63 - 1]
    probabilities = [0.0, tiny, 1e-18, 1e-9, 1e-3, 0.0299, 0.03, 0.2, 0.3, 0.45, 0.5]
    probabilities += [0.5000001, 0.6, 0.7, 0.97, 0.999, 1 - 1e-9, 1 - 2**-53, 1.0]
    for n, p in itertools.product(counts, probabilities):
        both("binomial", [p], [n], (n, p), n=120)
    for n, p in [(100, 0.31), (400, 0.6), (3000, 0.4), (10**6, 0.5), (10**7, 0.013)]:
        both("binomial", [p], [n], (n, p), n=4000)
    # One cache for changing parameters.
    ns, ps = [100, 100, 7, 100, 1000, 1000], [0.1, 0.9, 0.1, 0.4, 0.4, 0.4]
    for legacy in (False, True):
        case(
            "legacy.binomial" if legacy else "binomial",
            lambda g, n: g.binomial(np.resize(ns, n), np.resize(ps, n)),
            ps, ns, 600, (MT, SCRIPT), legacy,
        )  # fmt: skip

    edges = [1.0, 0.9999, 0.7, 0.5, 1 / 3, np.nextafter(1 / 3, 0), 0.3, 0.1, 1e-3, 1e-9, 1e-15]
    for p in edges + [1e-17, 1e-19, 1e-300]:
        # NumPy never returns if the uniform is above every partial sum (1 - 2**-53).
        both("geometric", [p], script=() if 1 / 3 <= p < 1 else (SCRIPT,))
    for p in [0.0, 1e-300, 1e-10, 0.01, 0.3, 0.5, 0.9, 0.999, 1 - 1e-9, 1 - 2**-53]:
        both("logseries", [p])
    for a in [1 + 2**-52, 1 + 1e-9, 1.0001, 1.01, 1.1, 1.5, 2.0, 2.5, 4.0, 10.0, 63.9, 200.0, 1000.0,
              1023.9, 1024.9, 1025.0, 1e10, inf]:  # fmt: skip
        both("zipf", [a], legacy=1.001 < a < 1024)

    urns = [0, 1, 5, 6, 10, 11, 100, 12345, 10**6, 999_999_999, 2**40, 2**53 + 3, 2**62, 2**63 - 2]
    for good, bad in itertools.product(urns, urns):
        total = good + bad
        if total >= 2**63:
            continue
        samples = {0, 1, 9, 10, 11, 200, total // 2, total // 2 + 1, total - 11, total - 10}
        samples |= {total - 9, total, total * 2 // 3}
        for sample in sorted(samples):
            if not 0 <= sample <= total:
                continue
            args = (good, bad, sample)
            slow = min(sample, total - sample) < 10 < total
            modern = max(good, bad) < 10**9
            if modern and rng.random() < 0.6:
                case("hypergeometric", lambda g, n: g.hypergeometric(*args, size=n), i=args,
                     n=40 if slow else 80, sources=(PCG, SCRIPT))  # fmt: skip
            # Rounding errors make the old algorithm run for minutes on very large urns.
            manageable = total < 10**7 or total < 2**42 and sample <= total * 2 // 3
            if 1 <= sample <= (total if manageable else 10) and rng.random() < 0.6:
                case("legacy.hypergeometric", lambda g, n: g.hypergeometric(*args, size=n),
                     i=args, n=60, sources=LEGACY, legacy=True)  # fmt: skip
    for args in [(50, 70, 30), (3000, 2000, 1500), (15, 15, 15), (10**6, 10**6, 10**5)]:
        both("hypergeometric", (), args, n=4000)

    case("positive_i64", lambda g, n: g.tomaxint(n), n=500, sources=ALL, legacy=True)


def integers():
    kinds = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
    for kind in kinds:
        dtype = np.dtype(kind)
        lo, hi = (0, 1) if kind == "bool" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        span = hi - lo
        rngs = {0, 1, 2, 9, 99, 127, 128, 200, span // 2 - 1, span // 2, span // 2 + 1, span - 1, span}
        rngs |= {2**31, 2**32 - 2, 2**32 - 1, 2**32, 2**32 + 1, 2**33 - 1, 3 * 2**61}
        rngs |= {int(rng.integers(0, span, endpoint=True, dtype="u8")) for _ in range(6)}
        for width in sorted(r for r in rngs if 0 <= r <= span):
            starts = {lo, hi - width, lo + (span - width) // 2}
            low = sorted(starts)[int(rng.integers(len(starts)))]
            high = low + width
            # Pass 64-bit bounds as their bit patterns.
            i = np.array([low, high], dtype="u8" if kind == "uint64" else "i8").astype("i8")
            for masked in (False, True):
                case(
                    f"bounded.{'masked' if masked else 'lemire'}.{kind}",
                    (lambda g, n: g.randint(low, high + 1, n, dtype=dtype))
                    if masked
                    else (lambda g, n: g.integers(low, high, n, dtype=dtype, endpoint=True)),
                    i=i, n=701, sources=ALL if width in (200, span - 1) else (MT, SCRIPT),
                    legacy=masked,
                )  # fmt: skip


def direct(lib):
    """Functions that Generator and RandomState do not expose."""

    def call(name, restype, *args, dtype):
        function = getattr(lib, name)
        function.restype = restype

        def run(g, n):
            bg = g.bit_generator
            struct = bg.struct if isinstance(bg, ScriptBitGenerator) else bg.ctypes.bit_generator
            pointer = ctypes.byref(struct) if isinstance(struct, BitGen) else struct
            return np.array([function(pointer, *args) for _ in range(n)], dtype=dtype)

        return run

    u64 = ctypes.c_uint64
    case("positive_i64", call("random_positive_int64", ctypes.c_int64, dtype="i8"), n=300,
         sources=ALL)  # fmt: skip
    case("positive_i32", call("random_positive_int32", ctypes.c_int32, dtype="i4"), n=301,
         sources=ALL)  # fmt: skip
    for shape, scale in [(0.5, 2.0), (1.0, 3.0), (4.25, 0.125)]:
        run = call("random_gamma_f", ctypes.c_float, ctypes.c_float(shape), ctypes.c_float(scale),
                   dtype="f4")  # fmt: skip
        case("gamma_f32", run, [shape, scale], n=300, sources=ALL)
    limits = [0, 1, 2, 3, 6, 127, 128, 1000, 2**31, 2**32 - 2, 2**32 - 1, 2**32, 2**40 + 1, 2**63]
    limits += [2**64 - 2, 2**64 - 1]
    for limit in limits:
        i = [limit - 2**64 if limit >= 2**63 else limit]
        case("interval", call("random_interval", u64, u64(limit), dtype="u8"), i=i, n=200,
             sources=ALL)  # fmt: skip
        mask = 2 ** limit.bit_length() - 1
        for masked in (False, True):
            off = 2**64 - 5
            run = call("random_bounded_uint64", u64, u64(off), u64(limit), u64(mask),
                       ctypes.c_bool(masked), dtype="u8")  # fmt: skip
            case("bounded_u64", run, i=[-5, *i, masked], n=200, sources=(PCG, SCRIPT))


# --- everything else ----------------------------------------------------------


def misc(lib):
    lib.random_loggam.restype = ctypes.c_double
    lib.random_loggam.argtypes = [ctypes.c_double]
    x = np.concatenate([np.arange(1, 40) / 4, np.arange(1, 200), 10.0 ** np.arange(3, 300, 7),
                        10 ** rng.uniform(-3, 9, 300), [1e-300, inf, nan, -0.5, -3.25]])  # fmt: skip
    yield {"f": "loggam", "x": raw(x), "y": raw([lib.random_loggam(v) for v in x])}

    lib.logfactorial.restype = ctypes.c_double
    lib.logfactorial.argtypes = [ctypes.c_int64]
    k = [*range(200), *(int(10**e) for e in rng.uniform(2, 18.9, 300)), 2**63 - 1]
    yield {"f": "log_factorial", "x": raw(k, "i8"), "y": raw([lib.logfactorial(v) for v in k])}

    capsule = common.__pyx_capi__["kahan_sum"]
    get_name, get_pointer = ctypes.pythonapi.PyCapsule_GetName, ctypes.pythonapi.PyCapsule_GetPointer
    get_name.restype, get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    signature = ctypes.PYFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_ssize_t)
    kahan_sum = signature(get_pointer(capsule, get_name(capsule)))
    for values in [[], [0.1], [0.1] * 10, [1e16, 1.0, -1e16, 1.0], [1.0, inf, 2.0], [nan, 1.0],
                   rng.random(500) * 10 ** rng.uniform(-9, 9, 500)]:  # fmt: skip
        a = np.array(values, dtype="f8")
        yield {"f": "kahan_sum", "x": raw(a), "y": raw([kahan_sum(a.ctypes.data, len(a))])}

    # Bounded integers whose limits change while bits are buffered.
    for kind in ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]:
        dtype = np.dtype(kind)
        lo, hi = (0, 1) if kind == "bool" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        limits = rng.integers(lo, hi, (2, 400), dtype="u8" if kind == "uint64" else "i8", endpoint=True)
        low, high = limits.min(axis=0), limits.max(axis=0)
        low[::7] = high[::7]
        low[3::11], high[3::11] = lo, hi
        for masked, source in itertools.product((False, True), ALL):
            bg = source.begin(100)
            if masked:
                # randint takes the open end, which must exist in the next larger type.
                top = high.astype("O") + 1
                out = np.random.RandomState(bg).randint(low.astype("O"), top, dtype=dtype)
            else:
                out = np.random.Generator(bg).integers(low, high, dtype=dtype, endpoint=True)
            end, buffered = source.end(bg)
            yield {"f": "bounded", "src": source.name, "at": 100, "used": end - 100,
                   "buffered": buffered, "masked": masked, "low": raw(low, dtype),
                   "high": raw(high, dtype), "y": raw(out)}  # fmt: skip

    pvals = [[1.0], [0.0, 1.0], [1.0, 0.0], [0.2, 0.3, 0.5], [0.5, 0.0, 0.5, 0.0], [1 / 6] * 6,
             [0.1] * 10, [0.7, 0.1], [1e-9, 0.5, 0.4999], [0.3, 0.3, 0.4 + 1e-13, 0.0]]  # fmt: skip
    for p, n in itertools.product(pvals, [0, 1, 20, 1000, 10**12]):
        for source, legacy in [(PCG, 0), (SCRIPT, 0), (MT, 1), (SCRIPT, 1)]:
            bg = source.begin(50)
            obj = np.random.RandomState(bg) if legacy else np.random.Generator(bg)
            out = obj.multinomial(n, p, size=12)
            end, _ = source.end(bg)
            yield {"f": "legacy.multinomial" if legacy else "multinomial", "src": source.name,
                   "at": 50, "used": end - 50, "n": n, "p": raw(p, "f8"),
                   "y": raw(out)}  # fmt: skip

    colors = [[], [0], [5], [0, 0, 0], [3, 2, 5], [16, 8, 4], [0, 20, 0, 1], [1] * 12, [200, 300, 50]]
    colors += [[1000, 0, 2500, 17], [400000, 300000, 2]]
    big = [[10**8, 10**8, 10**7], [999_999_998, 1]]
    for c in colors + big:
        total = sum(c)
        for nsample in sorted({0, 1, total // 3, total // 2, total // 2 + 1, total - 1, total}):
            if not 0 <= nsample <= total:
                continue
            for method, source in itertools.product(["count", "marginals"], (PCG, MT, SCRIPT)):
                if method == "count" and (c in big or min(nsample, total - nsample) > 4000):
                    continue
                bg = source.begin(70)
                out = np.random.Generator(bg).multivariate_hypergeometric(
                    c, nsample, size=4 if total < 10**4 else 1, method=method
                )  # fmt: skip
                end, buffered = source.end(bg)
                yield {"f": "mvhg." + method, "src": source.name, "at": 70, "used": end - 70,
                       "buffered": buffered, "colors": raw(c, "i8"), "nsample": nsample,
                       "y": raw(out, "i8")}  # fmt: skip
    top = 2**63 - 1
    for c, nsample in [([3, 4], -1), ([3, -4], 1), ([3, 4], 8), ([top, 1], 3), ([], 1),
                       ([10**9 - 1, 1], 5), ([top // 8 + 1], 5), ([10**17], 5), ([-1, top, top], -2)]:  # fmt: skip
        for method in ("count", "marginals"):
            if method == "count" and c == [10**9 - 1, 1]:
                continue  # valid, and needs 8 GB
            try:
                np.random.default_rng(1).multivariate_hypergeometric(c, nsample, method=method)
            except (ValueError, MemoryError) as e:
                yield {"f": "mvhg." + method, "colors": raw(c, "i8"), "nsample": nsample,
                       "error": type(e).__name__, "message": str(e)}  # fmt: skip

    # The saved normal variate, which set_state accepts without has_gauss as well.
    for state in [(0, 0.0), (0, 3.5), (1, 3.5), (1, -0.0), (1, nan)]:
        obj = np.random.RandomState(MT.begin(60))
        obj.set_state((*obj.get_state()[:3], *state))
        saved, out = [obj.get_state()[3:]], []
        for _ in range(4):
            out.append(obj.standard_normal())
            saved.append(obj.get_state()[3:])
        yield {"f": "saved_gauss", "src": "mt", "at": 60, "y": raw(out),
               "has_gauss": raw([h for h, _ in saved], "?"),
               "gauss": raw([g for _, g in saved])}  # fmt: skip


def flips():
    """Pairs of neighbouring uniforms between which a rejection method changes its mind.

    Random bits almost never come close to such a limit, so a slightly wrong formula would
    go unnoticed. Here one word of a stream is bisected until two adjacent values of
    `word >> 11` make NumPy consume different numbers of words.
    """

    def find(f, p=(), i=(), args=None, count=12, indices=(1, 1, 0), old=False, first=None, ends=None):
        args = (*p, *i) if args is None else args
        name = "legacy." + f if old else f
        method = {"gauss": "standard_normal"}.get(f, f.removesuffix("_f32"))
        options = {"dtype": f4} if f.endswith("_f32") else {}
        found = 0
        for _ in range(40 * count):
            at, index = int(rng.integers(N_RAW - 64)), int(rng.choice(indices))
            words = [int(w) for w in PCG.raw[at : at + 64]]
            if first:
                words[0] = first()
            low_bits = words[index] & 2047

            def play(value):
                words[index] = value << 11 | low_bits
                bg = ScriptBitGenerator(words, 0)
                obj = np.random.RandomState(bg) if old else np.random.Generator(bg)
                return getattr(obj, method)(*args, **options), bg.pos

            a, b = ends or (
                int(2 ** rng.uniform(0, 53)) if rng.random() < 0.4 else int(rng.integers(2**53))
                for _ in range(2)
            )
            end_a, end_b = play(a)[1], play(b)[1]
            if end_a == end_b:
                continue
            while abs(b - a) > 1:
                middle = (a + b) // 2
                if play(middle)[1] == end_a:
                    a = middle
                else:
                    b = middle
            (out_a, end_a), (out_b, end_b) = play(a), play(b)
            record = {
                "f": name,
                "at": at,
                "index": index,
                "used": [end_a, end_b],
                "words": raw([a << 11 | low_bits, b << 11 | low_bits], "u8"),
                "first": raw([words[0]], "u8"),
                "out": raw([out_a, out_b], options.get("dtype")),
            }
            if len(p):
                record["p"] = raw(p, "f8")
            if len(i):
                record["i"] = raw(i, "i8")
            yield record
            found += 1
            if found == count:
                return
        print(f"only {found} flips of", name, p, i)

    both = (False, True)
    trials = [(100, 0.4), (110, 0.5), (190, 0.5), (230, 0.5), (90, 0.6), (1000, 0.3), (5000, 0.93),
              (10**5, 0.5), (10**9, 0.3), (2**40, 0.1), (2**60, 0.5)]  # fmt: skip
    for (n, p), old in itertools.product(trials, both):
        yield from find("binomial", [p], [n], (n, p), count=30, old=old)
    for old in both:
        for urn in [(50, 70, 30), (15, 15, 15), (1000, 200, 900), (3 * 10**5, 10**5, 10**4),
                    (10**8, 9 * 10**8, 10**7)]:  # fmt: skip
            yield from find("hypergeometric", (), urn, count=25, old=old)
        for a in (1.05, 1.5, 2.0, 3.0):
            yield from find("zipf", [a], old=old)
        for p in (0.1, 0.3, 0.9):
            yield from find("logseries", [p], old=old)
        for kappa in (0.7, 4.0, 1e3, 1e6):
            yield from find("vonmises", [0.5, kappa], old=old)
        for shape in (0.05, 0.4, 0.95, 1.2, 4.0, 1e5):
            yield from find("standard_gamma", [shape], indices=(0, 1, 2), old=old)
        for a, b in [(0.5, 0.5), (0.1, 0.9), (1.0, 1.0)]:
            yield from find("beta", [a, b], old=old)
    for lam in (0.5, 9.0, 10.0, 25.0, 1e3, 1e8, 1e15):
        yield from find("poisson", [lam], count=20)
    yield from find("gauss", indices=(0, 1), old=True)
    # A first word that lands on the edge of a random layer, so that the second one decides.
    double_edge = lambda: int(rng.integers(63 * 2**47, 2**53))  # noqa: E731
    single_edge = lambda: int(rng.integers(63 * 2**17, 2**23))  # noqa: E731
    layer = lambda: int(rng.integers(1, 256))  # noqa: E731
    firsts = {
        "standard_normal": lambda: double_edge() << 9 & 2**61 - 1 | layer(),
        "standard_exponential": lambda: double_edge() << 11 | layer() << 3,
        "standard_normal_f32": lambda: single_edge() << 9 | layer(),
        "standard_exponential_f32": lambda: single_edge() << 9 | layer() << 1,
    }
    for f, first in firsts.items():
        yield from find(f, count=150, indices=(1,), first=first)

    # BTPE multiplies a recurrence out for proposals `n * r * q / 2 - 1` and more away from
    # the mode, and uses Stirling's formula below that. Here the proposal y is at exactly
    # that distance, in the left tail, and the second word decides whether it is accepted.
    # The variables are those of random_binomial_btpe with p = 0.5.
    for n, old in itertools.product((184, 200, 216), both):
        m, p1 = n // 2, math.floor(2.195 * math.sqrt(n / 4) - 2.3) + 0.5
        xl, c = m + 0.5 - p1, 0.134 + 20.5 / (15.3 + m)
        a = p1 / (m + 0.5 - xl / 2)
        lam = a * (1 + a / 2)
        p2 = p1 * (1 + 2 * c)
        p4 = p2 + 2 * c / lam
        y = m - (n // 8 - 1)
        ratio = math.comb(n, y) / math.comb(n, m)
        low, high = math.exp((y - xl) * lam) * 1.01, math.exp((y + 1 - xl) * lam) * 0.99

        def first():
            u = p2 + ratio / (rng.uniform(low, high) * lam)  # noqa: B023
            return int(u / p4 * 2**53) << 11  # noqa: B023

        ends = int(low * 2**53), int(high * 2**53)
        yield from find("binomial", [0.5], [n], (n, 0.5), count=8, indices=(1,), old=old,
                        first=first, ends=ends)  # fmt: skip


def library(directory):
    """`libnpyrandom.a` as a shared library."""
    archive = pathlib.Path(np.random.__file__).parent / "lib" / "libnpyrandom.a"
    target = pathlib.Path(directory) / "libnpyrandom.so"
    command = ["cc", "-shared", "-o", target, "-Wl,--whole-archive", archive]
    subprocess.run([*command, "-Wl,--no-whole-archive", "-lm"], check=True)
    return ctypes.CDLL(str(target))


with tempfile.TemporaryDirectory() as directory, np.errstate(all="ignore"):
    lib = library(directory)
    continuous()
    discrete()
    integers()
    direct(lib)
    extra = list(misc(lib))
    pairs = list(flips())

golden.write_records("random", "dist_streams",
                     [{"src": s.name, "raw": raw(s.raw)} for s in (PCG, MT, SCRIPT)])  # fmt: skip
golden.write_records("random", "dist", records)
golden.write_records("random", "dist_misc", extra)
golden.write_records("random", "dist_flips", pairs)
