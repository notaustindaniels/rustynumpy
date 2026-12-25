"""Golden records for crates/math/src/dragon4.rs.

Records are {"t": type code, "x": raw values, "o": options, "r": results}. Long lists of
results are stored as one CRC-32 per block of values ("crc", "block"), and results of more
than 200 characters as [length, CRC-32].
"""

import itertools
import random
import zlib

import golden
import numpy as np
from numpy._core.multiarray import dragon4_positional, dragon4_scientific

rng = random.Random(20260)
TYPES = {"f2": np.float16, "f4": np.float32, "f8": np.float64}
UINT = {"f2": np.uint16, "f4": np.uint32, "f8": np.uint64}
LIMITS = {"f2": 40, "f4": 60, "f8": 330}


def crc(texts):
    return zlib.crc32("\n".join(texts).encode())


def call(x, o):
    o = dict(o)
    fn = dragon4_scientific if o.pop("sci", 0) else dragon4_positional
    return fn(x, **o)


def result(x, o):
    try:
        text = call(x, o)
    except RuntimeError as e:
        return {"error": str(e)}
    return text if len(text) <= 200 else [len(text), zlib.crc32(text.encode())]


def record(t, xs, o):
    xs = np.array(xs, dtype=TYPES[t])
    return {"t": t, "x": golden.raw(xs), "o": o, "r": [result(x, o) for x in xs]}


def bits(t, values):
    return np.array(values, dtype=UINT[t]).view(TYPES[t])


def special(t):
    f = TYPES[t]
    info = np.finfo(f)
    values = [0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan, 1, -1, 0.5, 1.5, 2.5, 0.25, 0.125, 0.05,
              9.5, 9.96, 99.5, 0.95, 0.099, 0.1, 1 / 3, -2 / 3, 10, 100, 1000, 12345, 0.001, 324, 1.001,
              info.max, info.tiny, info.smallest_subnormal, 3 * info.smallest_subnormal, info.eps,
              info.tiny - info.smallest_subnormal, 299792458.0, 3.14159265358979323846]
    if t != "f2":
        values += [1e15, 1e16, 1e17, 1e22, 1e23, 1e-5, 1e-4, 9.999e9, 1e10 - 1, 33554435.0]
    if t == "f8":
        values += [2.0**-97, 2.0**-44, 5e-324, 9.5e-323, 9007199254740993.0, 2.0**63, 1e300, 1.7e308,
                   9.9999999999999995e-08, 9.9999999999999694e-311, 1e120, 123456789.0625, 0.5000000000000001]
    with np.errstate(over="ignore"):
        return [f(v) for v in values]


def random_bits(t, n):
    size = np.dtype(t).itemsize * 8
    return list(bits(t, [rng.getrandbits(size) for _ in range(n)]))


def moderate(t, n):
    f = TYPES[t]
    return [f(rng.uniform(-1, 1) * 10.0 ** rng.randint(-4, 4)) for _ in range(n)]


def short(t, n):
    f = TYPES[t]
    return [f(rng.randint(-9999, 9999) / 10 ** rng.randint(0, 5)) for _ in range(n)]


def random_options():
    o = {}
    o["sci"] = rng.randint(0, 1)
    if rng.random() < 0.5:
        o["unique"] = False
        o["precision"] = rng.choice([0, 1, 2, 3, 5, 8, 17, 20, 40])
    elif rng.random() < 0.5:
        o["precision"] = rng.choice([0, 1, 2, 3, 5, 8, 17, 20])
    if rng.random() < 0.4:
        o["min_digits"] = rng.choice([0, 1, 2, 3, 5, 8, 17, 25])
    if not o["sci"] and rng.random() < 0.6:
        o["fractional"] = True
    if rng.random() < 0.3:
        o["sign"] = True
    if rng.random() < 0.7:
        o["trim"] = rng.choice("k.0-")
    if rng.random() < 0.3:
        o["pad_left"] = rng.choice([0, 1, 2, 3, 6, 12])
    if not o["sci"] and rng.random() < 0.3:
        o["pad_right"] = rng.choice([0, 1, 2, 3, 6, 12])
    if o["sci"] and rng.random() < 0.3:
        o["exp_digits"] = rng.choice([0, 1, 2, 3, 4, 5, 6])
    return o


def main_records():
    # Special values with every trim mode in both digit modes and notations.
    for t in TYPES:
        xs = special(t)
        for sci, trim in itertools.product((0, 1), "k.0-"):
            yield record(t, xs, {"sci": sci, "trim": trim})
            yield record(t, xs, {"sci": sci, "trim": trim, "unique": False, "precision": 3,
                                 **({} if sci else {"fractional": True})})
        for o in ({"unique": False, "precision": 0}, {"unique": False, "precision": 0, "fractional": True},
                  {"unique": True, "precision": 0}, {"unique": True, "precision": 0, "fractional": True},
                  {"unique": False, "precision": 1100, "fractional": True, "trim": "."},
                  {"sci": 1, "unique": False, "precision": 800, "trim": "."},
                  {"sci": 1, "unique": False, "precision": 0},
                  {"sci": 1, "sign": True, "pad_left": 5, "exp_digits": 3},
                  {"sign": True, "pad_left": 5, "pad_right": 7},
                  {"min_digits": 1200}, {"sci": 1, "min_digits": 1200}):
            yield record(t, xs, o)

    # Random options on random values.
    for i in range(3600):
        t = ("f2", "f4", "f8")[i % 3]
        xs = (rng.sample(special(t), 2) + random_bits(t, 1) + moderate(t, 2) + short(t, 2))
        yield record(t, xs, random_options())

    # NumPy's 16 KiB buffer: errors and truncated results.
    xs = [1.0, -1.25, 1 / 3, 1e-9, 2.0**60, 0.0, np.inf, np.nan, -7e-200]
    for n in (9000, 16374, *range(16376, 16388), 20000, 2**31 - 1):
        for o in ({"unique": False, "precision": n}, {"unique": False, "precision": n, "fractional": True},
                  {"unique": False, "precision": n, "trim": "0"},
                  {"unique": False, "precision": n, "trim": "-", "sign": True},
                  {"min_digits": n}, {"min_digits": n, "fractional": True}, {"min_digits": n, "trim": "."},
                  {"pad_left": n}, {"pad_right": n}, {"pad_left": n, "pad_right": 4, "trim": "-"},
                  {"pad_left": 4, "pad_right": n, "trim": "-"},
                  {"sci": 1, "unique": False, "precision": n}, {"sci": 1, "unique": False, "precision": n, "trim": "0"},
                  {"sci": 1, "min_digits": n}, {"sci": 1, "min_digits": n, "trim": "0"},
                  {"sci": 1, "pad_left": n, "sign": True}, {"sci": 1, "pad_left": n, "trim": "0"},
                  {"sci": 1, "pad_left": n, "trim": "-", "exp_digits": 4}):
            yield record("f8", xs, o)
    yield record("f8", [1.047], {"pad_left": 10**5, "precision": 2})


def digest_records():
    def digest(name, t, xs, o, block):
        texts = [call(x, o) for x in xs]
        crcs = [crc(texts[i : i + block]) for i in range(0, len(texts), block)]
        out = {"set": name, "t": t, "o": o, "block": block, "crc": crcs}
        if name == "bits":
            out["x"] = golden.raw(xs)
        return out

    # Every f16; the values are implied.
    every = bits("f2", range(65536))
    for o in ({}, {"sci": 1}, {"trim": "0"}, {"unique": False, "precision": 4, "fractional": True},
              {"unique": False, "precision": 3, "sci": 1}, {"precision": 2, "trim": "-"},
              {"precision": 3, "fractional": True, "trim": "."}, {"min_digits": 6},
              {"unique": False, "precision": 25, "fractional": True, "trim": "."}):
        yield digest("all", "f2", every, o, 1024)

    # Powers of 2 with their neighbours, powers of 10, halves of them, subnormals, random bits.
    for t in ("f4", "f8"):
        f = TYPES[t]
        lo, hi, dec = (-149, 128, range(-46, 39)) if t == "f4" else (-1074, 1024, range(-325, 309))
        xs = []
        for e in range(lo, hi):
            p = np.ldexp(f(1), e)
            xs += [p, np.nextafter(p, f(0)), np.nextafter(p, f(np.inf)), f(1.5) * p]
        with np.errstate(all="ignore"):
            for e in dec:
                p = f(f"1e{e}")
                xs += [p, np.nextafter(p, f(0)), np.nextafter(p, f(np.inf)), f(0.5) * p, f(f"9.5e{e}"), f(f"9.9999995e{e}")]
        fraction = 23 if t == "f4" else 52
        xs += list(bits(t, [rng.getrandbits(rng.randint(1, fraction)) for _ in range(500)]))
        # Integers beyond the exact range: ties between two shortest candidates occur.
        xs += [f(rng.randint(0, 10 ** rng.randint(6, 22)) * 5) for _ in range(1500)]
        xs = np.array(xs, dtype=f)
        for o in ({}, {"sci": 1}, {"sci": 1, "unique": False, "precision": 17}, {"sci": 1, "unique": False, "precision": 5},
                  {"precision": 6, "sci": 1}, {"unique": False, "precision": 3, "fractional": True}):
            r = digest("bits", t, xs, o, 256)
            if o:
                del r["x"]
                r["set"] = "same"
            yield r
        # Random bit patterns from a generator that is easy to repeat: x -> x * a + c.
        state, xs = 20260, []
        for _ in range(20000):
            state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
            xs.append(state >> (64 - 8 * np.dtype(t).itemsize))
        for o in ({"sci": 1}, {"unique": False, "precision": 12, "sci": 1}, {"precision": 8, "sci": 1}):
            yield digest("random", t, bits(t, xs), o, 1000)


golden.write_records("math", "dragon4", main_records())
golden.write_records("math", "dragon4_digest", digest_records())
