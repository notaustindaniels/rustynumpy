"""Reductions of vectors with the ufuncs for comparisons, logic and extrema: all lengths up to
70 in several strides, and long ones.

Writes compare_reductions."""

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "compare_reductions", duplicates="skip")
rng = g.rng
STEPS = [(0, 1), (1, 1), (0, 2), (-1, -1), (-1, -3)]


def reductions(f):
    def run(x):
        results = []
        for n in range(1, len(x) + 1):
            for start, step in STEPS:
                y = x[start::step][:n]
                if len(y) == n:
                    results.append(f.reduce(y))
        return np.array(results)

    return run


def any_bits(dt, n):
    if dt == "?":
        return rng.random(n) < 0.9
    return np.frombuffer(rng.bytes(n * np.dtype(dt).itemsize), dt).copy()


def numbers(dt, pool, n):
    dt = np.dtype(dt)
    if dt.kind == "c":
        out = np.empty(n, dt)
        out.real, out.imag = rng.choice(pool, n), rng.choice(pool, n)
        return out
    return rng.choice(np.array(pool, dt), n)


ZEROS = [0.0, -0.0]
POOLS = [ZEROS, ZEROS + [-1.0], ZEROS + [1.0], [1.5, -2.5, 0.25, np.inf, -np.inf]]
for name in ["maximum", "minimum", "fmax", "fmin"]:
    f = getattr(np, name)
    op = "all " + name
    for dt in "efdgFDG":
        for pool in POOLS * 2:
            g.case(op, reductions(f), numbers(dt, pool, 71))
        for share in [0.02, 0.5, 0.97, 1]:
            x = numbers(dt, POOLS[3], 71)
            x[rng.random(71) < share] = np.nan
            g.case(op, reductions(f), x)
    for dt in "?bBhHiIlLqQ":
        for _ in range(3):
            g.case(op, reductions(f), any_bits(dt, 71))
    for dt in "?bBhHiIlLqQefdg":
        for n in [127, 128, 300, 600]:
            x = numbers(dt, POOLS[3], n) if dt in "efdg" else any_bits(dt, n)
            g.case("one " + name, f.reduce, x)
            if dt in "efdg":
                x[n // 3 * 2] = np.nan
                g.case("one " + name, f.reduce, x)

# One extreme element in long vectors: near the start, where blocks begin, and at the end.
for name in ["maximum", "minimum", "fmax", "fmin"]:
    for dt in "bBhHiIlLqQefdgFD":
        n = 8300 // np.dtype(dt).itemsize + 1
        for at in [1, 3, 15, 64, 65, 130, n // 2, n - 2, n - 1]:
            x = np.full(n, 5, dt)
            x[at % n] = 7 if "max" in name else 2
            g.case("one " + name, getattr(np, name).reduce, x)

for name in ["logical_and", "logical_or", "logical_xor", "equal", "not_equal", "less", "greater_equal"]:
    f = getattr(np, name)
    for dt in "?bBhHiIlLqQefdgFDG" if name.startswith("logical") else "?":
        for share in [0, 0.02, 0.5, 0.98, 1]:
            x = (rng.random(71) < share).astype(dt)
            if np.dtype(dt).kind in "fc":
                x[(x != 0) & (rng.random(71) < 0.5)] = np.nan
                x[(x == 0) & (rng.random(71) < 0.5)] *= -1
            g.case("all " + name, reductions(f), x)
        for n in [64, 65, 200, 1000]:
            for at in [0, 63, 64, n - 1]:
                for flip in [False, True]:
                    x = np.full(n, not flip).astype(dt)
                    x[at % n] = flip
                    g.case("one " + name, f.reduce, x)
g.save()
