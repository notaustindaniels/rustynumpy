"""Comparisons, logical functions, minimum, maximum and the ufunc clip on numbers: all pairs
of special values, all lengths up to 70 in several strides, layouts, mixed dtypes, warnings.

Writes compare_loops (boolean results) and compare_extrema."""

import itertools

from golden import *  # must come before numpy
import numpy as np

um = np._core.umath
COMPARISONS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]
LOGICAL = ["logical_and", "logical_or", "logical_xor", "logical_not"]
EXTREMA = ["maximum", "minimum", "fmax", "fmin", "clip"]
INTEGERS_AND_BOOL = "?bBhHiIlLqQ"
TYPES = INTEGERS_AND_BOOL + "efdgFDG"

boolean = Golden("core", "compare_loops", duplicates="skip")
extrema = Golden("core", "compare_extrema", duplicates="skip")


def values(g, dt, n):
    """Numbers of which many are special and many are equal."""
    dt = np.dtype(dt)
    if dt.kind == "c":
        out = np.empty(n, dt)
        part = {"F": "f", "D": "d", "G": "g"}[dt.char]
        out.real, out.imag = values(g, part, n), values(g, part, n)
        return out
    if dt.kind == "b":
        return g.rng.integers(0, 2, n).astype(dt)
    palette = [0, 1, 2, 100]
    if dt.kind == "f":
        palette = [0.0, -0.0, 0.0, -0.0, 1.0, -1.5, 2.5, np.nan, np.inf, -np.inf]
    else:
        info = np.iinfo(dt)
        palette += [info.max, info.max - 1, info.min, info.min + 1, info.max // 2 + 1]
    return g.rng.choice(np.array(palette, dt), n)


def views(x, n):
    """Selections of n elements of x: all strides of the sweep."""
    return [x[:n], x[::2][:n], x[::-1][:n], x[::-3][:n], x[n % len(x) :][:1].reshape(())]


SWEEP = [(0, 0), (1, 0), (0, 2), (3, 1), (4, 0), (0, 4), (1, 4)]


def sweep(ufunc, a, b=None, c=None):
    """The results for all lengths and strides of `SWEEP`, one after the other."""
    results = []
    for n in range(len(a) + 1):
        for i, j in SWEEP:
            args = [views(a, n)[i]]
            if b is not None:
                args.append(views(b, n)[j])
            if c is not None:
                args.append(views(c, n)[j])
            if all(len(x) == n for x in args if x.ndim):
                results.append(ufunc(*args))
    return np.concatenate([r.ravel() for r in results])


def in_place(ufunc, a, b, c=None):
    """`out=` is the first operand, then the second one."""
    results = []
    for n in range(len(a) + 1):
        rest = () if c is None else (c[:n],)
        x, y = a[:n].copy(), b[:n].copy()
        results.append(ufunc(x, b[:n], *rest, out=x))
        results.append(ufunc(a[:n], y, *rest, out=y))
    return np.concatenate(results)


def specials(dt):
    dt = np.dtype(dt)
    if dt.kind == "c":
        part = [0.0, -0.0, 1.0, -2.5, np.inf, np.nan]
        return np.array([complex(x, y) for x in part for y in part], dt)
    if dt.char == "g":
        return special("d").astype(dt)  # values that a double can hold
    return special(dt)


for name in COMPARISONS + LOGICAL + EXTREMA:
    f = getattr(um, name)
    g = extrema if name in EXTREMA else boolean
    for dt in TYPES:
        a, b = values(g, dt, 70), values(g, dt, 70)
        s = specials(dt)
        if f.nin == 1:
            g.case(name, f, s)
            g.case("sweep " + name, lambda *x: sweep(f, *x), a)
            continue
        if f.nin == 3:
            s = s if len(s) < 20 else s[:: len(s) // 12]
            g.case(name, f, s[:, None, None], s[:, None], s)
            for x, y in itertools.product(s[::2], s):
                if dt not in "qQgG":
                    g.case(name, f, np.array([*s, *s]), np.array(x), np.array(y))
            c = values(g, dt, 70)
            g.case("sweep " + name, lambda *x: sweep(f, *x), a, b, c)
            g.case("in place " + name, lambda *x: in_place(f, *x), a, b, c)
            continue
        g.case(name, f, s[:, None], s)
        if dt == "G" or (g is extrema and dt in "qQ"):
            continue
        g.case("sweep " + name, lambda *x: sweep(f, *x), a, b)
        if g is extrema and dt in "?BhilefdF":
            g.case("in place " + name, lambda *x: in_place(f, *x), a, b)

# --- memory layouts ----------------------------------------------------------------------

for name in COMPARISONS + LOGICAL + EXTREMA:
    f = getattr(um, name)
    g = extrema if name in EXTREMA else boolean
    for dt in "?bHlefdD" if name in ("less", "logical_and", "maximum", "clip") else "ed":
        a, *rest = (values(g, dt, 12).reshape(3, 4) for _ in range(f.nin))
        for x in layouts(a):
            g.case(name, f, x, *rest)
            if rest:
                g.case(name, f, *rest, x)
        out = np.zeros((3, 4), bool if g is boolean else dt)
        for o in layouts(out, skip=("broadcast", "readonly")):
            mask = g.rng.integers(0, 2, (3, 4)).astype(bool)
            g.case(name, f, a, *rest, mutates="out", out=o)
            g.case(name, f, a, *rest, mutates="out", out=o, where=mask)

# --- dtypes ------------------------------------------------------------------------------

for name in COMPARISONS + LOGICAL[:3] + EXTREMA[:4]:
    f = getattr(um, name)
    g = extrema if name in EXTREMA else boolean
    every = name in ("less", "logical_xor", "maximum")
    for i, (s, t) in enumerate(itertools.product(TYPES[:-1], repeat=2)):
        if s == t or (not every and i % 7 != len(name) % 7) or ("g" in s + t and {s, t} & {*"FD"}):
            continue
        if g is extrema and "g" in s + t and {s, t} & {*"lLqQ"}:
            continue  # a long double holds these integers, a double does not
        g.case(name, f, values(g, s, 5), values(g, t, 5))
# Exact comparison of signed and unsigned numbers, other than that of 2.x with l and L.
for s, t in ["lL", "Ll", "qQ", "Qq", "lQ", "qL", "iL", "Lb"]:
    for name in COMPARISONS:
        a, b = special(s), special(t)
        boolean.case(name, getattr(um, name), a[:, None], b)
        a, b = values(boolean, s, 70), values(boolean, t, 70)
        boolean.case("sweep " + name, lambda *x: sweep(getattr(um, name), *x), a, b)
for name in ["clip"]:
    for s, t, u in ["bBh", "lLl", "eil", "fil", "?bB", "HeF", "dFf", ["i", ">f8", "H"]]:
        a, b, c = (values(extrema, x, 5) for x in (s, t, u))
        extrema.case(name, um.clip, a, b, c)
        extrema.case(name, um.clip, a, b, c, casting="unsafe")
        extrema.case(name, um.clip, a, b, c, dtype=np.dtype("f"), casting="unsafe")
        extrema.case(name, um.clip, a, b, c, dtype=np.dtype("i"))
        extrema.case(name, um.clip, a, b, c, dtype=np.dtype("U"))

# --- Python numbers ----------------------------------------------------------------------

WEAK = [0, 1, -1, 200, 40000, 2**63, -(2**70), 0.0, -0.5, 1e60, float("nan"), 0j, 1 + 1e300j]
for name in ["less", "equal", "logical_and", "logical_xor", "maximum", "fmin"]:
    f = getattr(um, name)
    g = extrema if name in EXTREMA else boolean
    for dt in "?bBhLefdFD":
        a = values(g, dt, 6)
        for w in WEAK:
            huge = isinstance(w, int) and abs(w) > 2**62
            if huge and (dt == "?" or name.startswith("logical")):
                continue  # objects
            g.case(name, f, a, w)
            g.case(name, f, w, a)
for w in [(0, 1), (3, 200), (-1, 5), (0.5, 2), (float("nan"), 1), (0, 1j), (2**64, 1)]:
    for dt in "bBlefdF":
        extrema.case("clip", um.clip, values(extrema, dt, 6), *w)

# --- floating point errors ---------------------------------------------------------------
#
# Loops that end by clearing the errors also forget those of the casts before them.

for n in (3, 5000, 20000):
    big = np.full(n, 1e300)
    small = np.full(n, 1e-300)
    nan = np.resize(np.array([np.nan, 1.0, np.inf]), n)
    for name in COMPARISONS + LOGICAL[:3] + EXTREMA[:4]:
        f = getattr(um, name)
        g = extrema if name in EXTREMA else boolean
        if n > 5000 and name not in ("less", "logical_and", "maximum", "fmin"):
            continue
        for t in "efdFlg":
            if t in "Fg" and n > 3:
                continue
            signature = (np.dtype(t), np.dtype(t), None)
            if t == "l" and name.startswith("logical"):
                g.case(name, f, nan, big, dtype=np.dtype("?"), casting="unsafe")
                continue
            g.case(name, f, big, small, signature=signature, casting="unsafe")
            if t in "efl":
                g.case(name, f, nan, big, signature=signature, casting="unsafe")
    for t in "efdl":
        kwargs = dict(signature=(np.dtype(t),) * 4, casting="unsafe")
        if n <= 5000:
            extrema.case("clip", um.clip, big, small, nan, **kwargs)
            extrema.case("clip", um.clip, nan, 1.0, big, **kwargs)
            extrema.case("clip", um.clip, nan, big[0], big[1], **kwargs)

# --- broadcasting and errors -------------------------------------------------------------

for name in COMPARISONS[:3] + LOGICAL[:2] + EXTREMA[:3]:
    f = getattr(um, name)
    g = extrema if name in EXTREMA else boolean
    a = values(g, "f", 12)
    for x, y in [
        (a.reshape(3, 4), a[:3, None]), (a.reshape(3, 1, 4), a[:6].reshape(3, 2, 1)),
        (a[0:1], a[:0]), (a[:3], a[:4]), (np.array(1.5), np.array(2)), (np.float32(1), 2.0),
        (a.reshape(4, 3).T, a.reshape(3, 4)), (np.zeros((2, 0, 3)), np.zeros((1, 3))),
    ]:
        g.case(name, f, x, y)
    if name == "fmax":
        # Which zero it returns depends on how many elements the iterator copies at once.
        a = np.abs(a)
    for order in "CFAK":
        g.case(name, f, a.reshape(3, 4), a.reshape(4, 3).T, order=order)
    g.case(name, f, a, a[::-1].copy(), casting="no")
    g.case(name, f, a, a.astype("d"), casting="no")
    g.case(name, f, a, a, dtype=np.dtype("l"))
    g.case(name, f, a, a, dtype=np.dtype("f"))
    if name not in LOGICAL:
        g.case(name, f, a, np.zeros(12, "M8[s]"))
    g.case(name, f, a, np.zeros(12, "S2"))
    g.case(name, f, a, np.zeros(12, "V3"))

boolean.save()
extrema.save()
