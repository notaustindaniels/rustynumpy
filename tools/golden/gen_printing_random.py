"""Random arrays with random print options (crates/core/tests/printing.rs)."""

import golden
import numpy as np
import printing_calls as calls

g = golden.Golden("core", "printing_random", duplicates="skip")
rng = g.rng

SCALARS = ["?", "i1", "u1", "i2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "S4", "U5",
           "T", "M8[s]", "M8[D]", "M8[us]", "M8[3h]", "m8[ns]", "m8[D]", "V3"]  # fmt: skip
LEGACY = ["1.13", "1.21", "1.25", "2.1", "2.2", False]


def pick(items):
    return items[rng.integers(len(items))]


def chance(p):
    return rng.random() < p


def random_dtype(depth=0):
    if depth < 2 and chance(0.25):
        fields = []
        for i in range(rng.integers(1, 4)):
            shape = tuple(int(n) for n in rng.integers(0, 4, rng.integers(0, 3))) if chance(0.3) else ()
            fields.append((f"f{i}", random_dtype(depth + 1), shape))
        return np.dtype(fields, align=chance(0.3))
    d = np.dtype(pick(SCALARS if depth == 0 else [t for t in SCALARS if t != "T"]))
    return d.newbyteorder() if chance(0.2) and d.char != "T" else d


def random_floats(d, shape):
    """Numbers of a similar or of any size, often with few digits, and special values."""
    kind = rng.integers(5)
    limit = {2: 7, 4: 40, 8: 310}[d.itemsize]
    x = rng.standard_normal(shape)
    if kind == 0:
        x = np.round(x * 10 ** rng.uniform(0, 5), rng.integers(0, 5))
    elif kind == 1:
        x = x * 10.0 ** rng.integers(-5, 9)
    elif kind == 2:
        x = x * 10.0 ** rng.integers(-limit, limit, shape)
    elif kind == 3:
        x = np.round(x, 1) * 10.0 ** rng.integers(-3, 4, shape)
    x = np.asarray(x).astype(d)
    if chance(0.3):
        special = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0])
        mask = rng.random(shape) < rng.uniform(0, 1)
        x = np.where(mask, rng.choice(special, shape), x).astype(d)
    return np.asarray(np.abs(x) if chance(0.2) else x)


def random_array(d, shape):
    if d.names is not None:
        a = np.zeros(shape, d)
        for name in d.names:
            field = d.fields[name][0]
            a[name] = random_array(field.base, shape + field.shape)
        return a
    if d.kind == "f":
        return random_floats(d, shape)
    if d.kind == "c":
        part = np.dtype(f"f{d.itemsize // 2}")
        a = np.empty(shape, d)
        a.real, a.imag = random_floats(part, shape), random_floats(part, shape)
        return a
    a = golden.sample(d, shape, rng)
    if d.kind in "mM" and chance(0.4):
        a[rng.random(shape) < 0.4] = "NaT"
    return a


def random_shape():
    ndim = pick([0, 1, 1, 1, 2, 2, 3, 4])
    size = [0, 30, 7, 4, 3][ndim]
    return tuple(int(n) for n in rng.integers(1 if chance(0.95) else 0, size + 1, ndim))


def some(options, p):
    """Each option with probability p."""
    return {k: make() for k, make in options.items() if chance(p)}


COMMON = {
    "precision": lambda: int(pick([0, 1, 2, 3, 5, 8, 12, 20])),
    "threshold": lambda: int(pick([0, 1, 5, 20, 1000])),
    "edgeitems": lambda: int(pick([0, 1, 1, 2, 3, 4])),
    "sign": lambda: pick(["-", "+", " "]),
    "floatmode": lambda: pick(["fixed", "unique", "maxprec", "maxprec_equal"]),
    "legacy": lambda: pick(LEGACY),
}
SCOPE = COMMON | {
    "linewidth": lambda: int(rng.integers(1, 120)),
    "suppress": lambda: chance(0.5),
    "nanstr": lambda: pick(["nan", "NaN", "", "not a number"]),
    "infstr": lambda: pick(["inf", "Inf", "", "\N{INFINITY}"]),
}
ARGUMENTS = COMMON | {
    "max_line_width": lambda: int(rng.integers(1, 120)),
    "suppress_small": lambda: chance(0.5),
    "separator": lambda: pick([" ", ", ", ",", "", "; \n", "\N{IDEOGRAPHIC SPACE}|"]),
    "prefix": lambda: pick(["", "x = ", "longer prefix\N{LATIN SMALL LETTER E WITH ACUTE}"]),
    "suffix": lambda: pick(["", ")", "suffix"]),
}


def random_text():
    """Characters that `repr` treats differently."""
    ranges = [(0, 0x20), (0x20, 0x7F), (0x20, 0x7F), (0x7F, 0x100), (0x100, 0x3000), (0xD800, 0xE000),
              (0xE000, 0x10000), (0x10000, 0x20000), (0x20000, 0x110000)]  # fmt: skip
    return "".join(chr(rng.integers(*pick(ranges))) for _ in range(rng.integers(0, 6)))


def main():
    for i in range(1500):
        d = random_dtype()
        a = random_array(d, random_shape())
        scope = some(SCOPE, pick([0, 0.15, 0.4]))
        kw = {"scope": scope} if scope else {}
        if i % 3 == 0:
            g.case("array2string", calls.array2string, a, **some(ARGUMENTS, pick([0.1, 0.4])), **kw)
        elif i % 3 == 1:
            g.case("array_repr", calls.array_repr, a, **kw)
        else:
            g.case("array_str", calls.array_str, a, **kw)
        if i % 6 == 0 and a.size and d.char != "T":
            g.case("scalars", calls.scalars, a.reshape(-1)[:8], **kw)
    for i in range(100):  # test_any_text
        a = np.array([random_text() for _ in range(rng.integers(1, 5))])
        width = int(rng.integers(5, 60))
        g.case("array2string", calls.array2string, a, max_line_width=width)
        if i % 4 == 0:
            g.case("array_repr", calls.array_repr, a.astype("U3"), scope={"legacy": pick(LEGACY)})
    g.save()


if __name__ == "__main__":
    with np.errstate(all="ignore"):
        main()
