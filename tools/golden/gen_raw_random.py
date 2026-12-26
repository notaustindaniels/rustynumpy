"""Random golden cases for all of crates/core/src/raw: texts from small alphabets, formats, shapes,
layouts, dtypes and extreme numbers in combinations that the other generators do not list."""

import contextlib
import os
import tempfile
import warnings

import golden
import numpy as np
from golden import Golden, layouts, sample
from numpy._core.multiarray import _monotonicity, interp_complex

d = np.dtype
g = Golden("core", "raw_random", duplicates="skip")
rng = g.rng
name = os.path.join(tempfile.mkdtemp(), "data")
INTEGERS = golden.INTEGERS + golden.LONGLONGS
REALS = golden.BOOL + INTEGERS + golden.FLOATS
NUMBERS = REALS + golden.COMPLEX
WIDE = [0.0, -0.0, 1.0, -1.0, 5e-324, 1e-300, 1e300, -1.7e308, 1.7e308, np.inf, -np.inf, np.nan]


def pick(values):
    return values[rng.integers(len(values))]


def chance(p):
    return rng.random() < p


def words(parts, n):
    return "".join(pick(parts) for _ in range(rng.integers(0, n)))


def layout(a):
    """One of the ways to store `a`."""
    ways = list(layouts(a))
    return pick(ways)


def shape(ndim=4, most=11):
    return tuple(rng.integers(0 if chance(0.1) else 1, most, rng.integers(0, ndim)))


# --- numbers in texts ---

DIGITS = ["0", "1", "7", "9", "12", "255", "256", "65536", "2147483648", "9223372036854775808", "99999999999999999999"]
PIECES = [*DIGITS, ".", "e", "E", "+", "-", "-", "j", "j", "nan", "inf", "infinity", "(", ")", "x", "a", "_", " ", ",", "\n"]
GAPS = [" ", " ", ",", ",", "a", "a", "j", ";", "  ", "\t", "\n", "\x0b", "e", "1", "+", ".", "\xe9", "\0"]


def number():
    if chance(0.07):
        return words(PIECES, 6)
    out = pick(["", "", "", "-", "-", "+", " ", "- "])
    out += pick(DIGITS)
    if chance(0.3):
        out += "." + pick(["", *DIGITS])
    if chance(0.2):
        out += pick("eE") + pick(["", "+", "-"]) + pick(["0", "3", "22", "308", "324", "9999"])
    if chance(0.15):
        out += pick("+-") + pick(DIGITS) + pick(["j", "j", "j", "j", "", "J", " j", "a", "aa"])
    elif chance(0.05):
        out += "j"
    return out


def read(data, start, **kw):
    with open(name, "wb") as f:
        f.write(data)
    with open(name, "rb") as f:
        f.seek(start)
        return np.fromfile(f, **kw), f.tell()


def text():
    gap = words([c for c in GAPS if c != "\0"], 4) or " "
    parts = [number() for _ in range(rng.integers(0, 6))]
    data = parts[0] if parts else ""
    for p in parts[1:]:
        # Mostly the separator, with other white space.
        data += (pick([f" {gap}", f"{gap} \n", gap.strip() or " ", words(GAPS, 3)]) if chance(0.3) else gap) + p
    data += pick(["", "", "", "", " ", gap, "x"])
    dtype = pick([*NUMBERS, *golden.COMPLEX, *golden.COMPLEX, d("M8[s]"), d("m8")])
    kw = {"sep": gap}
    if chance(0.5):
        kw["count"] = int(rng.integers(-2, 5))
    data = data.encode("latin1")
    g.case("fromfile", read, data, int(rng.integers(0, 3)) if chance(0.2) else 0, dtype=dtype, **kw)
    if kw.get("count", -1) >= 0:
        with contextlib.suppress(ValueError):
            if len(np.fromstring(data, dtype, sep=gap)) < kw["count"]:
                return  # the end is not initialised
    g.case("fromstring", np.fromstring, data, dtype, **kw)


# --- formats ---

STRUCTURED = [d([("a", ">i2"), ("b", "f4")]), d([("s", "S3"), ("u", "U2"), ("t", "M8[ms]")])]
WRITTEN = NUMBERS + golden.LONGLONGS + golden.DATETIMES + golden.TIMEDELTAS + golden.STRINGS + [d("V3"), *STRUCTURED]


def format():
    out = words(["x", "%%", " ", "é" if chance(0.1) else "e"], 3)
    for _ in range(1 if chance(0.9) else 2):
        out += "%" + words("#0- +", 3) + pick(["", "", "1", "7", "30"])
        out += pick(["", "", ".", ".0", ".1", ".3", ".17", ".40"]) + pick(["", "", "", "l", "h"])
        out += pick("diouxXeEfFgGcrsa" + "s" * 4 + "b*(")
    return out + words(["|", "%%", "%"], 2)


def write(a, sep, format):
    with open(name, "wb") as f:
        a.tofile(f, sep, format)
    with open(name, "rb") as f:
        return f.read()


def formatted():
    dtype = pick(WRITTEN)
    n = shape(3, 4)
    if dtype.names:
        a = np.zeros(n, dtype)
        for field in dtype.names:
            a[field] = sample(dtype[field], n, rng)
    elif dtype.kind == "V":
        a = np.frombuffer(rng.bytes(3 * int(np.prod(n))), dtype).reshape(n)
    else:
        a = sample(dtype, n, rng)
    a = layout(a)
    g.case("tofile", write, a, pick(["", ",", " ", "ab"]), format() if chance(0.8) else "")


# --- everything else ---


def bits():
    a = np.where(rng.random(n := shape(4, pick([4, 11, 30]))) < 0.5, 0, rng.integers(0, 256, n)).astype("u1")
    axis = None if chance(0.3) else int(rng.integers(-a.ndim - 1, a.ndim + 1))
    order = pick(["big", "little"])
    if chance(0.5):
        kw = {"axis": axis, "bitorder": order}
        if chance(0.6):
            kw["count"] = int(rng.integers(-20, 100))
            with contextlib.suppress(ValueError):
                if kw["count"] > 0 and np.unpackbits(a, axis=axis).size == 0:
                    return  # not initialised
        g.case("unpackbits", np.unpackbits, layout(a), **kw)
    else:
        dtype = pick(golden.BOOL + INTEGERS)
        a = a.astype(dtype) << (rng.integers(0, 8 * dtype.itemsize - 8, n).astype(dtype) if dtype.itemsize > 1 else 0)
        g.case("packbits", np.packbits, layout(a.astype(dtype)), axis=axis, bitorder=order)


def counts():
    n = int(rng.integers(0, 30))
    a = rng.integers(-1 if chance(0.1) else 0, pick([1, 5, 100]), n).astype(pick(REALS if chance(0.2) else INTEGERS))
    w = None
    if chance(0.6):
        w = layout(sample(pick(NUMBERS), n if chance(0.95) else n + 1, rng))
    g.case("bincount", np.bincount, layout(a), weights=w, minlength=int(rng.integers(-1, 60)))


def numbers(dtype, n, most=20):
    """Sorted numbers, some of them equal, and sometimes extreme ones."""
    dtype = d(dtype)
    a = rng.integers(0 if dtype.kind in "ub" else -most, most, n).astype("f8")
    if dtype.kind == "f" and chance(0.5):
        a += rng.normal(size=n)
    if dtype.kind == "f" and chance(0.3):
        a = np.where(rng.random(n) < 0.3, rng.choice(WIDE, n), a).astype(dtype)
    if dtype.kind in "iu" and chance(0.3):
        info = np.iinfo(dtype)
        ends = np.array([info.min, info.max, info.max - 1, info.max // 2], dtype)
        return np.sort(np.where(rng.random(n) < 0.3, rng.choice(ends, n), a.astype(dtype)))
    return np.sort(a.astype(dtype))


def digits():
    bins = numbers(pick(REALS), int(rng.integers(0, 14)))
    if chance(0.5):
        bins = bins[::-1].copy()
    if chance(0.1):
        bins = rng.permutation(bins)
    x = rng.permutation(numbers(pick(REALS), int(rng.integers(0, 25))))
    if chance(0.3):
        x = x.reshape(-1, 1)
    g.case("digitize", np.digitize, layout(x), layout(bins), right=chance(0.5))
    g.case("monotonicity", _monotonicity, layout(bins))


def lines():
    n = int(rng.integers(0, 25))
    kind = pick(["f8", "f8", "f8", "f4", "e", "i8", "u8", "i1", "?"])
    xp = numbers(kind, n)
    if chance(0.1):
        xp = rng.permutation(xp)
    m = int(rng.integers(0, 2 * n + 2))
    x = numbers("f8", m)
    if n and chance(0.5):
        x = np.where(rng.random(m) < 0.5, rng.choice(xp, m), x)
    if chance(0.6):
        x = rng.permutation(x)
    f = rng.choice(WIDE, n) if chance(0.3) else rng.normal(size=n) * 10.0 ** rng.integers(-5, 5)
    ends = {k: pick([None, 0.5, -3, np.nan, True]) for k in ("left", "right") if chance(0.4)}
    complex = chance(0.4)
    if complex:
        f = f + 1j * rng.choice([0.0, 1.5, np.inf], n)
        ends = {k: 2 - 1j if chance(0.3) else v for k, v in ends.items()}
    elif chance(0.2):
        f = np.round(f).astype(pick(["f4", "f8", "e"]))
    args = [layout(a) for a in (x, xp, f)]
    if complex and chance(0.3):
        g.case("interp_complex", interp_complex, *args, **ends)
    elif chance(0.4):
        period = pick([1.0, 7.5, -3, 1e-3, 1e308])
        # Equal points come in an order that depends on the CPU.
        if len(np.unique(np.asarray(xp, "f8") % period)) == len(xp):
            g.case("interp", np.interp, *args, period=period, **ends)
    else:
        g.case("interp", np.interp, *args, **ends)


def buffers():
    dtypes = golden.ALL_DTYPES + golden.STRUCTURED + [d(">i4"), d("S1"), d("U1"), d((">i2", 3))]
    dtype = pick([t for t in dtypes if not t.hasobject])
    if chance(0.5):
        data = rng.bytes(rng.integers(0, 60))
    else:
        t = pick(NUMBERS + golden.DATETIMES + golden.STRINGS)
        data = sample(t, shape(3, 5), rng)
        data = layout(data)
    kw = {}
    if chance(0.6):
        kw["count"] = int(rng.integers(-2, 9))
    if chance(0.6):
        kw["offset"] = int(rng.integers(-1, 33))
    g.case("frombuffer", np.frombuffer, data, dtype, **kw)


def digit_texts():
    v = int.from_bytes(rng.bytes(rng.integers(1, 20)), "little") * pick([1, -1])
    if chance(0.3):
        v = pick([1, -1]) * 2 ** int(rng.integers(0, 130)) + int(rng.integers(-1, 2))
    g.case("base_repr", np.base_repr, v, int(rng.integers(1, 38)), padding=int(rng.integers(-1, 5)))
    width = None if chance(0.1) else v.bit_length() + int(rng.integers(-2, 9))
    g.case("binary_repr", np.binary_repr, v, width)


def main(n):
    warnings.simplefilter("ignore")  # Those of the calls are recorded nevertheless.
    for make, share in (
        (text, 14), (formatted, 10), (bits, 5), (counts, 3), (digits, 4), (lines, 8), (buffers, 4), (digit_texts, 2),
    ):  # fmt: skip
        for _ in range(n * share):
            with contextlib.suppress(golden.Unencodable):
                make()
    g.save()


if __name__ == "__main__":
    main(50)
