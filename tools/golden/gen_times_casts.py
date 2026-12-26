"""Golden cases for conversions from, to and between dates and durations."""

import itertools

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "times_casts", duplicates="skip")
rng = g.rng
UNITS = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"]
UNITS += ["2Y", "3M", "7D", "25s", "10us", "generic"]
NAT = -(2**63)
MAX = 2**63 - 1
NUMBERS = "?bBhHiIlLqQefdgFD"
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe", "same_value"]


def times(kind, unit, ticks):
    return np.array(ticks, "i8").view(name(kind, unit))


def name(kind, unit):
    return f"{kind}8" if unit == "generic" else f"{kind}8[{unit}]"


def as_dtype(name):
    """A class for names without a size or unit, as `ndarray.astype` takes them."""
    return np.dtype(name)


def astype(a, dtype, **kwargs):
    try:
        g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, as_dtype(dtype), **kwargs)
    except Unencodable as error:
        if "longdouble" not in str(error):
            raise


def copyto(dst, src, casting="unsafe"):
    g.case("copyto", lambda dst, src, casting: np.copyto(dst, src, casting=casting), dst, src,
           casting=casting, mutates=0)


TICKS = [0, 1, -1, 7, -7, 59, -61, 1000, -3000, 14609, -141428, NAT]
LARGE = [MAX, -MAX, 2**62, -(2**62), 2**53, 10**12, -(10**15), 10**17]

# --- between units ----------------------------------------------------------------------

for kind in "mM":
    for u, v in itertools.product(UNITS, repeat=2):
        astype(times(kind, u, TICKS), name(kind, v))
        astype(times(kind, u, [int(rng.integers(-(10**9), 10**9)) for _ in range(3)]), name(kind, v))
        for t in rng.choice(LARGE, 2, replace=False):
            astype(times(kind, u, [int(t)]), name(kind, v))
        for casting in CASTINGS:
            astype(times(kind, u, [365, NAT]), name(kind, v), casting=casting)
    for u, casting in itertools.product(["s", "generic"], CASTINGS):
        other = "mM"[kind == "m"]
        astype(times(kind, u, [365, NAT]), name(other, u), casting=casting)
for u, v in itertools.product(["Y", "D", "s", "generic"], repeat=2):
    astype(times("m", u, TICKS), name("M", v))
    astype(times("M", u, TICKS), name("m", v))

# --- numbers ----------------------------------------------------------------------------

FLOATS = [0.0, -0.0, 1.5, -2.9, 1e10, np.nan, np.inf, -np.inf, 1e19, -1e300]
for kind, char in itertools.product("mM", NUMBERS):
    for unit in ["s", "generic"]:
        astype(times(kind, unit, TICKS), char)
        astype(times(kind, unit, LARGE), char)
        values = np.array(FLOATS if char in "efdgFD" else [0, 1, 5, 100, 127])
        with np.errstate(all="ignore"):
            values = values.astype(char)
        if char != "g":
            astype(values, name(kind, unit))
        for casting in CASTINGS if char != "g" else ["unsafe"]:
            astype(times(kind, unit, [1, 0]), char, casting=casting)
            astype(np.array([1, 0], char), name(kind, unit), casting=casting)
    astype(special(char)[:12] if char in "efdFD" else special(char) if char != "g" else np.ones(2, "g"), f"{kind}8[ms]")

# --- to text ------------------------------------------------------------------------------

for kind, unit in itertools.product("mM", UNITS):
    a = times(kind, unit, TICKS)
    for target in ["S", "U", "S40", "U40", ">U30", "S5", "U3", "S1", "U12"]:
        for part in [a, a[:1].copy(), a[-1:].copy(), a[3:5].copy()]:
            astype(part, target)
    for casting in CASTINGS:
        astype(a, "S50", casting=casting)
        astype(a, "U4", casting=casting)
    for t in LARGE[:4]:
        astype(times(kind, unit, [t]), "S")
for n in range(1, 28):
    a = np.array(["2011-03-12T13:20:33.123456", "-0044-03-15", "NaT", "12345-01-01"], "M8[us]")
    for i, target in itertools.product(range(4), "SU"):
        copyto(np.full(2, "zz" * n, f"{target}{n}"), a[[i]].copy())
        copyto(np.full(2, "z" * n, f"{target}{n}"), times("m", "s", [-12345]))

# --- from text ----------------------------------------------------------------------------

TEXTS = """1950-03-12|1950-03-12T13|1950-03|1950|0001-01-01|-0001-01-01|1970-01-01T00:00:00.001|2010-3|
1980-02-29T01:02:03|1980-02-29 01:02:03|+1980-02-29T01:02:03|-1980-02-29 01:02:03|+1980-02-29 01:02:03Z|
1980-02-29 00:32:03-0130|1980-02-29 00:02:03+01:30|1977-03-02T12:30-0230|badvalue|1980X|1980-|1980-00|
1980-13|1980-02-30|1980-02-03 25|1980-02-03 01:60|1980-02-03 01:01:60|2032-07-18T12:23:34.123456|2017|NaT|
nat|NAT| NaT|2010-03-12T01:30:15.123456789012345678|2010-03-12T01:30:15.1234567890123456789|| |5|-17|0|1.5|
99999|999999999999999|99999999999999999999|2011-03-12T01:30Z |2011-12-31T23:59:59.999999999|1e3|0x10| 12|
12 |+3|1_000|\t7\n|-|9223372036854775807|-9223372036854775808|-9223372036854775809""".replace("|\n", "|").split("|")
WIDE = ["2011\u00e9", "\u4e2d2011", "\U0001f600", "2011\0-03", "\0", "\ud800", "\u0665", "20\xa01", "\u2003" + "5"]
RAW = [b"\xff", b"2011\xc3\xa9", b"5\xff", b"\xd9\xa5", b"2011\0-03"]
for text in TEXTS + WIDE + RAW:
    kinds = "S" if isinstance(text, bytes) else "SU" if text.isascii() else "U"
    for k in kinds:
        a = np.array([text], k)
        targets = ["M8", "m8", "M8[s]", "m8[s]", ">M8[D]", ">m8[D]"]
        targets += [f"M8[{u}]" for u in rng.choice(UNITS[:-1], 3, replace=False)]
        for target in targets:
            astype(a, target)
        for casting in CASTINGS[2:]:
            astype(a, "M8[h]", casting=casting)
            astype(a, "m8[h]", casting=casting)
LISTS = [["2011", "2012-03", "NaT"], ["2011-01-01", "2011-01-01T01"], ["2011", "", "2012"], [], ["NaT", ""],
         ["2011", "bad", "2012-02"], ["2011-01-01T00:00:00.1", "2010"], ["today", "x"], ["1", "NaT", "3"], ["1", "x"],
         ["2011-01-01"] * 40, ["2011-01-01"] * 20 + ["bad"] + ["2011"] * 19]
for texts, k, target in itertools.product(LISTS, ["S", "U", ">U"], ["M8", "m8", "M8[s]", "m8[s]", "M8[D]"]):
    if k == ">U":
        a = np.array(texts, "U" if texts else "U1")
        a = a.astype(a.dtype.newbyteorder(">"))
    else:
        a = np.array(texts, k if texts else k + "1")
    astype(a, target)
    if target != "M8" and target != "m8":
        copyto(np.arange(a.size).astype(target), a)
two = np.array([["2011", "2011-02"], ["2011-02-03", "NaT"]])
for a in layouts(two):
    astype(a, "M8")
    astype(a, "M8[h]")

# --- layouts and byte orders --------------------------------------------------------------

for kind in "mM":
    base = times(kind, "D", rng.integers(-9999, 99999, (3, 4)))
    for a in layouts(base):
        for target in [name(kind, "D"), name(kind, "h"), ">" + name(kind, "M" if kind == "M" else "W"), "S30", "i8", ">f4"]:
            astype(a, target)
    for u, v in itertools.product(UNITS[2:7] + ["generic"], repeat=2):
        for swaps in ["><", "<>", ">>"]:
            astype(times(kind, u, TICKS).astype(swaps[0] + name(kind, u)), swaps[1] + name(kind, v))
            copyto(np.zeros(12, swaps[1] + name(kind, v)), times(kind, u, TICKS).astype(swaps[0] + name(kind, u)))
    for n in [31, 100, 500]:
        a = times(kind, "s", rng.integers(-(10**10), 10**10, n))
        for v in ["ms", "m", "D", "25s"]:
            astype(a, name(kind, v))
x = np.arange(24).astype("M8[D]")
g.case("copyto", lambda dst, src, casting: np.copyto(dst, src, casting=casting), x[2:12], x[:10],
       casting="unsafe", mutates=0)

# --- fields and subarrays ----------------------------------------------------------------------

record = np.array([("2011-01-01", 5), ("NaT", -7)], [("a", "M8[D]"), ("b", "m8[s]")])
for target in [[("a", "M8[s]"), ("b", "m8[ms]")], [("a", "S20"), ("b", "i4")], [("a", "M8"), ("b", "m8")]]:
    for casting in CASTINGS[2:]:
        astype(record, target, casting=casting)
astype(times("M", "D", [1, 2]), np.dtype(("M8[h]", (2,))))

# --- which casts exist ---------------------------------------------------------------------

NAMES = [name(k, u) for k in "mM" for u in UNITS] + [">M8[s]", ">m8[s]", ">M8", "i8", "S4", "U30", "S", "f8", "?", "u4"]
for a, b in itertools.product(NAMES, repeat=2):
    if rng.random() < 0.6 and {a[-1], b[-1]} != {"8"}:
        g.case("can_cast", lambda a, b: [np.can_cast(a, b, c) for c in CASTINGS[:-1]], np.dtype(a), np.dtype(b))
g.save()
