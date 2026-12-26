"""The operators of Python's types, as the loops for objects call them: every ufunc with such a
loop on pairs of values, and conversions of values to text, bool and hashes."""

import datetime as dt
import math

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "object_values", duplicates="skip")
texts = Golden("core", "object_values_texts", duplicates="skip")
times = Golden("core", "object_values_times", duplicates="skip")
rng = g.rng

NUMBERS = [
    True, False, 0, 1, -1, 2, 3, -7, 100, 2**31, 2**53 + 1, 2**63 - 1, -(2**63), 2**63, 2**70 + 1,
    -(2**70), 10**30, 3 * 2**1030, -(5**300), 0.0, -0.0, 1.0, 0.5, -2.5, 7.0, 0.1, 1e-310, 1e22, 1e300,
    -1.7976931348623157e308, 9007199254740992.0, float("inf"), float("-inf"), float("nan"), 0j, 1j,
    1 + 0j, -2.5 + 3j, complex(-0.0, -0.0), complex("nan"), complex("inf+nanj"), 1e200 + 1e200j,
]
OTHERS = [
    None, "", "ab", "3", "%d", "\u00e9\U0001f600", "\udc80", b"", b"ab", b"\xff", (), (1,), (1, 2), (1, "a"),
    (1.0, 2.0), [], [1], [1, 2], [None, [3]],
    dt.date(2020, 2, 29), dt.date(1, 1, 1), dt.date(9999, 12, 31), dt.datetime(2020, 2, 29, 12, 30, 5, 7),
    dt.datetime(2020, 2, 29), dt.timedelta(0), dt.timedelta(-3, 5, 6), dt.timedelta(1), dt.timedelta(999999999),
]
NUMPY = [
    np.int8(-128), np.int8(3), np.uint8(200), np.int64(2**62), np.uint64(2**63), np.bool(True),
    np.float32(1.5), np.float64(2.5), np.float64("nan"), np.float16(0), np.complex64(1 - 2j), np.str_("ab"),
    np.bytes_(b"ab"), np.datetime64("2020-02-29", "D"), np.timedelta64(5, "h"),
    np.array(3), np.array([1, 2]), np.array([1.5, -2.5], "f"), np.array([1, None], object),
]
VALUES = NUMBERS + OTHERS

UNARY = [u for u in vars(np).values() if isinstance(u, np.ufunc) and u.nin == 1 and "O->O" in u.types]
BINARY = [u for u in vars(np).values() if isinstance(u, np.ufunc) and u.nin == 2 and u.signature is None
          and ("OO->O" in u.types or "OO->?" in u.types)]
UNARY = sorted(set(UNARY + [np._core.umath._ones_like]), key=lambda u: u.__name__)
BINARY = sorted(set(BINARY), key=lambda u: u.__name__)
COMPARISONS = {np.equal, np.not_equal, np.less, np.less_equal, np.greater, np.greater_equal}


def objects(*values):
    a = np.empty(len(values), object)
    for i, v in enumerate(values):
        a[i] = v
    return a


def has_text(v):
    return isinstance(v, (str, bytes)) or isinstance(v, tuple) and any(has_text(x) for x in v)


def record(name, f, *args, **kwargs):
    first = [a[0] if isinstance(a, np.ndarray) else a for a in args]
    is_time = any(isinstance(a, (np.datetime64, np.timedelta64)) for a in first)
    # Text times a number is a ufunc if NumPy is asked, a repetition otherwise.
    is_numpy = any(isinstance(a, (np.generic, np.ndarray)) for a in first)
    is_text = f is np.multiply and is_numpy and any(has_text(a) for a in first)
    try:
        (times if is_time else texts if is_text else g).case(name, f, *args, **kwargs)
    except Unencodable as e:
        if "cannot record" not in str(e) and "longdouble" not in str(e):
            raise
    except ValueError as e:
        if "4300 digits" not in str(e):
            raise


def is_huge(u, x, y):
    if u in (np.gcd, np.lcm) and (isinstance(x, np.float16) or isinstance(y, np.float16)):
        return True  # NumPy never ends once a remainder is NaN.
    if u is np.multiply and any(isinstance(v, np.generic) for v in (x, y)) and any(
            isinstance(v, complex) and math.isinf(v.real) and math.isnan(v.imag) for v in (x, y)):
        return True  # The warnings depend on the alignment of temporary arrays.
    if u in (np.gcd, np.lcm) and any(isinstance(v, str) and v == "\udc80" for v in (x, y)):
        return True  # A message in Rust cannot hold half of a surrogate pair.
    return is_large(u, x, y)


def is_large(u, x, y):
    """Would the result be too large, or take too long to compute?"""
    def size(v):
        return abs(int(v)) if isinstance(v, (int, np.integer)) and not isinstance(v, np.timedelta64) else 0
    if u is np.power:
        return size(x) > 1 and size(y) > 400
    if u is np.left_shift:
        return size(x) > 0 and 400 < size(y) < 2**63
    sequence = (str, bytes, tuple, list)
    return u is np.multiply and any(isinstance(a, sequence) and len(a) > 0 and 100 < size(b) < 2**63
                                    for a, b in [(x, y), (y, x)])


def binary(u, x, y):
    if is_huge(u, x, y):
        return
    record(u.__name__, u, objects(x), objects(y))
    if u in COMPARISONS and rng.random() < 0.1:
        record(u.__name__, u, objects(x), objects(y), dtype=np.dtype("O"))


for u in UNARY:
    for v in VALUES + NUMPY:
        record(u.__name__, u, objects(v))

# Ufuncs whose only task is another operator than those of the others.
METHODS = {np.fmod, np.hypot, np.arctan2, np.logical_xor}
for u in BINARY:
    if u in METHODS:
        for x, y in [(1, 2), (2.5, None), ("ab", 1), (np.float64(2.5), 2), (np.float32(3), 2.0),
                     (np.array([1.5, 2]), 1), (None, None)]:
            binary(u, x, y)
        continue
    for x in NUMBERS:
        for y in NUMBERS:
            if u in (np.floor_divide, np.power) or rng.random() < 0.3:
                binary(u, x, y)
    for x in OTHERS:
        for y in OTHERS:
            if (type(x) is type(y) and u in COMPARISONS | {np.add, np.subtract, np.maximum}) or rng.random() < 0.15:
                binary(u, x, y)
        for y in NUMBERS:
            if u is np.multiply or rng.random() < 0.05:
                binary(u, x, y)
                binary(u, y, x)
    for x in NUMPY:
        for y in VALUES + NUMPY:
            if rng.random() < 0.15:
                binary(u, x, y)
            if rng.random() < 0.1:
                binary(u, y, x)
    # The error belongs to the first pair that has one.
    record(u.__name__, u, objects(3, 2, None, "a"), objects(1, 2, 3, 4))
    record(u.__name__, u, objects(*range(6)), objects(*range(3, 9)))
    record(u.__name__, u, objects(*range(6))[::-2], objects(7)[0])

# times by numbers
for x in [v for v in OTHERS if isinstance(v, (dt.date, dt.timedelta))]:
    for y in [3, -2, 0, 2.5, 0.1, True, 1e30, 10**12, float("nan"), dt.timedelta(7, 11), dt.timedelta(0, 0, 13)]:
        for u in [np.multiply, np.divide, np.floor_divide, np.remainder, np.add, np.subtract]:
            binary(u, x, y)
            binary(u, y, x)

# formats
for x, y in [("%s %5.2f", (1, 2.5)), ("%r", "a"), ("%s", None), ("%%", ()), ("%d", 2**70), ("%s", [1, "a"]),
             ("%d", "a"), ("%s %s", (1,)), ("%s", (1, 2)), ("%c", 65), ("%x", 255), ("%s", dt.date(2020, 1, 2)),
             ("%.3s", "abcdef"), ("%s", b"ab"), ("%a", "\u00e9")]:
    binary(np.remainder, x, y)

many = np.frompyfunc(divmod, 2, 2)
for x in NUMBERS + [dt.timedelta(5, 3), "a", None]:
    for y in NUMBERS + [dt.timedelta(0, 7), dt.timedelta(0), None]:
        if rng.random() < 0.4:
            record("divmod", many, objects(x), objects(y))

for name, f in [("hash", hash), ("bool", bool), ("str", str), ("repr", repr), ("conjugate", None),
                ("real", None), ("imag", None)]:
    for v in VALUES + NUMPY:
        if name == "str" and isinstance(v, str) and v == "\udc80":
            continue  # The same is true for the text here.
        if name == "hash" and isinstance(v, (str, bytes, dt.date, dt.timedelta, np.str_, np.bytes_, np.datetime64)):
            continue
        if name == "hash" and (v != v if not isinstance(v, np.ndarray) else False):
            continue  # depends on the address
        if name == "hash" and isinstance(v, (tuple, np.timedelta64)) and any(isinstance(x, str) for x in np.ravel(v).tolist()):
            continue
        if f is None:
            record(name, lambda a, name=name: getattr(np, name)(a) if name == "conjugate" else
                   np.frompyfunc(lambda x: getattr(x, name), 1, 1)(a), objects(v))
        else:
            record(name, lambda a, f=f: f(a[0]), objects(v))

g.save()
texts.save()
times.save()
