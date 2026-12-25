"""Units, metadata, calendar conversions and casts of datetime64/timedelta64."""

import datetime
import itertools
import random
import struct

import golden
import numpy as np

import datetime_internals as d

rng = random.Random(20250917)
MAX = 2**63 - 1
TIME_UNITS = d.UNITS[:-1]
CASTINGS = list(d.CASTING)
NAT = d.NAT


def dtype(code, meta):
    return np.dtype(f"{code}[{meta[1]}{meta[0]}]")


def some_values(n):
    """Values of every magnitude, including the limits."""
    edges = [0, 1, -1, 2, -2, 6, 7, -7, 11, 12, -12, 13, NAT, NAT + 1, NAT + 2, MAX, MAX - 1]
    out = list(edges)
    while len(out) < n:
        out.append(rng.randrange(-(2 ** rng.randint(1, 63)) + 1, 2 ** rng.randint(1, 63)))
    return out[:n]


# --- values <-> fields ----------------------------------------------------------------


def fields_records():
    for unit in TIME_UNITS:
        for num in [1, 2, 7, 25, 1000, 86400, 2**31 - 1]:
            values = some_values(170 if num == 1 else 60)
            limit = MAX // num
            values += [limit, limit + 1 if num > 1 else 5, -limit, -limit - (num > 1)]
            ok, fields, back, errors = [], [], [], set()
            for v in values:
                r = d.outcome(d.to_fields, (unit, num), v)
                ok.append("r" in r)
                fields += r.get("r", [0] * 9)
                # Not always the same value: NumPy overflows near the lower limit.
                back.append(d.from_fields((unit, num), r["r"]) if "r" in r else 0)
                if "e" in r:
                    errors.add(tuple(r["e"]))
            assert len(errors) <= 1
            yield {
                "f": "to_fields", "meta": [unit, num], "v": golden.raw(values, "i8"),
                "ok": golden.raw(ok, "b1"), "r": golden.raw(fields, "i8"),
                "back": golden.raw(back, "i8"), "e": next(iter(errors), None),
            }
    for num in [1, 1000]:
        for v in [0, 5, NAT]:
            yield {"f": "to_fields1", "meta": ["generic", num], "v": v} | d.outcome(
                d.to_fields, ("generic", num), v
            )

    # The first and last days on which the fast algorithm is used, century and leap days.
    days = [-12699422, -12699423, 1061042401, 1061042402, -719468, -719528, 0, 59, 10957, 11016]
    days += [rng.randrange(-12699422, 1061042402) for _ in range(300)]
    days += [rng.choice([-1, 1]) * rng.randrange(2 ** rng.randint(24, 60)) for _ in range(150)]
    days += range(-150000, 150000, 397)
    flat = [x for v in days for x in d.to_fields(("D", 1), v)[:3]]
    yield {"f": "civil", "days": golden.raw(days, "i8"), "r": golden.raw(flat, "i8")}

    fields = [[1970, 1, 1] + [0] * 6, [NAT, 1, 1] + [0] * 6, [MAX, 12, 31, 23, 59, 59, 0, 0, 0]]
    for _ in range(300):
        year = rng.choice(
            [rng.randint(1900, 2100), rng.randint(1965, 1975), rng.randint(-10000, 10000),
             rng.choice([-1, 1]) * rng.randrange(2 ** rng.randint(1, 62))]
        )
        month = rng.randint(1, 12)
        length = [31, 28 + d.is_leapyear(year), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
        fields.append(
            [year, month, rng.choice([1, length, rng.randint(1, length)]), rng.randrange(24),
             rng.randrange(60), rng.randrange(60)]
            + [rng.choice([0, 999999, rng.randrange(10**6)]) for _ in range(3)]
        )
    yield {
        "f": "days", "fields": golden.raw(sum(fields, []), "i8"),
        "days": golden.raw([d.days(f) for f in fields], "i8"),
        "minutes": golden.raw([d.minutes(f) for f in fields], "i8"),
        "leap": golden.raw([bool(d.is_leapyear(f[0])) for f in fields], "b1"),
    }
    values = {}
    for unit, num in itertools.product(TIME_UNITS, [1, 3, 86400]):
        r = [d.from_fields((unit, num), f) for f in fields]
        values[f"[{num}{unit}]"] = golden.raw(r, "i8")
    yield {"f": "from_fields", "fields": golden.raw(sum(fields, []), "i8"), "r": values}
    for f in fields[:3]:
        yield {"f": "from_fields1", "meta": ["generic", 1], "fields": f} | d.outcome(
            d.from_fields, ("generic", 1), f
        )


# --- metadata -------------------------------------------------------------------------


METADATA = [
    "", "generic", "[generic]", "[7generic]", "7generic", "[generic/7]", "generic/7", "D", "[D]",
    "[25s]", "25s", "[10us/3]", "[10us/4]", "[us/100]", "s/100", "s/100]", "s/100]abc", "[μs]", "μs",
    "[Y/4]", "[Y/13]", "[3Y/73]", "[M/2]", "[M/15]", "[3M/40]", "[W/7]", "[3W/14]", "[5W/140]",
    "[D/12]", "[D/120]", "[3D/960]", "[h/30]", "[3h/300]", "[m/30]", "[3m/300]", "[s/100]",
    "[3s/10000]", "[fs/100]", "[3fs/10000]", "[as/10]", "[as/1]", "[W/11]", "[0s]", "[-5s]", "-5s",
    "[ 5s]", "[\t5s]", "[+5s]", "[5 s]", "[5]", "5", "[]", "[", "]", "[D", "D]", "[D]]", "[D]x",
    "x[D]", "[]x", "[s/", "[s/]", "[s/x]", "[s/5x]", "[s/-10]", "[D/-1]", "[s/ 10]", "[/5]", "/5",
    "[2147483647s]", "[2147483648s]", "[4294967297s]", "[99999999999999999999s]",
    "[s/4294967396]", "[2147483647Y/12]", "[2147483647M/2]", "[Y/12]x", "[x]", "[5x]", "x", "min",
    "S", "MS", "Ms", "[Generic]", "ns ", " ns", "[1e3s]", "[1.5s]", "3é", "[é]", "[ms", "8]",
    "[25s/3]",
]


def metadata_records():
    texts = [t.encode() for t in METADATA] + [b"5\0s", b"[s\0]", b"\xff", b"[\xffs]", b"[s]\0"]
    texts += [f"[{n}{u}]".encode() for u in TIME_UNITS for n in (1, 13)]
    texts += [
        f"[{rng.choice(['', 3, 20])}{u}/{n}]".encode()
        for u in d.UNITS
        for n in [2, 5, 7, 8, 9, 12, 13, 17, 60, 73, 86400, 10**6, 10**7, 2**31 - 1]
    ]
    for t in texts:
        yield {"f": "parse", "t": golden.raw_bytes(t)} | d.outcome(d.parse_metadata, t)
        yield {"f": "parse_metastr", "t": golden.raw_bytes(t)} | d.outcome(d.parse_typestr_metadata, t)

    def tuple_metadata(*t):
        return list(np.datetime_data(np.datetime64("NaT", t)))

    for unit, num, den in itertools.product(["Y", "W", "s", "as", "μs", "x"], [-1, 0, 1, 25], [0, 1, 2, 7]):
        args = (unit, num, den, None)
        yield {"f": "tuple", "u": unit, "num": num, "den": den} | d.outcome(tuple_metadata, *args)

    for unit in d.UNITS:
        for num in [1, 2, 25, 2**31 - 1]:
            dt = dtype("M8", (unit, num))
            # Without brackets the text only appears in the repr of a scalar NaT.
            text = repr(np.array(NAT, "i8").view(dt)[()])
            yield {
                "f": "metastr", "meta": [unit, num], "r": dt.str.removeprefix("<M8"),
                "repr": text,
            }

    for t in ["M8", "m8", "M8[D]", "m8[7s]", "datetime64", "timedelta64[us/10]", "datetime64[x]",
              "M8D", "m8[", "timedelta64x"]:
        yield {"f": "typestr", "t": t} | d.outcome(lambda: typestr(t))


def typestr(t):
    dt = np.dtype(t)
    return [dt.kind, *np.datetime_data(dt)]


def pairs():
    """All pairs of units plus random multiples."""
    for a, b in itertools.product(d.UNITS, d.UNITS):
        yield (a, 1), (b, 1)
        for _ in range(3):
            nums = [2, 3, 7, 12, 24, 25, 60, 365, 1000, 10**6, 2**31 - 1, rng.randint(1, 2**31 - 1)]
            yield (a, rng.choice(nums)), (b, rng.choice(nums))
    for a, b in [((1000, "ms"), (1, "s")), ((2001, "ms"), (2, "s")), ((10**6, "us"), (1, "s")),
                 ((10**9, "ns"), (1, "s")), ((3 * 10**8, "as"), (3, "ns")), ((2, "Y"), (24, "M")),
                 ((1000, "s"), (1, "m")), ((7, "D"), (1, "W")), ((1, "W"), (7, "D"))]:
        yield (a[1], a[0]), (b[1], b[0])


def raw_flags(flags):
    return "".join("1" if f else "0" for f in flags)


def pair_records():
    cast_impl = {
        k: np._core._multiarray_umath._get_castingimpl(type(np.dtype(k)), type(np.dtype(k)))
        for k in ("M8", "m8")
    }

    for a, b in pairs():
        record = {"f": "pair", "a": a, "b": b}
        record["factor"] = d.outcome(d.factor, a, b)
        record["gcd"] = [
            d.outcome(d.gcd, a, b, s1, s2) for s1, s2 in itertools.product([0, 1], [0, 1])
        ]
        record["divides"] = raw_flags(d.divides(a, b, s) for s in (0, 1))
        record["cast"] = raw_flags(
            d.can_cast_metadata(k, a, b, c) for k in ("datetime", "timedelta") for c in CASTINGS
        )
        levels = []
        for k in ("M8", "m8"):
            da, db = dtype(k, a), dtype(k, b)
            for to in (db, db.newbyteorder()):
                casting, _, view = cast_impl[k]._resolve_descriptors((da, to))
                levels.append([int(casting), view is not None])
        record["levels"] = levels
        yield record
    for a, b in itertools.product(d.UNITS, d.UNITS):
        yield {
            "f": "units", "a": a, "b": b,
            "r": raw_flags(
                d.can_cast_units(k, a, b, c) for k in ("datetime", "timedelta") for c in CASTINGS
            ),
        }
    for k in ("datetime", "timedelta"):
        for a, b, c in [(("Y", 1), ("D", 1), "safe"), (("generic", 1), ("s", 5), "no"),
                        (("s", 5), ("generic", 1), "same_kind"), (("ms", 7), ("s", 1), "equiv"),
                        (("ms", 7), ("s", 1), "same_value"), (("D", 1), ("M", 2), "same_kind"),
                        (("D", 1), ("M", 2), "unsafe"), (("D", 2), ("h", 5), "safe")]:
            yield {"f": "check", "k": k, "a": a, "b": b, "c": c} | d.outcome(d.check_cast, k, a, b, c)
    # Multipliers that only odd metadata strings produce.
    for a, b in [(("s", 0), ("s", 5)), (("s", 0), ("ms", 5)), (("s", 0), ("s", 0)),
                 (("ms", -100), ("s", 5)), (("ms", -100), ("ms", 30)), (("W", -2), ("Y", 1))]:
        yield {"f": "odd_gcd", "a": a, "b": b} | d.outcome(d.gcd, a, b, 0, 0)


# --- casts ----------------------------------------------------------------------------


def copy_cast(array, to):
    # `astype` would replace a generic unit by that of the array.
    out = np.zeros(1, to)
    np.copyto(out, array, casting="unsafe")
    return int(out.view("i8")[0])


def cast_records():
    metas = [(u, 1) for u in d.UNITS] + [("s", 25), ("ms", 1000), ("D", 7), ("M", 3), ("h", 2**31 - 1)]
    for src, dst in itertools.product(metas, metas):
        try:
            num, denom = d.factor(src, dst)
        except (ValueError, OverflowError):
            num, denom = 1, 1
        limit, low = MAX // num, (MAX - denom + 1) // num
        values = [NAT, 0, 1, -1, limit, -low, 19000, rng.randrange(-(2**40), 2**40)]
        if limit < MAX:
            values += [limit + 1, -low - 1]
        values += [rng.randint(-low, limit) for _ in range(2)]
        for kind, code in (("datetime", "M8"), ("timedelta", "m8")):
            array = np.array(values, "i8").view(dtype(code, src))
            results = []
            for i, v in enumerate(values):
                scalar = d.outcome(d.cast, kind, src, dst, v)
                whole = d.outcome(copy_cast, array[i : i + 1], dtype(code, dst))
                results.append([scalar, whole])
            # Most results are numbers: store those compactly, and each error text once.
            errors = sorted({tuple(r["e"]) for pair in results for r in pair if "e" in r})
            yield {
                "f": "cast", "k": kind, "src": src, "dst": dst, "v": golden.raw(values, "i8"),
                "errors": errors,
                "which": [[errors.index(tuple(r["e"])) if "e" in r else -1 for r in p] for p in results],
                "r": golden.raw([[r.get("r", 0) for r in p] for p in results], "i8"),
            }


# --- Python values --------------------------------------------------------------------


def item(x):
    x = x.item()
    if x is None or isinstance(x, int):
        return x
    if isinstance(x, datetime.timedelta):
        return ["delta", x.days, x.seconds, x.microseconds]
    if isinstance(x, datetime.datetime):
        return ["datetime", x.year, x.month, x.day, x.hour, x.minute, x.second, x.microsecond]
    return ["date", x.year, x.month, x.day]


def python_records():
    for unit in d.UNITS:
        for num in [1, 7]:
            for v in some_values(17) + [rng.randrange(-(2**50), 2**50) for _ in range(8)] + [19000]:
                for code in ("M8", "m8"):
                    x = np.array(v, "i8").view(dtype(code, (unit, num)))
                    yield {"f": "item", "k": code, "meta": [unit, num], "v": v} | d.outcome(item, x)

    # NumPy shows the exploded form of a timedelta only through its hash.
    per_second = {u: 1000**i for i, u in enumerate(["s", "ms", "us", "ns", "ps", "fs", "as"])}
    for unit, scale in per_second.items():
        for num in [1, 7]:
            for v in [1, -1, 1002003004005006007, -(10**18) - 1] + [rng.randrange(-(2**60), 2**60) for _ in range(6)]:
                seconds, rest = divmod(v * num, scale)
                days, seconds = (0, seconds) if unit in ("fs", "as") else divmod(seconds, 86400)
                atto = rest * 10**18 // scale
                parts = [days, seconds, atto // 10**12, atto // 10**6 % 10**6, atto % 10**6]
                if parts[3:] == [0, 0] and abs(days) < 10**9:
                    continue  # hashed as datetime.timedelta, see "item"
                assert hash(np.timedelta64(v, (unit, num))) == hash(struct.pack("<qiiii", *parts))
                yield {"f": "parts", "meta": [unit, num], "v": v, "r": parts}

    # NumPy wants attributes, not datetime objects, so invalid dates can be tried too.
    class Duck:
        def __init__(self, **k):
            self.__dict__ |= k

    dates = [(2000, 2, 29), (1900, 2, 29), (2001, 2, 29), (2001, 0, 1), (2001, 13, 1), (2001, 4, 31),
             (2001, 4, 0), (-5, 12, 31), (2024, 7, 14)]
    for y, m, day in dates:
        r = d.outcome(lambda: int(np.datetime64(Duck(year=y, month=m, day=day), "D").view("i8")))
        yield {"f": "date", "a": [y, m, day]} | r
    for h, mi, s, us in [(0, 0, 0, 0), (23, 59, 59, 999999), (24, 0, 0, 0), (-1, 0, 0, 0), (0, 60, 0, 0),
                         (0, -1, 0, 0), (0, 0, 60, 0), (0, 0, -1, 0), (0, 0, 0, 10**6), (0, 0, 0, -1)]:
        duck = Duck(year=1999, month=3, day=7, hour=h, minute=mi, second=s, microsecond=us)
        r = d.outcome(lambda: int(np.datetime64(duck, "us").view("i8")))
        yield {"f": "datetime", "a": [1999, 3, 7, h, mi, s, us]} | r

    for args in [(0, 0, 1), (0, 0, 1000), (0, 1, 0), (0, 60, 0), (0, 3600, 0), (1, 0, 0), (7, 0, 0), (0, 0, 0),
                 (-1, 5, 7), (999999999, 86399, 999999), (-999999999, 0, 0)]:
        for meta in [None, ("us", 1), ("ms", 5), ("s", 1), ("h", 1), ("D", 1), ("W", 1), ("Y", 1), ("ns", 1)]:
            def convert():
                x = np.timedelta64(datetime.timedelta(*args), *([meta] if meta else []))
                return [int(x.view("i8")), *np.datetime_data(x.dtype)]

            yield {"f": "delta", "a": args, "meta": meta} | d.outcome(convert)

    values = [0, 1, -1, 10, -10, 3, 7, NAT, 100, MAX, -MAX]
    for start, stop, step in itertools.product(values, [0, 5, -5, 100, NAT, MAX], [1, -1, 3, -3, 10**17, 0, NAT, MAX]):
        span = stop - start
        if step not in (0, NAT) and 1000 < abs(span // step) and abs(span) <= MAX:
            continue  # would allocate a huge array
        args = [np.timedelta64(x, "s") for x in (start, stop, step)]
        yield {"f": "arange", "a": [start, stop, step]} | d.outcome(lambda: len(np.arange(*args)))

    for start, minutes in itertools.product(
        [[2000, 2, 29, 23, 59, 58, 1, 2, 3], [2001, 1, 1, 0, 0, 0, 0, 0, 0], [1999, 12, 31, 12, 30, 0, 0, 0, 0],
         [2001, 2, 28, 0, 0, 0, 0, 0, 0], [1900, 3, 1, 4, 5, 6, 0, 0, 0]],
        [0, 1, -1, 59, -60, 330, -345, 1439, -1439, 1440, -1440, 14400, -14400],
    ):
        # add_minutes_to_datetimestruct is what applies a manual time zone.
        text = d.make(start, 40, 1, 0, "s", minutes, "unsafe") if minutes != -1 else None
        if text:
            yield {"f": "add_minutes", "a": start, "m": minutes, "r": text.split(b"\0")[0].decode()}


golden.write_records("core", "datetime_fields", fields_records())
golden.write_records("core", "datetime_meta", itertools.chain(metadata_records(), pair_records()))
golden.write_records("core", "datetime_cast", cast_records())
golden.write_records("core", "datetime_python", python_records())
