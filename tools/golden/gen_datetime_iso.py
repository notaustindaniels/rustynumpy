"""Parsing and printing of ISO 8601 strings."""

import itertools
import os
import random
import time
import warnings

import golden
import numpy as np

import datetime_internals as d

rng = random.Random(8601)
CASTINGS = list(d.CASTING)

# From _core/tests/test_datetime.py.
NUMPY_TEST_STRINGS = """
1950-03-12|1950-03-12T13|1950-03|1950|0001-01-01|-0001-01-01|1970-01-01T00:00:00.001|1969-12-31|1600-03-01
1980-02-29T01:02:03|1980-02-29 01:02:03|+1980-02-29T01:02:03|-1980-02-29 01:02:03|+1980-02-29 01:02:03Z
-1980-02-29 01:02:03Z|1980-02-29 00:32:03-0130|1980-02-29 00:02:03+01:30|1980-02-29 00:32:03.506-02
1977-03-02T12:30-0230|badvalue|1980X|1980-|1980-00|1980-13|1980-1|1980-1-02|1980-Mor|1980-01-|1980-01-0
1980-01-00|1980-01-32|1979-02-29|1980-02-30|1980-03-32|1980-04-31|1980-05-32|1980-06-31|1980-07-32
1980-08-32|1980-09-31|1980-10-32|1980-11-31|1980-12-32|1980-02-03%|1980-02-03 q|1980-02-03 25
1980-02-03T25|1980-02-03 24:01|1980-02-03T24:01|1980-02-03 -1|1980-02-03 01:|1980-02-03 01:-1
1980-02-03 01:60|1980-02-03 01:60:|1980-02-03 01:10:-1|1980-02-03 01:01:60|1980-02-03 01:01:00+0661
1980-02-03 01:01:00+2500|1980-02-03 01:01:00-0070|1980-02-03 01:01:00-3000|1980-02-03 01:01:00-25:00
1980-03-23 20:00:00|1959-10-13|1959-10-13T12:34:56.789012345678901234|1969-12-31T23:59:57.789012345678901234
1970-01-01T00:00:05.789012345678901234|2032-07-18T12:23:34.123456|2032-07-18T12:23:34.12|2010-03-15T06:30
2011-03-12T13:20:33.123456789012345678|2017|NaT|nat|NAT|nAt|1971-01-01 00:00:00.000000000000000|2014
2367-12-31 12:00:00|2010-10|2011-06-23|2011-12-31T23:59:59
""".replace("\n", "|").strip("|").split("|")

ODD_STRINGS = [
    b"", b"-", b"+", b" ", b"--05", b"+-05", b"+-5", b" -1980", b"\t\n\v\f\r 1980-01", b"-1980 ", b"0", b"-0",
    b"00001", b"12345", b"-12345-06-07T08", b"99999999999999999999", b"-9223372036854775808",
    b"9223372036854775807", b"9223372036854775808-01-01", b"9223372036854775807-01-01T00-23:59",
    b"-9223372036854775807-01-01T00+01", b"-01-01", b"20100312", b"2010-03-12T", b"2010-03-12 ", b"2010-03-12t01",
    b"2010-03-12T1", b"2010-03-12T01 ", b"2010-03-12T01  \t\n", b"2010-03-12T01x", b"2010-03-12T01Z",
    b"2010-03-12T01Z ", b"2010-03-12T01ZZ", b"2010-03-12T01Z+01", b"2010-03-12T01z", b"2010-03-12T01 Z",
    b"2010-03-12T01+", b"2010-03-12T01+1", b"2010-03-12T01+01", b"2010-03-12T01+01:", b"2010-03-12T01+01:3",
    b"2010-03-12T01+01:30", b"2010-03-12T01+0130 ", b"2010-03-12T01+01 ", b"2010-03-12T01+01:30x", b"2010-03-12T01+24",
    b"2010-03-12T01+01:60", b"2010-03-12T01+ab", b"2010-03-12T01-", b"2010-03-12T01:3", b"2010-03-12T01:30:",
    b"2010-03-12T01:30:1", b"2010-03-12T01:30x", b"2010-03-12T01:30:15,5", b"2010-03-12T01:30:15.", b"2010-03-12T01:30:15.x",
    b"2010-03-12T01:30:15.Z", b"2010-03-12T01:30:15.1234567x", b"2010-03-12T01:30:15.1234567890123456789",
    b"2010-03-12T01:30:15.123456789012345678Z", b"2010-03-12T01:30:15.123456789012345678901-05", b"nat ", b"na",
    b"NaTs", b"notime", b"nows", b"to day", b"todays", b"2011\0-01", b"\0", b"2011-01\0", b"\xff", b"2011-\xc3\xa9",
    b"2011-01-01T01\xa0", "２０１１".encode(), b"0000-02-29", b"-0004-02-29", b"1900-02-29", b"2000-02-29",
    b"2000-12-31T23:59+0000", b"2000-12-31T23:59-0001", b"2001-01-01T00:00+0001", b"2001-02-28T23:59-23:59",
    b"2000-02-28T23:59-00:01", b"2000-03-01T00+0100", b"2000-12-31T23:59:59.999999-0001",
]


def random_string():
    sign = rng.choice(["", "", "", "-", "+"])
    year = rng.choice([f"{rng.randint(1, 9999):04}", str(rng.randrange(10**rng.randint(1, 19)))])
    text = f"{sign}{year}"
    parts = ["-%02d" % rng.randint(1, 12), "-%02d" % rng.randint(1, 31), "T%02d" % rng.randrange(24)]
    parts += [":%02d" % rng.randrange(60), ":%02d" % rng.randrange(60)]
    parts += ["." + "".join(rng.choice("0123456789") for _ in range(rng.randint(0, 19)))]
    count = rng.randint(0, 6)
    text += "".join(parts[:count])
    if count > 2 and rng.random() < 0.3:
        text += rng.choice(["Z", " ", "%+03d" % rng.randint(-23, 23), "%+03d:%02d" % (rng.randint(-23, 23), rng.randrange(60))])
    if rng.random() < 0.15:
        i = rng.randrange(len(text) + 1)
        text = text[:i] + rng.choice([" ", "-", "x", "7", ":", ""]) + text[i + rng.randint(0, 1) :]
    return text.encode()


def parse(text, unit, casting):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = d.outcome(d.parse, text, unit, casting)
    return r | {"w": [[w.category.__name__, str(w.message)] for w in caught]}


STRINGS = [s.encode() for s in NUMPY_TEST_STRINGS] + ODD_STRINGS + [random_string() for _ in range(700)]


def parse_records():
    for s in STRINGS:
        yield {"f": "parse", "t": golden.raw_bytes(s), "u": None, "c": "unsafe"} | parse(s, None, "unsafe")
    precision = "2010-03-12T01:30:15.123456789012345678"
    texts = [precision[:n] for n in (4, 7, 10, 13, 16, 19, 23, 26, 29, 32, 35, 38)] + ["NaT", "", "bad"]
    for text, unit, casting in itertools.product(texts, d.UNITS, CASTINGS):
        t = text.encode()
        yield {"f": "parse", "t": golden.raw_bytes(t), "u": unit, "c": casting} | parse(t, unit, casting)
    for text, unit, casting in itertools.product(["today", "ToDaY", "now", "NOW"], [None, *d.UNITS], CASTINGS):
        r = parse(text.encode(), unit, casting)
        if "r" in r:
            _, best, special = r["r"]
            r["r"] = [None, best, special]  # the date differs every day
        yield {"f": "clock", "t": text, "u": unit, "c": casting} | r

    # Scalars and arrays of strings.
    generic = [t for t in STRINGS if t.isascii() and b"\0" not in t][:260] + [b"NaT", b""]
    for t in generic:
        for unit in [None, ("s", 1), ("us", 25), ("M", 5), ("generic", 1)]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = d.outcome(scalar, np.datetime64, t.decode(), unit)
            r["w"] = [w.category.__name__ for w in caught]
            yield {"f": "datetime64", "t": t.decode(), "u": unit} | r
    for t in ["", "nat", "NaT", "5", "-17", " 12", "+3", "12 ", "x", "1.5", "0x10", "99999999999999999999",
              "-99999999999999999999", "9223372036854775807", "-9223372036854775808", "1950-03"]:
        for unit in [None, ("s", 1), ("Y", 3), ("generic", 1)]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = d.outcome(scalar, np.timedelta64, t, unit)
            r["w"] = [w.category.__name__ for w in caught]
            yield {"f": "timedelta64", "t": t, "u": unit} | r

    for t in ["2011-03-12T01:30", "2011\0-03", "\0", "2011é", "2011-03é中x", "中2011", "😀", "2011\0é", "20é1é",
              "2011-03-12T01:30Z", "bad"]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = d.outcome(lambda: int(np.array([t], "U").astype("M8[s]").view("i8")[0]))
        r["w"] = [w.category.__name__ for w in caught]
        yield {"f": "codepoints", "t": golden.raw([ord(c) for c in t], "u4")} | r

    # The unit of a string array.
    for _ in range(150):
        n = rng.randint(1, 4)
        texts = [rng.choice(generic).decode() for _ in range(n)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = d.outcome(lambda: list(np.datetime_data(np.array(texts, "U").astype("M8").dtype)))
        yield {"f": "combine", "t": texts} | r


def scalar(kind, text, unit):
    x = kind(text, *([unit] if unit else []))
    return [int(x.view("i8")), *np.datetime_data(x.dtype)]


# --- printing -------------------------------------------------------------------------


def random_fields():
    year = rng.choice([rng.randint(1970, 2100), rng.randint(-100, 12000), -5, 0, 7, -123, 9999, 10000, 1969,
                       rng.choice([-1, 1]) * rng.randrange(2**63)])
    fields = [year, rng.randint(1, 12), rng.randint(1, 28), rng.randrange(24), rng.randrange(60), rng.randrange(60)]
    fields += [rng.randrange(10**6) if rng.random() < 0.5 else rng.randrange(1000) * 1000 for _ in range(3)]
    keep = rng.randint(1, 9)
    return [f if i < keep else (1 if i < 3 else 0) for i, f in enumerate(fields)]


def make(size, fields, *args):
    """The text plus a flag whether bytes after its terminator are untouched."""
    out = d.make(fields, size, *args)
    text, nul, rest = out.partition(b"\0")
    assert rest == b"#" * len(rest)
    return [text.decode(), bool(nul)]


ZONES = ["UTC0", "IST-5:30", "CET-1CEST,M3.5.0,M10.5.0/3", "EST5EDT,M3.2.0,M11.1.0",
         "<-0330>3:30<-0230>,M3.2.0,M11.1.0", "LMT-0:19:32", "ABC24", "LMT0:00:59"]


def format_records():
    for unit in [None, *d.UNITS]:
        yield {"f": "strlen", "u": unit, "r": [d.strlen(0, unit), d.strlen(1, unit)]}

    nat = [d.NAT, 1, 1, 0, 0, 0, 0, 0, 0]
    for i in range(1500):
        fields = nat if i % 100 == 0 else random_fields()
        args = [rng.randrange(2), rng.randrange(2), rng.choice([None, *d.UNITS])]
        # Without an offset the time zone of the machine would matter.
        offset = rng.choice([0, 330, -345, 1439, -1439, 60, -2, 1]) if args[0] else -1
        casting = rng.choice(CASTINGS)
        yield {"f": "make", "a": fields, "o": [*args, offset], "c": casting} | d.outcome(
            make, 62, fields, *args, offset, casting
        )
    for base, unit, timezone, casting in itertools.product(
        d.UNITS, [None, "auto", "D", "W", "m", "ms", "generic", "x", "μs"], [None, "naive", "UTC"], CASTINGS
    ):
        if (timezone and unit not in (None, "D", "auto")) or (casting == "no" and unit is not None):
            continue
        args = {} if timezone is None else {"timezone": timezone}
        for v in (d.NAT, 98765432):
            x = np.array(v, "i8").view(f"M8[{base}]")
            yield {"f": "as_string", "v": v, "base": base, "u": unit, "tz": timezone, "c": casting} | d.outcome(
                lambda: str(np.datetime_as_string(x, unit=unit, casting=casting, **args))
            )
    for timezone in ["utc", "", "Local", "Europe/Berlin", "UTC\0x"]:
        yield {"f": "as_string", "v": 5, "base": "s", "u": "s", "tz": timezone, "c": "same_kind"} | d.outcome(
            lambda: str(np.datetime_as_string(np.datetime64(5, "s"), timezone=timezone))
        )

    fields = [2011, 3, 12, 13, 20, 33, 123456, 789012, 345678]
    for unit in d.UNITS:
        for local, utc in [(0, 0), (0, 1), (1, 0)]:
            full = len(make(62, fields, local, utc, unit, 90, "unsafe")[0])
            for size in range(max(0, full - 5), full + 3):
                yield {"f": "make_short", "a": fields, "o": [local, utc, unit, 90], "n": size} | d.outcome(
                    make, size, fields, local, utc, unit, 90, "unsafe"
                )
    for size in range(6):
        for f in (nat, [-1234, 1, 1, 0, 0, 0, 0, 0, 0]):
            yield {"f": "make_short", "a": f, "o": [0, 0, "Y", -1], "n": size} | d.outcome(
                make, size, f, 0, 0, "Y", -1, "unsafe"
            )

    for zone in ZONES:
        os.environ["TZ"] = zone
        time.tzset()
        for i in range(60):
            fields = random_fields()
            # Around the changes between standard and daylight saving time.
            if i % 2:
                fields[:4] = [rng.randint(1970, 2060), rng.choice([3, 10, 11]), rng.randint(1, 28), rng.randrange(12)]
            args = [1, rng.randrange(2), rng.choice([None, "D", "h", "m", "s", "us"])]
            casting = rng.choice(["unsafe", "same_kind"])
            yield {"f": "local", "tz": zone, "a": fields, "o": [*args, -1], "c": casting} | d.outcome(
                make, 62, fields, *args, -1, casting
            )
    os.environ["TZ"] = "UTC0"
    time.tzset()


golden.write_records("core", "datetime_iso_parse", parse_records())
golden.write_records("core", "datetime_iso_format", format_records())
