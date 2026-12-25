"""Datetime functions where NumPy overflows, and other cases far from everyday dates."""

import itertools
import random

import golden
import numpy as np

import datetime_internals as d

rng = random.Random(987)
NAT, MAX = d.NAT, 2**63 - 1
ROLLS = ["nat", "following", "preceding", "modifiedfollowing", "modifiedpreceding"]


def dates(values):
    return np.array(values, "i8").view("M8[D]")


def calendar_records():
    # The day number of the 400 smallest years wraps.
    fields = [
        [year, rng.randint(1, 12), rng.randint(1, 28), rng.randrange(24), 0, 59, 0, 0, 0]
        for year in [*range(NAT + 1, NAT + 440, 7), NAT + 398, NAT + 399, NAT + 400, NAT + 401, MAX, MAX - 1]
    ]
    for unit in ["W", "D", "h", "m", "s", "as"]:
        yield {
            "f": "from_fields", "meta": [unit, 1], "fields": golden.raw(sum(fields, []), "i8"),
            "r": golden.raw([d.from_fields((unit, 1), f) for f in fields], "i8"),
        }
    # Rounding down to weeks wraps as well. With a multiplier the result would depend on
    # the optimiser, because signed overflow is undefined in C.
    days = [NAT + i for i in range(1, 12)] + [MAX - i for i in range(8)]
    yield {
        "f": "weeks", "v": golden.raw(days, "i8"),
        "r": golden.raw([d.cast("datetime", ("D", 1), ("W", 1), v) for v in days], "i8"),
    }
    # Offsets of more than a month give days that are none.
    for offset in [44640, -44640, 100000, -100000, 266008, -286615, 2**31 - 1, -(2**31) + 1000]:
        for date in ([2001, 1, 1], [2004, 2, 29], [1999, 12, 31]):
            text = d.make(date + [7, 8, 9, 0, 0, 0], 40, 1, 0, "m", offset, "unsafe").split(b"\0")[0]
            yield {"f": "far_offset", "a": date, "o": offset, "r": golden.raw_bytes(text)}


def metadata_records():
    for t in ["foo/3]", "5x/3", "x/", "2D s/3]", "é/7]x", "x\0/3]", "[foo/3]", "[5x/3]", "s/x", "x]"]:
        yield {"f": "parse", "t": golden.raw_bytes(t.encode())} | d.outcome(d.parse_metadata, t.encode())


def busday_records():
    masks = [[True] * 5 + [False] * 2, [False, True, False, False, True, True, False], [i == 6 for i in range(7)]]
    for mask, center in itertools.product(masks, [0, NAT + 1, MAX]):
        holidays = [h for h in range(center - 30, center + 30, 4) if NAT < h <= MAX]
        cal = np.busdaycalendar(weekmask=mask, holidays=dates(holidays))
        begin = [b for b in range(center - 9, center + 10) if NAT < b <= MAX]
        if center == MAX:
            # Beyond the last date the result would depend on the optimiser.
            begin = begin[:-6]
        offsets = [1, -1, 6, -6, 40, -40, 2**40, 2**62, -(2**62), MAX, -MAX, NAT]
        record = {
            "f": "busday", "mask": mask, "holidays": golden.raw(holidays, "i8"),
            "begin": golden.raw(begin, "i8"), "offsets": golden.raw(offsets, "i8"),
            "open": golden.raw(np.is_busday(dates(begin), busdaycal=cal), "b1"),
        }
        for roll in ROLLS:
            moved = np.busday_offset(dates(begin)[:, None], offsets, roll=roll, busdaycal=cal)
            record[roll] = golden.raw(moved.view("i8"), "i8")
        # NumPy hangs if the distance has more than 63 bits.
        pairs = [
            p for a in begin for e in [a + 1, a - 1, a + 25, a - 25, center // 2, -5, -300, NAT + 1, NAT + 2, MAX]
            if NAT < e <= MAX and abs(a - e) <= MAX for p in [(a, e), (e, a)]
        ]
        a, e = zip(*pairs)
        record["pairs"] = golden.raw(pairs, "i8")
        record["count"] = golden.raw(np.busday_count(dates(a), dates(e), busdaycal=cal), "i8")
        yield record


golden.write_records(
    "core", "datetime_limits", itertools.chain(calendar_records(), metadata_records(), busday_records())
)
