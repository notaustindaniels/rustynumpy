"""Business day functions."""

import itertools
import random

import golden
import numpy as np

import datetime_internals as d

rng = random.Random(75)
NAT = d.NAT
MAX = 2**63 - 1
ROLLS = ["raise", "nat", "forward", "following", "backward", "preceding", "modifiedfollowing", "modifiedpreceding"]


def dates(values):
    return np.array(values, "i8").view("M8[D]")


def mask_records():
    texts = ["1111100", "0000000", "1111111", "0000001", "111110", "11111000", "1111102", "Mon", "Mon Tue Wed Thu Fri",
             "SatSun", "Sun Sat", " Mon\tTue\n", "MonMon", "", " ", "       ", "mon", "Mo", "Mon T", "Mon Tu", "Monday",
             "Tue Xyz", "Thu", "Wed", "Fri", "MonTueX", "Mon,Tue", "Tux", "Sux", "Tuesday", "é", "Moné", "1111 00",
             "Mon\0Tue", "Mon\0", "Fri Sat Sun ", "TueWedThuFriSatSun  Mon", "Weds"]
    for t in texts:
        def parse():
            # A calendar cannot have an empty mask; other functions then complain later.
            try:
                return [bool(x) for x in np.busdaycalendar(weekmask=t).weekmask]
            except ValueError as e:
                if "all zeros" in str(e):
                    return [False] * 7
                raise

        yield {"f": "mask", "t": t} | d.outcome(parse)
    for m in [[1, 1, 1, 1, 1, 0, 0], [0] * 6 + [1], [1] * 6, [1] * 8, []]:
        yield {"f": "mask_list", "m": [bool(x) for x in m]} | d.outcome(
            lambda: [bool(x) for x in np.busdaycalendar(weekmask=m).weekmask]
        )
    yield {"f": "new", "m": "0000000"} | d.outcome(lambda: np.busdaycalendar(weekmask="0000000") and None)
    for name, f in [
        ("offset", lambda: np.busday_offset(dates([0]), 1, weekmask="0000000") and None),
        ("count", lambda: np.busday_count(dates([0]), dates([5]), weekmask="0000000") and None),
        ("is_busday", lambda: np.is_busday(dates([0]), weekmask="0000000") and None),
    ]:
        yield {"f": "zero_mask", "k": name} | d.outcome(f)
    for roll in ROLLS + ["", "f", "fo", "fox", "Forward", "forwards", "modified", "modifiedf", "n", "x", "nat ", "raise\0x",
                         "é"]:
        # Saturday 2011-03-12
        yield {"f": "rollname", "t": roll} | d.outcome(
            lambda: int(np.busday_offset(dates([15045]), 0, roll=roll).view("i8")[0])
        )


def calendar_records():
    for i in range(110):
        mask = [rng.random() < 0.6 for _ in range(7)]
        if i < 7:
            mask = [j == i for j in range(7)]
        elif i == 7:
            mask = [True] * 7
        elif i < 20 or not any(mask):
            mask = [True] * 5 + [False] * 2
        center = rng.choice([0, 15000, 15000, -200000, 11016])
        spread = rng.choice([10, 60, 400])
        holidays = [center + rng.randint(-spread, spread) for _ in range(rng.choice([0, 1, 5, 40, 300]))]
        # A long closure, not-a-time and duplicates.
        if rng.random() < 0.3:
            holidays += range(center, center + 45)
        if holidays and rng.random() < 0.5:
            holidays += [NAT, holidays[0]]
        rng.shuffle(holidays)
        cal = np.busdaycalendar(weekmask=mask, holidays=dates(holidays))

        n = 40
        begin = [center + rng.randint(-2 * spread, 2 * spread) for _ in range(n)]
        begin[:2] = [NAT, center + rng.randint(-(10**6), 10**6)]
        offsets = [rng.choice([0, 1, -1, rng.randint(-30, 30), rng.randint(-1000, 1000)]) for _ in range(n)]
        offsets[2:4] = [10**9, -(10**9)]
        end = [b + rng.choice([0, 1, -1, 7, -7, rng.randint(-20, 20), rng.randint(-1500, 1500)]) for b in begin]
        end[0] = 5
        record = {
            "f": "calendar", "mask": mask, "holidays": golden.raw(holidays, "i8"),
            "normal": golden.raw(cal.holidays.view("i8"), "i8"),
            "begin": golden.raw(begin, "i8"), "offsets": golden.raw(offsets, "i8"), "end": golden.raw(end, "i8"),
            "is_busday": golden.raw(np.is_busday(dates(begin), busdaycal=cal), "b1"),
            "count": golden.raw(np.busday_count(dates(begin[1:]), dates(end[1:]), busdaycal=cal), "i8"),
        }
        for roll in ROLLS:
            for key, off in (("roll", [0] * n), ("offset", offsets)):
                if roll == "raise":
                    # Closed days fail; keep the others.
                    open_ = np.is_busday(dates(begin), busdaycal=cal)
                    out = np.full(n, NAT)
                    if open_.any():
                        out[open_] = np.busday_offset(
                            dates(begin)[open_], np.array(off)[open_], roll=roll, busdaycal=cal
                        ).view("i8")
                else:
                    out = np.busday_offset(dates(begin), off, roll=roll, busdaycal=cal).view("i8")
                record[f"{key}_{roll}"] = golden.raw(out, "i8")
        yield record

    for date, off, roll in itertools.product([NAT, 15045, 15046, 15047], [0, 3], ["raise", "nat", "forward"]):
        yield {"f": "offset1", "d": date, "o": off, "roll": roll} | d.outcome(
            lambda: int(np.busday_offset(dates([date]), off, roll=roll).view("i8")[0])
        )
    for a, b in [(NAT, 0), (0, NAT), (NAT, NAT), (0, 0), (-(2**62), 2**61), (2**61, -(2**62))]:
        yield {"f": "count1", "a": a, "b": b} | d.outcome(lambda: int(np.busday_count(dates([a]), dates([b]))[0]))

    # From _core/tests/test_datetime.py.
    holidays = ["2011-10-10", "2011-11-11", "2011-11-24", "2011-12-26", "2012-01-02", "2012-02-20", "2012-05-28",
                "2012-07-04", "2012-09-03", "2012-10-08", "2012-11-12", "2012-11-22", "2012-12-25"]
    h = np.array(holidays, "M8[D]")
    start = np.datetime64("2011-10-03")
    for i in range(-300, 301, 7):
        yield {
            "f": "year", "i": i, "holidays": golden.raw(h.view("i8"), "i8"), "start": int(start.view("i8")),
            "r": int(np.busday_offset(start, i, holidays=h).view("i8")),
            "count": int(np.busday_count(start, start + i, holidays=h)),
        }


golden.write_records("core", "datetime_busday", itertools.chain(mask_records(), calendar_records()))
