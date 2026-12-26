"""Golden cases for the business day functions, datetime_as_string, datetime_data and arange with times."""

import datetime
import itertools
import warnings

from golden import *  # must come before numpy
import numpy as np

NAT = -(2**63)
MAX = 2**63 - 1
UNITS = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"]
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe", "same_value"]


def dates(ticks, unit="D", kind="M"):
    return np.array(ticks, "i8").view(f"{kind}8" if unit == "generic" else f"{kind}8[{unit}]")


# --- business days ----------------------------------------------------------------------------

g = Golden("core", "times_busday", duplicates="skip")
rng = g.rng


def calendar_or_parts(function, use_calendar):
    def run(*args, weekmask="1111100", holidays=(), **kwargs):
        if use_calendar:
            return function(*args, busdaycal=np.busdaycalendar(weekmask, holidays), **kwargs)
        return function(*args, weekmask=weekmask, holidays=holidays, **kwargs)
    return run


def call(name, *args, **kwargs):
    use_calendar = kwargs.pop("calendar", False)
    if "out" in kwargs:
        kwargs["mutates"] = ("out",)
    op = name + (" calendar" if use_calendar else "")
    g.case(op, calendar_or_parts(getattr(np, name), use_calendar), *args, **kwargs)


ROLLS = ["raise", "nat", "forward", "following", "backward", "preceding", "modifiedfollowing",
         "modifiedpreceding"]
FUNCTIONS = ["busday_offset", "busday_count", "is_busday"]
MASKS = ["1111100", "1111111", "0000001", "1010101", "Mon Wed Fri", "Sun", "SatSun", [1, 1, 1, 1, 0, 0, 1],
         [False, 0, 0, 2, 0, 0, 0], "0111110"]


def other(name, a):
    if name == "busday_offset":
        return rng.integers(-40, 40, a.shape)
    return a.copy() + rng.integers(-400, 400, a.shape)


def arguments(name, a):
    return (a,) if name == "is_busday" else (a, other(name, a))


for i in range(700):
    name = FUNCTIONS[i % 3]
    start = int(rng.integers(-30000, 30000))
    a = dates(start + rng.integers(-60, 60, int(rng.integers(0, 12))))
    if rng.random() < 0.3 and a.size:
        a[rng.integers(a.size)] = "NaT"
    args = arguments(name, a)
    kwargs = {}
    if rng.random() < 0.7:
        kwargs["weekmask"] = MASKS[rng.integers(len(MASKS))]
    if rng.random() < 0.7:
        holidays = dates(start + rng.integers(-90, 90, int(rng.integers(0, 25))))
        if rng.random() < 0.2 and holidays.size:
            holidays[0] = "NaT"
        kwargs["holidays"] = holidays
    if name == "busday_offset" and rng.random() < 0.95:
        kwargs["roll"] = ROLLS[rng.integers(1, len(ROLLS))]
    call(name, *args, calendar=i % 2 == 0, **kwargs)
for roll in ROLLS:
    for offset in range(-3, 4):
        call("busday_offset", dates(np.arange(14900, 14914)), np.full(14, offset), roll=roll)

# Dtypes, broadcasting, layouts and `out`.
two = dates(14900 + np.arange(12).reshape(3, 4) * 2)
for a in layouts(two):
    call("is_busday", a)
    call("busday_count", a, two[::-1])
    call("busday_offset", a, np.arange(4), roll="forward")
for name, dtype in itertools.product(FUNCTIONS, ["M8[D]", ">M8[D]", "M8[M]", "M8[Y]", "M8[W]", "M8[7D]", "M8[h]",
                                                "M8[s]", "M8", "m8[D]", "i8", "f8", "?", "S10", "U10"]):
    a = np.array(["2011-03-01", "2012-01-01"], "M8[M]").astype("M8[D]").astype(dtype)
    if name == "is_busday":
        call(name, a)
    else:
        b = np.array([3, 4]) if name == "busday_offset" else dates([15000, 15001])
        call(name, a, b, **({"roll": "forward"} if name == "busday_offset" else {}))
    if name == "busday_count":
        call(name, dates([15000, 15001]), a)
    call(name, *arguments(name, dates([15000, 15001, 15003])), holidays=a)
for dtype in "?bBhHiIlLqQefdDSU" + "mM":
    call("busday_offset", dates([15000, 15001]), np.array([1, 2]).astype(dtype))
for shapes in [((3,), ()), ((), (3,)), ((2, 1), (3,)), ((2,), (3,)), ((0,), (1,)), ((0,), (2,)), ((), ()), ((1, 3), (3, 1))]:
    a = dates(15000 + np.arange(int(np.prod(shapes[0]))).reshape(shapes[0]))
    b = np.arange(int(np.prod(shapes[1]))).reshape(shapes[1])
    call("busday_offset", a, b, roll="backward")
    call("busday_count", a, dates(15100 + b))
    call("is_busday", a)
    for out_shape in [(3,), (2, 3), (), (4,), (1, 3)]:
        for name, out in [("busday_offset", "M8[D]"), ("busday_count", "i8"), ("is_busday", "?")]:
            more = {"roll": "forward"} if name == "busday_offset" else {}
            args = {"busday_offset": (a, b), "busday_count": (a, dates(15100 + b)), "is_busday": (a,)}[name]
            call(name, *args, out=np.zeros(out_shape, out), **more)
for name, out in itertools.product(FUNCTIONS, ["M8[D]", ">M8[D]", "M8[s]", "M8[M]", "M8", "i8", ">i8", "i4", "f8", "?", "i1", "S30",
                                              "m8[D]", "U20", "O"]):
    try:
        call(name, *arguments(name, dates([15001, 15000])), out=np.zeros(2, out))
    except Unencodable:
        pass
    if out != "O":
        call(name, *arguments(name, dates([15000, 15001])), out=np.zeros(4, out)[::2])
for dtype in ["O", np.dtypes.StringDType()]:
    a = np.array(["2011-01-01", "2011"]).astype(dtype)
    call("is_busday", a)
    call("busday_count", np.zeros(2), a)
frozen = np.zeros(2, "?")
frozen.flags.writeable = False
call("is_busday", dates([1, 2]), out=frozen)
big = np.arange(700) + 14000
g.case("many", lambda a, n: np.busday_offset(np.broadcast_to(a, (n // 700, 700)), 3, roll="nat"), dates(big), 21000)
a = np.arange(12).astype("M8[D]")
call("busday_offset", a[:-2], np.ones(10, int), roll="forward", out=a[2:])

# Errors in the middle.
for n, bad in [(5, 3), (300, 200)]:
    for out in ["M8[D]", ">M8[D]"]:
        a = dates(np.full(n, 15001))
        a[bad] = dates(15004)
        call("busday_offset", a, np.ones(n, int), out=np.zeros(n, out))

# Arguments.
for mask in ["0000000", "", "bad", "111110", "Mon Tu", [1, 1], [0] * 7, np.ones(7), np.ones((7, 1)), np.ones(8, bool), [[1] * 7],
             np.array([1, 0, 0, 0, 0, 0, np.nan]), np.arange(7) - 3]:
    for name in FUNCTIONS:
        call(name, *arguments(name, dates([15001])), weekmask=mask)
        call(name, *arguments(name, dates([15001])), weekmask=mask, calendar=True)
for holidays in [dates([]), dates([[15001]]), dates(15001), dates([15001, 15001, 15000, NAT]), dates([500], "M"), dates([1], "s"),
                 np.array([15001]), np.array([1.5]), np.array(["2011-01-26"]), np.array([]), dates([3], "generic")]:
    for name in FUNCTIONS:
        call(name, *arguments(name, dates([15001])), holidays=holidays)
for roll in ["", "x", "Raise", "fast", "modified", "forwards", "nats"]:
    call("busday_offset", dates([15001]), np.array([1]), roll=roll)
for name in FUNCTIONS:
    def both(*args, f=getattr(np, name), **kwargs):
        return f(*args, busdaycal=np.busdaycalendar(), **kwargs)
    args = arguments(name, dates([15001]))
    g.case(name + " both", both, *args, weekmask="1111100")
    g.case(name + " both", both, *args, holidays=dates([3]))
    g.case(name + " both", both, *args, holidays=dates([3], "s"))
    g.case(name + " both", both, *args, weekmask="0000000")
    g.case(name + " both", both, *args)


def calendar(weekmask, holidays):
    c = np.busdaycalendar(weekmask, () if holidays is None else holidays)
    return c.weekmask, c.holidays


for mask in MASKS + ["0000000"]:
    g.case("busdaycalendar", calendar, mask, None)
    for _ in range(4):
        g.case("busdaycalendar", calendar, mask, dates(rng.integers(0, 30, int(rng.integers(0, 20)))))
    g.case("busdaycalendar", calendar, mask, dates([5, 3, NAT, 3], "M"))
g.save()

# --- strings and units --------------------------------------------------------------------------

g = Golden("core", "times_as_string", duplicates="skip")
rng = g.rng
TICKS = [0, 1, -1, 14609, -141428, NAT, 86400 * 365, 10**9 + 123]


def native(a):
    """NumPy reads swapped dates in the wrong order; the port does not."""
    return a.astype(a.dtype.newbyteorder("=")) if a.dtype.kind == "M" else a


def as_string(a, **kwargs):
    g.case("datetime_as_string", lambda a, **kwargs: np.datetime_as_string(native(a), **kwargs), a, **kwargs)


def with_offset(a, minutes, **kwargs):
    """A time zone object. The number of minutes is what the port has instead."""
    zone = datetime.timezone(datetime.timedelta(minutes=minutes))
    return np.datetime_as_string(native(a), timezone=zone, **kwargs)


for unit in UNITS + ["7D", "25s", "3M", "generic"]:
    a = dates([t % 7999 if unit == "Y" and t != NAT else t for t in TICKS], unit)
    as_string(a)
    as_string(a[5:6].copy())
    for smallest in UNITS + ["auto", "generic"]:
        for casting in ["same_kind", "unsafe"]:
            as_string(a, unit=smallest, casting=casting)
    for casting in CASTINGS:
        as_string(a, unit="D", casting=casting)
        as_string(a, casting=casting)
    for zone in ["naive", "UTC", "GMT", "", "utc", "Local"]:
        as_string(a, timezone=zone)
        as_string(a, timezone=zone, unit="auto")
    for minutes in [0, 60, -90, 330, 1439, -1439]:
        g.case("offset", with_offset, a[:4].copy(), minutes)
        g.case("offset", with_offset, a[:4].copy(), minutes, unit="auto")
        g.case("offset", with_offset, a[:4].copy(), minutes, unit="m", casting="unsafe")
for unit in ["", "x", "S", "seconds", "2s", "min", "hour", "Auto"]:
    as_string(dates([5]), unit=unit)
for a in layouts(dates(rng.integers(-99999, 99999, (3, 4)), "h")):
    as_string(a)
    g.case("offset", with_offset, a, 45)
for a in [np.zeros(3), np.zeros(2, "m8[s]"), np.array(["2011"]), np.zeros((0, 2), "M8[s]"), np.zeros((), "M8[s]"),
          np.datetime64(5, "s"), np.zeros(2, "?")]:
    as_string(a)
    as_string(a, casting="same_value")
    as_string(a, unit="bad")
for dtype in ["M8[s]", "M8", "m8[25us]", ">M8[3D]", "M8[2Y]", "m8", "i8", "O", "V3", "U"]:
    g.case("datetime_data", np.datetime_data, np.dtype(dtype))
g.save()

# --- arange ---------------------------------------------------------------------------------------

g = Golden("core", "times_arange", duplicates="skip")
rng = g.rng
D, T = np.datetime64, np.timedelta64
DATES = [D("2011-03-01"), D("2011-03-04"), D("2011-05"), D("2011-03-01T05"), D("NaT"), D("2012"), D(40, "7D"), D("NaT", "s")]
SPANS = [T(3, "D"), T(2, "h"), T(1, "M"), T(5), T(-4, "D"), T(0, "s"), T("NaT"), T(7, "25s")]
PLAIN = [None, 0, 3, -2, np.int64(4), np.uint8(3), np.int16(-2), True, np.True_, 1.5, np.float64(2.0), "2011-03-08", "5", "bad", "NaT",
         b"2011-03-09", np.str_("2011-03-02"), np.bytes_(b"3"), 2**63, -(2**63), np.uint64(2**63)]
ARRAYS = [np.array(5), np.array(D("2011-03-05")), np.array(T(9, "D")), np.array([4]), np.array([D("2011-03-05")]), np.array("2011-03-04"),
          np.array(2.5)]
ALL = DATES + SPANS + PLAIN + ARRAYS
TYPES = [None, "M8", "m8", "M8[D]", "m8[D]", "M8[s]", "m8[h]", ">M8[D]", ">m8[s]", "M8[2D]", "m8[7h]"]
LIMIT = 5000


def arange(start, stop, step, dtype):
    if dtype is None or np.dtype(dtype).isnative:
        return np.arange(start, stop, step, dtype=dtype)
    # NumPy forgets to swap the numbers it writes; the port does not.
    dtype = np.dtype(dtype)
    return np.arange(start, stop, step, dtype=dtype.newbyteorder("=")).astype(dtype)


def add(start, stop, step, dtype):
    objects = [x for x in (start, stop, step)]
    if dtype is None and not any(getattr(x, "dtype", np.dtype("?")).kind in "mM" for x in objects):
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if arange(start, stop, step, dtype).size > LIMIT:
                return
    except MemoryError:
        return
    except Exception:
        pass
    g.case("arange", arange, start, stop, step, dtype if dtype is None else np.dtype(dtype))


for start, stop in itertools.product(ALL, repeat=2):
    add(start, stop, None, None)
    add(start, stop, None, TYPES[rng.integers(1, len(TYPES))])
for step in ALL:
    for start, stop in [(D("2011-03-01"), D("2011-03-09")), (None, T(20, "D")), (T(1, "D"), T(20, "D")), (D("2011-03-01"), 9),
                        ("2011-03-01", "2011-03-20"), (0, 10)]:
        for dtype in [None, "M8[D]", "m8", "M8"]:
            add(start, stop, step, dtype)
for _ in range(2500):
    start, stop, step = (ALL[i] for i in rng.integers(len(ALL), size=3))
    add(start, stop, step, TYPES[rng.integers(len(TYPES))])
for start, stop, step in [(0, MAX, 2**60), (-MAX, MAX, 2**61), (MAX, -MAX, -(2**61)), (5, 5, 1), (5, 4, 1), (4, 5, -1), (0, 10, 3), (0, -10, -3)]:
    add(T(start, "s"), T(stop, "s"), T(step, "s"), None)
    add(D(start, "s"), D(stop, "s"), T(step, "s"), None)
    add(D(start, "s"), T(stop, "s"), T(step, "s"), None)
g.save()

# --- scalars from objects ----------------------------------------------------------------------------

g = Golden("core", "times_scalars", duplicates="skip")
Date, Moment, Span = datetime.date, datetime.datetime, datetime.timedelta
OBJECTS = [None, 0, 5, -3, True, 2**63, MAX, NAT, -(2**63) - 1, np.int8(4), np.uint64(MAX), np.uint64(2**63), np.True_, 1.5, 2j,
           np.float64(2), "2011-03", "", "NaT", "bad", "2011-03-04T05:06:07.123456789", "5", "-7", "\u00e9", "\ud800", b"2011", b"\xff", b"12",
           Date(2011, 3, 4), Date(1, 1, 1), Date(9999, 12, 31), Date(1969, 12, 31), Moment(2011, 3, 4), Moment(2011, 3, 4, 5, 6, 7, 123456),
           Moment(1960, 2, 29, 23, 59, 59, 999999), Moment(1, 1, 1), Moment(9999, 12, 31, 23), Span(0), Span(3, 7, 9), Span(-1, 5),
           Span(7), Span(0, 3600), Span(0, 60), Span(0, 0, 1), Span(999999999), Span(-999999999), Span(300, 0, 5000), Span(365),
           D("2011-03-04"), D("2011-03-04T05", "h"), D("NaT"), D("NaT", "s"), D(3, "25s"), T(3, "D"), T(3, "h"), T(3, "Y"), T(5), T("NaT"),
           T("NaT", "s"), T(MAX, "s"), np.array(5), np.array(D("2011-03-04")), np.array(T(3, "h")), np.array([5]), np.str_("2011"),
           np.bytes_(b"3"), (1, 2), [3]]
for x in OBJECTS:
    for unit in [None, *UNITS, "7D", "25s", "3M", "generic"]:
        for name, make in [("datetime64", D), ("timedelta64", T)]:
            if unit is None:
                g.case(name, make, x)
            else:
                g.case(name, make, x, unit)
g.save()
