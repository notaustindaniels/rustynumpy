"""Driver bindings for the port. Use the public C ABI where it is available.

Other metadata operations are test-only calls into rnp-datetime, which
replaces the old adapter's probes into private ELF symbols.
"""

import ctypes as c

import numpy as np
from numpy._rust import _replay as rust

NAT = -(2**63)
UNITS = [
    "Y",
    "M",
    "W",
    "D",
    "h",
    "m",
    "s",
    "ms",
    "us",
    "ns",
    "ps",
    "fs",
    "as",
    "generic",
]
CODE = dict(zip(UNITS, [0, 1, 2, *range(4, 15)], strict=True))
NAME = {n: u for u, n in CODE.items()} | {-1: None}
CASTING = {
    "no": 0,
    "equiv": 1,
    "safe": 2,
    "same_kind": 3,
    "unsafe": 4,
    "same_value": 68,
}


class Fields(c.Structure):
    _fields_ = [("year", c.c_int64)] + [
        (f, c.c_int32)
        for f in ("month", "day", "hour", "min", "sec", "us", "ps", "as_")
    ]

    def values(self):
        return [getattr(self, f) for f, _ in self._fields_]


class Meta(c.Structure):
    _fields_ = [("base", c.c_int), ("num", c.c_int)]


def slot(number, *args):
    get = c.pythonapi.PyCapsule_GetPointer
    get.argtypes = c.py_object, c.c_char_p
    get.restype = c.c_void_p
    table = get(np._core._multiarray_umath._ARRAY_API, None)
    ptr = c.cast(table, c.POINTER(c.c_void_p))[number]
    return c.PYFUNCTYPE(c.c_int, *args)(ptr)


p = c.POINTER
integer = c.c_int
_split = slot(307, p(Meta), c.c_int64, p(Fields))
_join = slot(308, p(Meta), p(Fields), p(c.c_int64))
_length = slot(310, integer, integer)
_format = slot(311, p(Fields), c.c_char_p, c.c_ssize_t, *[integer] * 5)
_parse = slot(
    312, c.c_char_p, c.c_ssize_t, integer, integer, p(Fields), p(integer), p(c.c_ubyte)
)


def pair(spec):
    return CODE[spec[0]], spec[1]


def convert(meta):
    return [NAME[meta[0]], meta[1]]


def to_fields(meta, value):
    result = Fields()
    _split(Meta(*pair(meta)), value, result)
    return result.values()


def from_fields(meta, fields):
    result = c.c_int64()
    _join(Meta(*pair(meta)), Fields(*fields), result)
    return result.value


def strlen(local, unit):
    return _length(local, CODE.get(unit, -1))


def make(fields, size, local, utc, unit, tzoffset, casting):
    result = c.create_string_buffer(b"#" * size)
    _format(
        Fields(*fields),
        result,
        size,
        local,
        utc,
        CODE.get(unit, -1),
        tzoffset,
        CASTING[casting],
    )
    return result.raw[:size]


def parse(text, unit, casting):
    result, best, special = Fields(), integer(-1), c.c_ubyte(9)
    _parse(text, len(text), CODE.get(unit, -1), CASTING[casting], result, best, special)
    return result.values(), NAME[best.value], special.value


def cast(kind, src, dst, value):
    return rust.cast(kind == "datetime", pair(src), pair(dst), value)


def factor(src, dst):
    return list(rust.factor(pair(src), pair(dst)))


def gcd(a, b, strict_a, strict_b):
    return convert(rust.gcd(pair(a), pair(b), strict_a, strict_b))


def divides(a, b, strict):
    return int(rust.divides(pair(a), pair(b), strict))


def can_cast_units(kind, src, dst, casting):
    return int(
        rust.can_cast(
            kind == "datetime", True, (CODE[src], 1), (CODE[dst], 1), CASTING[casting]
        )
    )


def can_cast_metadata(kind, src, dst, casting):
    return int(
        rust.can_cast(kind == "datetime", False, pair(src), pair(dst), CASTING[casting])
    )


def check_cast(kind, src, dst, casting):
    rust.check_cast(kind == "datetime", pair(src), pair(dst), CASTING[casting])


def parse_metadata(text):
    return convert(rust.parse_metadata(text, False))


def parse_typestr_metadata(text):
    return convert(rust.parse_metadata(text, True))


def days(fields):
    return rust.calendar_count(fields, False)


def minutes(fields):
    return rust.calendar_count(fields, True)


def is_leapyear(year):
    return int(rust.leapyear(year))


def outcome(f, *args):
    try:
        return {"r": f(*args)}
    except Exception as exc:  # noqa: BLE001 - the exception is part of the recorded result
        return {"e": [type(exc).__name__, str(exc)]}
