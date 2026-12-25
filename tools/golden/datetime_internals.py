"""Calls NumPy's own C datetime functions, including the ones it does not export.

The compiled module of the official Linux wheel keeps its symbol table, so the address
of every non-inlined function is known. This gives reference values for kernels that
Python code can only reach through several other layers. Import it after `golden`.
"""

import ctypes
import struct
from ctypes import POINTER, byref, c_char, c_char_p, c_int, c_int32, c_int64, c_ubyte, c_void_p

import numpy as np
from numpy._core import _multiarray_umath as _module

NAT = -(2**63)
UNITS = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as", "generic"]
CODE = {u: i if i < 3 else i + 1 for i, u in enumerate(UNITS)}
NAME = {i: u for u, i in CODE.items()} | {-1: None}
# NPY_CASTING; 64 is NPY_SAME_VALUE_CASTING_FLAG.
CASTING = {"no": 0, "equiv": 1, "safe": 2, "same_kind": 3, "unsafe": 4, "same_value": 4 | 64}


def _symbols(path):
    data = open(path, "rb").read()
    offset = struct.unpack_from("<Q", data, 40)[0]
    size, count = struct.unpack_from("<HH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * size) for i in range(count)]
    table = {}
    for s in sections:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        names = sections[s[6]]
        for at in range(s[4], s[4] + s[5], s[9]):
            name, _, _, _, value, _ = struct.unpack_from("<IBBHQQ", data, at)
            if value:
                start = names[4] + name
                table[data[start : data.index(b"\0", start)].decode()] = value
    return table


_SYMBOLS = _symbols(_module.__file__)
_BASE = (
    ctypes.cast(ctypes.PyDLL(_module.__file__).PyInit__multiarray_umath, c_void_p).value
    - _SYMBOLS["PyInit__multiarray_umath"]
)


def _function(name, result, *args):
    # PYFUNCTYPE keeps the GIL and raises the Python exception the function has set.
    return ctypes.PYFUNCTYPE(result, *args)(_BASE + _SYMBOLS[name])


class Meta(ctypes.Structure):
    _fields_ = [("base", c_int), ("num", c_int)]

    @classmethod
    def of(cls, pair):
        return cls(CODE[pair[0]], pair[1])

    def pair(self):
        return [NAME[self.base], self.num]


class Fields(ctypes.Structure):
    _fields_ = [("year", c_int64)] + [
        (f, c_int32) for f in ("month", "day", "hour", "min", "sec", "us", "ps", "as_")
    ]

    def list(self):
        return [getattr(self, f) for f, _ in self._fields_]


_Meta = POINTER(Meta)
_Fields = POINTER(Fields)
_I64 = POINTER(c_int64)

_to_fields = _function("NpyDatetime_ConvertDatetime64ToDatetimeStruct", c_int, _Meta, c_int64, _Fields)
_from_fields = _function("NpyDatetime_ConvertDatetimeStructToDatetime64", c_int, _Meta, _Fields, _I64)
_strlen = _function("NpyDatetime_GetDatetimeISO8601StrLen", c_int, c_int, c_int)
_make = _function(
    "NpyDatetime_MakeISO8601Datetime",
    c_int, _Fields, c_void_p, c_int64, c_int, c_int, c_int, c_int, c_int,
)
_parse = _function(
    "NpyDatetime_ParseISO8601Datetime",
    c_int, c_char_p, c_int64, c_int, c_int, _Fields, POINTER(c_int), POINTER(c_ubyte),
)
_cast_dt = _function("cast_datetime_to_datetime", c_int, _Meta, _Meta, c_int64, _I64)
_cast_td = _function("cast_timedelta_to_timedelta", c_int, _Meta, _Meta, c_int64, _I64)
_factor = _function("get_datetime_conversion_factor", None, _Meta, _Meta, _I64, _I64)
_gcd = _function(
    "compute_datetime_metadata_greatest_common_divisor", c_int, _Meta, _Meta, _Meta, c_int, c_int
)
_divides = _function("datetime_metadata_divides", c_ubyte, _Meta, _Meta, c_int)
_can_units = {
    k: _function(f"can_cast_{k}64_units", c_ubyte, c_int, c_int, c_int)
    for k in ("datetime", "timedelta")
}
_can_meta = {
    k: _function(f"can_cast_{k}64_metadata", c_ubyte, _Meta, _Meta, c_int)
    for k in ("datetime", "timedelta")
}
_check_meta = {
    k: _function(f"raise_if_{k}64_metadata_cast_error", c_int, c_char_p, _Meta, _Meta, c_int)
    for k in ("datetime", "timedelta")
}
_parse_extended = _function(
    "parse_datetime_extended_unit_from_string", c_int, c_char_p, c_int64, c_char_p, _Meta
)
_parse_metastr = _function("parse_datetime_metadata_from_metastr", c_int, c_char_p, c_int64, _Meta)
_days = _function("get_datetimestruct_days", c_int64, _Fields)
_minutes = _function("get_datetimestruct_minutes", c_int64, _Fields)
_leap = _function("is_leapyear", c_int, c_int64)


def to_fields(meta, value):
    out = Fields()
    _to_fields(byref(Meta.of(meta)), value, byref(out))
    return out.list()


def from_fields(meta, fields):
    out = c_int64()
    _from_fields(byref(Meta.of(meta)), byref(Fields(*fields)), byref(out))
    return out.value


def strlen(local, unit):
    return _strlen(local, -1 if unit is None else CODE[unit])


def make(fields, size, local, utc, unit, tzoffset, casting):
    """The whole buffer of `size` bytes, which was filled with '#' before the call."""
    out = (c_char * (size + 1))(*b"#" * size)
    _make(
        byref(Fields(*fields)), out, size, local, utc,
        -1 if unit is None else CODE[unit], tzoffset, CASTING[casting],
    )
    return out.raw[:size]


def parse(text, unit, casting):
    """(fields, bestunit, special)"""
    out, best, special = Fields(), c_int(-1), c_ubyte(9)
    _parse(
        text, len(text), -1 if unit is None else CODE[unit], CASTING[casting],
        byref(out), byref(best), byref(special),
    )
    return out.list(), NAME[best.value], special.value


def cast(kind, src, dst, value):
    out = c_int64()
    f = _cast_dt if kind == "datetime" else _cast_td
    f(byref(Meta.of(src)), byref(Meta.of(dst)), value, byref(out))
    return out.value


def factor(src, dst):
    num, denom = c_int64(), c_int64()
    _factor(byref(Meta.of(src)), byref(Meta.of(dst)), byref(num), byref(denom))
    return [num.value, denom.value]


def gcd(a, b, strict_a, strict_b):
    out = Meta()
    _gcd(byref(Meta.of(a)), byref(Meta.of(b)), byref(out), strict_a, strict_b)
    return out.pair()


def divides(dividend, divisor, strict):
    return _divides(byref(Meta.of(dividend)), byref(Meta.of(divisor)), strict)


def can_cast_units(kind, src, dst, casting):
    return _can_units[kind](CODE[src], CODE[dst], CASTING[casting])


def can_cast_metadata(kind, src, dst, casting):
    return _can_meta[kind](byref(Meta.of(src)), byref(Meta.of(dst)), CASTING[casting])


def check_cast(kind, src, dst, casting):
    name = b"NumPy timedelta64 scalar"
    _check_meta[kind](name, byref(Meta.of(src)), byref(Meta.of(dst)), CASTING[casting])


def parse_metadata(text):
    """What `convert_pyobject_to_datetime_metadata` does with a string."""
    out = Meta()
    if text.startswith(b"["):
        _parse_metastr(text, len(text), byref(out))
    else:
        _parse_extended(text, len(text), None, byref(out))
    return out.pair()


def parse_typestr_metadata(text):
    """The part of a dtype string after "M8": may be empty, else must have brackets."""
    out = Meta()
    _parse_metastr(text, len(text), byref(out))
    return out.pair()


def days(fields):
    return _days(byref(Fields(*fields)))


def minutes(fields):
    return _minutes(byref(Fields(*fields)))


def is_leapyear(year):
    return _leap(year)


def outcome(f, *args):
    """`{"r": result}` or `{"e": [exception type, message]}`."""
    try:
        return {"r": f(*args)}
    except Exception as e:
        return {"e": [type(e).__name__, str(e)]}
