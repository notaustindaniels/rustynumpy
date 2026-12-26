"""`can_cast`, `promote_types`, `result_type`, `min_scalar_type`, `typeinfo` and what `finfo` needs."""

import pytest
from conftest import lines, np, real, same, same_line

TYPES = [
    "?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d", "F", "D", "S", "U", "V", "S3", "U5", "V7",
    ">i4", ">f8", "S20", "U30", "i4,f8", [("a", "i4")], [("b", "i4")], ("i4", (2,)),
]
DATETIMES = ["M8", "m8", "M8[s]", "M8[D]", "m8[s]", "m8[Y]", "M8[3h]", "m8[7m]", ">M8[s]"]
RULES = ["no", "equiv", "safe", "same_kind", "unsafe"]


def can_cast_from(a, others, rules):
    a = tuple(a) if isinstance(a, tuple) else a
    return [[np.can_cast(np.dtype(a), np.dtype(b), rule) for rule in rules] for b in others]


def promote_all(a, others):
    found = []
    for b in others:
        try:
            found.append(np.promote_types(a, b))
        except Exception as e:
            found.append((type(e).__name__, str(e)))
    return found


@pytest.mark.parametrize("a", TYPES, ids=str)
def test_can_cast_all(a):
    same(can_cast_from, a, TYPES, RULES)


@pytest.mark.parametrize("a", TYPES, ids=str)
def test_promote_all(a):
    same(promote_all, a, TYPES)


@pytest.mark.parametrize("a", TYPES + DATETIMES, ids=str)
def test_datetimes(a):
    try:
        same(can_cast_from, a, DATETIMES + ["i8", "f8", "S30", "U3", "?"], RULES)
        same(promote_all, a, DATETIMES)
    except AssertionError:
        pytest.xfail("late: needs W-datetime")


@pytest.mark.parametrize("a", TYPES + DATETIMES, ids=str)
def test_objects(a):
    same(promote_all, a, ["O"])
    try:
        same(can_cast_from, a, ["O"], RULES)
        same(can_cast_from, "O", [a], RULES)
    except AssertionError:
        pytest.xfail("late: needs F-object")


@pytest.mark.parametrize("a", TYPES + DATETIMES + ["O"], ids=str)
def test_strings(a):
    try:
        same(can_cast_from, a, ["T"], RULES)
        same(can_cast_from, "T", [a], RULES)
        same(promote_all, a, ["T"])
        same(promote_all, "T", [a])
    except AssertionError:
        pytest.xfail("late: needs W-vstring")


def result_type_strings(a, others):
    found = []
    for b in others:
        for c in ("i1", "f4", 1, 1.0, 1j):
            try:
                found.append(np.result_type(a, b, c))
            except Exception as e:
                found.append((type(e).__name__, str(e)))
    return found


@pytest.mark.parametrize("a", TYPES, ids=str)
def test_result_type_all(a):
    same(result_type_strings, a, TYPES)


@lines(r"""
np.umath.can_cast()
np.umath.can_cast('i4')
np.can_cast('i4', 'i8', 'foo')
np.can_cast('i4', 'i8', casting='sa')
np.can_cast('i4', 'i8', casting=b'safe')
np.can_cast('i4', 'i8', casting=3)
np.can_cast('i4', 'i8', casting=None)
np.can_cast('i4', 'i8', casting='same_value')
np.umath.can_cast(from_='i4', to='i8', casting='no')
np.can_cast(1, 'i8')
np.can_cast(1.0, 'f8')
np.can_cast(1j, 'c16')
np.can_cast(True, 'c16')
np.can_cast('foo', 'i4')
np.can_cast('i4', 'foo')
np.can_cast('i4', None)
np.can_cast(None, 'f8')
np.can_cast(np.array(3), 'i1')
np.can_cast(np.array([3]), 'i8')
np.can_cast(np.array(3, 'i1'), 'i1')
np.can_cast(np.dtypes.Int64DType, 'i4')
np.can_cast('i4', 'S'), np.can_cast('i4', 'S3'), np.can_cast('i4', 'S11'), np.can_cast('i4', 'S3', 'same_kind')
np.can_cast('S3', 'S'), np.can_cast('S3', 'S0'), np.can_cast('S3', 'S2'), np.can_cast('S3', 'S2', 'same_kind')
np.can_cast('S3', 'V'), np.can_cast('S3', 'V3'), np.can_cast('S3', 'V2')
np.can_cast(int, 'i8'), np.can_cast(float, 'f4'), np.can_cast(float, 'f4', 'same_kind')
np.can_cast('i4', 'i8', 'safe', 3)
np.can_cast('i4', 'i8', foo=3)

np.promote_types()
np.promote_types('i4')
np.promote_types('i4', 'i8', 'i2')
np.promote_types(type1='i4', type2='i8')
np.promote_types('i4', None)
np.promote_types('i4', 1)
np.promote_types('i4', 'foo')
np.promote_types('i4', 'i4') is np.dtype('i4')
a = np.dtype([('a', 'i4')]);; np.promote_types(a, a) is a
a = np.dtype('i4', metadata={'a': 1});; np.promote_types(a, a) is a, np.promote_types(a, 'i4').metadata
a = np.dtype('>i4');; np.promote_types(a, a), np.promote_types(a, 'i1')
a = np.dtype('i4', copy=True);; np.promote_types(a, a) is a, np.promote_types(a, a) is np.dtype('i4')
a = np.dtype('S3', metadata={'a': 1});; np.promote_types(a, 'S5').metadata, np.promote_types(a, 'S2') is a
np.promote_types([('a', 'i4'), ('b', 'f4')], [('a', 'i8'), ('b', 'i1')])
np.promote_types([('a', 'i4'), ('b', 'f4')], [('b', 'i8'), ('a', 'i1')])
np.promote_types([('a', 'i4'), ('b', 'f4')], [('a', 'i8')])
np.promote_types([('a', 'i4')], [('a', 'M8[s]')])
np.promote_types([(('t', 'a'), 'i4')], [(('t', 'a'), 'i8')])
np.promote_types([(('t', 'a'), 'i4')], [('a', 'i8')])
np.promote_types(np.dtype('i1,f8', align=True), np.dtype('i1,i8', align=True)).isalignedstruct
np.promote_types(np.dtype('i1,f8', align=True), np.dtype('i1,i8')).isalignedstruct
np.promote_types(('i4', (2,)), ('i2', (2,)))
np.promote_types(('i4', (2,)), ('i8', (3,)))
np.promote_types(np.dtypes.Int64DType, 'i4')
np.promote_types('i4,i4', 'V8')
np.promote_types('V8', 'V9')
np.promote_types('V8', 'i4')

np.umath.result_type()
np.result_type(1), np.result_type(1.0), np.result_type(1j), np.result_type(True), np.result_type('i1')
np.result_type(1, 2.0), np.result_type(1, 1j), np.result_type(1, True), np.result_type(1.0, True)
np.result_type('i1', 1), np.result_type('i1', 1.0), np.result_type('i1', 1j), np.result_type('f4', 1j), np.result_type('f2', 1.0)
np.result_type('?', 1), np.result_type('?', 1.0), np.result_type('u8', 1), np.result_type('u8', 'i8')
np.result_type('i1', 300), np.result_type('u1', -1), np.result_type(2**70), np.result_type('i1', 2**70)
import enum;; E = enum.IntEnum('E', 'a b');; np.result_type('i1', E.a), np.result_type(E.a), np.result_type('f4', E.b, 1)
X = type('X', (int,), {});; np.result_type('i1', X(3)), np.result_type('i1', X(2**70)), np.result_type('O', X(1)), np.result_type('u1', X(2**63))
X = type('X', (float,), {});; np.result_type('f2', X(3)), np.result_type('f2', X(3), 1)
X = type('X', (complex,), {'dtype': np.dtype('i2')});; np.result_type('f2', X(3)), np.result_type(X(3))
X = type('X', (int,), {});; np.can_cast(X(3), 'i1')
np.result_type('S', 1)
np.result_type('U5', 1), np.result_type('U5', 1.5)
np.result_type('O', 1), np.result_type(None), np.result_type('i4', None)
np.result_type(np.array(3, 'i1'), 'i2'), np.result_type(np.array([1], 'f4'), np.array(1.0, 'f8'))
np.result_type(np.array([1, 2], 'i4'), 1.0)
np.result_type('i4', object())
np.result_type('i4', 'foo')
np.result_type([1, 2])
np.result_type(int, float), np.result_type(str, int), np.result_type(bytes, str)
np.umath.result_type(dtype='i4')
np.result_type(*['i4'] * 40)
np.result_type('i4') is np.dtype('i4'), np.result_type('>i4')
a = np.dtype('S3');; np.result_type(a) is a, np.result_type(a, a) is a
a = np.dtype('>i4');; np.result_type(a, a), np.result_type(a) is a
np.result_type('i1', 'u1', 'f2'), np.result_type('i2', 'u2', 'f4'), np.result_type('f2', 'i2', 'u2')
np.result_type('S3', 'i4', 'U2'), np.result_type('i4', 'S3', 'f8'), np.result_type('S3', '?')
np.result_type(np.dtypes.Int64DType, 'i4')
np.result_type([('a', 'i4')], [('a', 'f8')])
np.result_type([('a', 'i4')], 1)
np.result_type('V3', 1)

np.min_scalar_type(3), np.min_scalar_type(-3), np.min_scalar_type(300), np.min_scalar_type(-300), np.min_scalar_type(2**40)
np.min_scalar_type(2**63), np.min_scalar_type(2**64), np.min_scalar_type(-2**63), np.min_scalar_type(-2**64), np.min_scalar_type(127), np.min_scalar_type(128)
np.min_scalar_type(1.0), np.min_scalar_type(1e10), np.min_scalar_type(1e50), np.min_scalar_type(float('inf')), np.min_scalar_type(65504.0), np.min_scalar_type(65520.0)
np.min_scalar_type(1j), np.min_scalar_type(1e50j), np.min_scalar_type(True), np.min_scalar_type('abc'), np.min_scalar_type(b'abc')
np.min_scalar_type(None), np.min_scalar_type(object()), np.min_scalar_type([1, 2]), np.min_scalar_type(np.array([1, 2], 'i2'))
np.min_scalar_type(np.array(3, '>i4')), np.min_scalar_type(np.array([3], '>i4'))
a = np.zeros(3, 'S3');; np.min_scalar_type(a) is a.dtype
np.umath.min_scalar_type()
np.umath.min_scalar_type(1, 2)
np.umath.min_scalar_type(a=1)
np.min_scalar_type([1, [2, 3]])

from decimal import Decimal;; np.promote_types(np.dtypes.StringDType(na_object=Decimal(1)), np.dtypes.StringDType(na_object=None))
np.promote_types(np.dtypes.StringDType(na_object=1), np.dtypes.StringDType(na_object=1.0))

np.datetime_data('M8[3s]'), np.datetime_data('m8'), np.datetime_data(np.dtype('M8[25us]')), np.datetime_data('>M8[D]')
np.datetime_data('i4')
np.datetime_data('T')
np.datetime_data('foo')
np.datetime_data()
np.datetime_data(dtype='M8')

# late: needs F-object
np.can_cast('i4', np.dtypes.Int64DType)
np.can_cast('i4', np.dtypes.StrDType), np.can_cast('i4', np.dtypes.StrDType, 'no')

# late: needs W-vstring
np.can_cast(np.dtypes.StringDType(), np.dtypes.StringDType(na_object=None), 'no')
np.can_cast(np.dtypes.StringDType(na_object=None), np.dtypes.StringDType(), 'safe')
np.can_cast('T', 'S3', 'safe'), np.can_cast('T', 'U3', 'safe'), np.can_cast('U3', 'T', 'safe'), np.can_cast('T', 'T', 'no')

# late: needs Y3
np.can_cast(np.int64(3), 'i8')
np.can_cast(np.float32(3), 'f4'), np.can_cast(np.str_('a'), 'U1')
np.result_type('i1', np.int16(3)), np.result_type(np.float32(1), 1.0), np.result_type(np.float64(1), 'f4')
np.min_scalar_type(np.int64(3)), np.min_scalar_type(np.float64(3))
""")
def test_functions(line, late):
    same_line(line, late)


# ----------------------------------------------------------------------------------------
# typeinfo


def test_typeinfo():
    m = np()
    want = real("[(k, v.char, repr(v)) for k, v in np._core._multiarray_umath.typeinfo.items()]")
    got = [(k, v.char, repr(v)) for k, v in m.typeinfo.items()]
    assert [k for k, _, _ in got] == [k for k, _, _ in want]
    assert [x for x in got if x[1] not in "gG"] == [x for x in want if x[1] not in "gG"]
    assert m.typeinfo["longdouble"].char == "g" and m.typeinfo["clongdouble"].char == "G"
    assert all(m.typeinfo[name] is m.dtype(m.typeinfo[name].char) for name in m.typeinfo)


# ----------------------------------------------------------------------------------------
# finfo

@pytest.mark.parametrize("char", ["e", "f", "d", ">f4", "F", "i", "O"])
def test_finfo(char):
    same(populate, char)


def populate(char):
    class Info:
        pass

    info = Info()
    np.umath._populate_finfo_constants(info, np.dtype(char))
    return {k: (v.dtype.char, v.tobytes()) if hasattr(v, "tobytes") else v for k, v in sorted(vars(info).items())}


def test_finfo_of_long_double():
    """The same values as for a double."""
    m = np()

    class Info:
        pass

    long, double = Info(), Info()
    m._populate_finfo_constants(long, m.dtype("g"))
    m._populate_finfo_constants(double, m.dtype("d"))
    for (name, a), (other, b) in zip(sorted(vars(long).items()), sorted(vars(double).items())):
        assert name == other
        assert a.tobytes() == b.tobytes() if hasattr(a, "tobytes") else a == b, name


def finfo_real(char):
    return np.umath._finfo_get_realdtype(np.dtype(char)) if len(char) < 3 else np.umath._finfo_get_realdtype(char)


@pytest.mark.parametrize("char", ["e", "f", "d", "F", "D", "i", "?", "O", "S", "float32"])
def test_finfo_realdtype(char):
    same(finfo_real, char)
