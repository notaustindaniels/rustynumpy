"""Constructors of scalar types."""

import pytest

from conftest import lines, same, same_items, same_line

NUMBERS = """bool int8 uint8 int16 uint16 int32 uint32 int64 uint64 longlong ulonglong float16 float32 float64
longdouble complex64 complex128 clongdouble""".split()
OTHERS = "object_ bytes_ str_ void datetime64 timedelta64".split()

ARGUMENTS = """
|1|0|-1|255|256|300|-129|2**31|2**32|2**63|2**64|-2**63|-2**64|10**30|1.5|-1.5|1e300|float('nan')|float('inf')|-0.0|1+2j|1j
|True|False|None|'1'|'1.5'|' 7 '|'x'|''|'1_000'|'0x10'|'nan'|'inf'|'1+2j'|'2020-01-01'|'٣'|b'1'|b'1.5'|b'x'|b''|b'2020-01-01'
|[]|[1]|[1,2]|[[1,2],[3,4]]|()|(1,)|(1,2)|{}|{1}|[1,'a']|[None]|range(3)
|np.array(5)|np.array(1.5)|np.array([1,2])|np.array([])|np.array([1+2j])|np.array(['1','2'])|np.array('5')|np.array(['1.5'],'S')
|np.int8(5)|np.int64(300)|np.uint64(2**63)|np.float32(1.5)|np.float64(1e10)|np.complex64(1+2j)|np.bool(True)|np.str_('12')|np.bytes_(b'12')
|np.void(b'abcd')|np.datetime64('2020-01-01')|np.timedelta64(5,'D')|np.datetime64('NaT')|np.timedelta64(5)
|memoryview(b'abc')|bytearray(b'12')|slice(1)|object|int|5,6|1,2,3
""".strip().replace("\n", "").strip("|").split("|")


@pytest.mark.parametrize("name", NUMBERS + OTHERS)
def test_arguments(name):
    def make(name, arguments):
        from shown import observe

        return [(a, observe(lambda: eval(f"np.{name}({a})", {"np": np}))) for a in arguments]

    arguments = ["", *ARGUMENTS]
    if "longdouble" in name:
        # The same as `float64` here, so that these arrays are not converted.
        arguments = [a for a in arguments if a not in ("np.array([])", "np.array([1+2j])")]
    if name == "str_":
        arguments.remove("memoryview(b'abc')")  # has an address in its text
    if name == "bytes_":
        arguments = [a for a in arguments if a not in ("2**31", "2**32")]  # as many zeros
    # Y4: the text of arrays, and arrays from any sequence or buffer.
    waiting = {
        "str_": [a for a in arguments if a.startswith("np.array([")],
        "object_": ["range(3)", "memoryview(b'abc')", "bytearray(b'12')"],
    }
    same_items(make, name, arguments, waiting=waiting.get(name, ()))


@pytest.mark.parametrize("name", NUMBERS)
def test_protocols(name):
    """Objects that can be converted to numbers."""

    def make(name):
        from shown import observe

        t = getattr(np, name)
        class Int:
            def __int__(self): return 5
        class Index:
            def __index__(self): return 6
        class Float:
            def __float__(self): return 2.5
        class Complex:
            def __complex__(self): return 1 + 2j
        class Bad:
            def __index__(self): return "x"
            def __float__(self): raise KeyError("no")
        class Truth:
            def __bool__(self): return False
        class Array:
            def __array__(self, dtype=None, copy=None): return np.array(7)
        class Interface:
            __array_interface__ = {"shape": (), "typestr": "<i4", "data": (np.array(9, "i4").tobytes()), "version": 3}
        class Text(str): pass
        class Whole(int): pass
        class Real(float): pass
        import fractions, decimal
        objects = [Int(), Index(), Float(), Complex(), Bad(), Truth(), Array(), Interface(), Text("12"), Whole(12),
                   Real(1.5), fractions.Fraction(3, 2), decimal.Decimal("2.5"), object()]
        return [(i, observe(t, x)) for i, x in enumerate(objects)]

    same_items(make, name, waiting=[7])  # Y4: `__array_interface__`


@pytest.mark.parametrize("name", NUMBERS + OTHERS)
def test_subclasses(name):
    def make(name):
        from shown import observe

        class Sub(getattr(np, name)):
            pass
        class Init(getattr(np, name)):
            def __init__(self, *args, **kwargs): self.args = args, kwargs
        class New(getattr(np, name)):
            def __new__(cls, x, y): return super().__new__(cls, x)
        values = {"datetime64": "2020-01-01", "timedelta64": 5, "void": 4}
        value = values.get(name, "1")
        def one():
            x = Sub(value)
            return type(x).__name__, x
        def two():
            x = Init(value)
            return type(x).__name__, x, getattr(x, "args", None)
        def three():
            x = New(value, 5)
            return type(x).__name__, x
        return [
            ("inherited", observe(one)),
            ("__init__", observe(two)),
            ("__new__", observe(three)),
            ("equal", observe(lambda: Sub(value) == Sub(value))),
        ]

    same_items(make, name)


@lines(r"""
np.float64(x=1)
np.float64(1, x=1)
np.float64()
np.int8(x=1)
np.int8(1, 2)
np.int8(value=1)
np.bool(value=1)
np.complex128(1, 2), np.complex64(1, 2), np.clongdouble(1)
np.complex128(1, 2, 3)
np.complex64(real=1)
np.complex64(real=1, imag=2)
np.complex128(real=1, imag=2)
np.complex64(real=1, x=2)
np.complex64(1.5, 2.5), np.complex64('1+2j'), np.complex64(1+2j, 3+4j)
np.complex64('1', 2)
np.complex64(1, '2')
np.clongdouble(1, 2)
np.clongdouble(real=1)
np.complex64(np.float32(1), np.float64(2)), np.complex64(None), np.complex64(1, None)
np.str_(), np.str_('ab'), np.str_(5), np.str_(b'ab'), np.str_(None), np.str_(1.5)
np.str_(b'ab', 'ascii'), np.str_(b'\xe9', 'latin1'), np.str_(b'\xe9', 'ascii', 'ignore')
np.str_(b'\xe9', 'ascii')
np.str_(b'ab', encoding='utf-8', errors='strict'), np.str_(object=5), np.str_(object=b'ab', encoding='ascii')
np.str_('ab', 'ascii')
np.str_(b'ab', 'foo')
np.str_(x=1)
np.str_('a\0'), np.str_('a\0b\0\0'), len(np.str_('a\0')), np.str_('\0')
np.str_(np.str_('a')), np.str_(np.bytes_(b'a'))
np.str_('é😀'), np.str_('\ud800').__len__()
np.bytes_(), np.bytes_(b'ab'), np.bytes_(5), np.bytes_('ab')
np.bytes_('ab', 'ascii'), np.bytes_('é', 'latin1'), np.bytes_('é', encoding='utf-8')
np.bytes_('é', 'ascii', 'replace')
np.bytes_('é', 'ascii')
np.bytes_([1,2,3]), np.bytes_((65,66)), np.bytes_(bytearray(b'ab')), np.bytes_(memoryview(b'ab'))
np.bytes_(b'ab\0'), np.bytes_(b'ab\0c\0\0'), len(np.bytes_(b'ab\0')), np.bytes_(b'\0')
np.bytes_(np.array([b'a',b'bc'])), np.bytes_(np.array(['a','bc'])), np.bytes_(1.5)
np.bytes_(x=1)
np.bytes_(source=b'ab')
np.void(3), np.void(0), np.void(np.int8(4)), np.void(b'abc'), np.void('ab'), np.void(True)
np.void(3).flags, np.void(np.int8(3)).flags, np.void(b'abc').flags
class V(np.void): pass;; type(V(5)).__name__, type(V(b'abc')).__name__, type(np.record(b'abc')).__name__
np.void(-1)
np.void(2**40)
np.void(2**31)
np.void(1.5)
np.void([1,2])
np.void()
np.void(b'ab', 'V4'), np.void(b'abcdef', 'V4'), np.void(b'abcd', dtype='V')
np.void((1,2.5), dtype='i4,f8')
np.void((1,2.5), 'i4,f8').tolist(), np.void(5, 'i4,f8'), np.void([1,2],dtype='i4,i4')
np.void(5, 'V3')
np.void(5, 'i4')
np.void(5, 'S4')
np.void(1, 2, 3)
np.void(b'ab', shape=3)
np.void(np.zeros(1, 'i4,i4')[0], 'i8,i8'), np.void(np.zeros(1, 'i4,i4')[0])
np.void((1,2,3), dtype='i4,f8')
np.void((1,), dtype=[('a','i4')])['a'], np.void((1,), dtype=[('a','O')])['a']
np.void(np.array(b'ab','V5')), np.void(np.array([1,2]))
np.object_(), np.object_(5), np.object_('a'), np.object_([1,2]), np.object_(None), np.object_((1,2)), np.object_({})
x=[];; np.object_(x) is x
np.object_(1, 2)
np.object_(x=1)
np.datetime64('2020-01-01'), np.datetime64('2020-01-01','h'), np.datetime64('2020-01-01T12:30','D')
np.datetime64('2020-01-01T12:30','M'), np.datetime64('2020','Y'), np.datetime64(5,'D'), np.datetime64(5,'10D')
np.datetime64()
np.datetime64(None), np.datetime64('NaT'), np.datetime64('nat','D'), np.datetime64(None,'s')
np.datetime64('')
np.datetime64('today').dtype, np.datetime64('now').dtype
np.datetime64(5)
np.datetime64(5.5,'D')
np.datetime64('foo')
np.datetime64('2020-01-01','foo')
np.datetime64('2020-01-01',('D',5)), np.datetime64('2020-01-01',(b'D',5)), np.datetime64('2020-01-01',b'D')
np.datetime64('2020-01-01',('D',5,6))
np.datetime64('2020-01-01',5)
np.datetime64('2020-01-01',None)
np.datetime64('2020-01-01','generic')
np.datetime64('2020-01-01','D',3)
np.datetime64('2020-13-01')
np.datetime64('2020-01-01T00:00Z')
np.datetime64('2020-01-01T00:00+01:00')
import datetime;; np.datetime64(datetime.date(2020,1,2)), np.datetime64(datetime.datetime(2020,1,2,3,4,5,6)), np.datetime64(datetime.date(2020,1,2),'s'), np.datetime64(datetime.datetime(2020,1,2,3),'D')
import datetime;; np.datetime64(datetime.datetime(2020,1,2,3,tzinfo=datetime.timezone.utc))
import datetime;; np.datetime64(datetime.timedelta(1))
np.datetime64(np.datetime64('2020-01-01T05'),'D')
np.datetime64(np.timedelta64(5,'D'))
np.datetime64(np.str_('2020')), np.datetime64(b'2020')
np.datetime64(object='2020')
np.datetime64(10**30, 'D')
np.timedelta64(), np.timedelta64(5), np.timedelta64(5,'D'), np.timedelta64(-5,'ns'), np.timedelta64('5'), np.timedelta64('5','D'), np.timedelta64(None), np.timedelta64('NaT','s')
np.timedelta64(5,'10D'), np.timedelta64(5,('D',10)), np.timedelta64(np.timedelta64(1,'D'),'h'), np.timedelta64(np.timedelta64(25,'h'),'D')
np.timedelta64('x')
np.timedelta64('5D')
np.timedelta64(5.5)
np.timedelta64(5.5,'D')
np.timedelta64(np.float64(5),'D')
np.timedelta64(np.int8(5),'D'), np.timedelta64(True), np.timedelta64(np.True_)
np.timedelta64(5,'D',6)
np.timedelta64(2**63,'D')
np.timedelta64([1])
import datetime;; np.timedelta64(datetime.timedelta(5)), np.timedelta64(datetime.timedelta(1,2,3)), np.timedelta64(datetime.timedelta(1,2,3),'s'), np.timedelta64(datetime.timedelta(1),'h')
import datetime;; np.timedelta64(datetime.timedelta(1),'M')
np.timedelta64(np.timedelta64(1,'Y'),'D')
np.timedelta64(np.datetime64('2020'))
np.longdouble('1.5'), np.longdouble(2**70), np.longdouble('1e5'), np.longdouble(np.float32(1.5))
np.longdouble('x')
np.longdouble(1+2j)
np.longdouble(b'1.5')
np.longdouble([1,2]), np.longdouble(None)
np.float64([1,2]), np.float64([[1,2]]), np.int8([1,300])
np.float64(['a'])
np.bool([0,1]), np.bool([]), np.bool('a'), np.bool(''), np.bool(None), np.bool(0.0), np.bool('False')
np.float32('1.5'), np.float32(1e300), np.float16(1e10), np.float16(70000), np.float32(np.float64(1e300))

# late: needs Y4
a=np.zeros(2,'i4,f8');; x=np.void(a[1],a.dtype);; x['f0']=9;; a, x
np.void(np.bytes_(b''))
np.int8(np.matrix([[1,2]])), np.float64(np.matrix([[1.]]))
np.int8([np.int16(300)])
class A:\n  n=0\n  def __array__(self, dtype=None, copy=None):\n    A.n+=1; return np.array(7);; np.float32(A()), A.n
class A:\n  def __array__(self, dtype=None, copy=None): return 5;; np.float32(A())
np.str_(np.array(['a','bc'])), np.str_(np.array('a'))
np.str_(np.array([b'a',b'bc']))

# late: needs W-datetime
np.datetime64(np.datetime64('2020-01-01')), np.datetime64(np.datetime64('2020-01-01'),'s'), np.datetime64(np.array('2020-01-01','M8[h]'))
np.timedelta64(1,'Y') == np.timedelta64(12,'M'), np.timedelta64(np.timedelta64(1,'Y'),'M')

# late: needs F-object
np.bytes_(None)
""")
def test_line(line, late):
    same_line(line, late)
