"""The DType classes (`type(np.dtype(...))`, `numpy.dtypes`) and `StringDType`."""

import gc
import pickle
import sys

import pytest
from conftest import lines, np, real, same, same_line

NAMES = real("[c for c in dir(np.dtypes) if c.endswith('DType')]")


def facts(name):
    c = getattr(np.dtypes, name)
    bases = [b.__name__ for b in c.__mro__]
    found = {"name": c.__name__, "module": c.__module__, "qualname": c.__qualname__, "repr": repr(c), "bases": bases}
    found["meta"] = type(c).__name__, type(c).__module__
    found["flags"] = c._legacy, c._abstract, c._parametric, c._is_numeric
    found["type"] = c.type
    try:
        found["instance"] = repr(c())
    except Exception as e:
        found["instance"] = type(e).__name__, str(e)
    return found


@pytest.mark.parametrize("name", NAMES)
def test_facts(name):
    if "LongDouble" not in name:
        same(facts, name)


def test_names():
    np()
    assert [c for c in dir(sys.modules["numpy.dtypes"]) if c.endswith("DType")] == NAMES


@lines(r"""
[type(np.dtype(c)) for c in '?bBhHiIlLqQefdFDOSUVMmT']
type(np.dtype('l')) is type(np.dtype('q')), type(np.dtype('i8')) is np.dtypes.Int64DType
np.dtypes.LongDType is np.dtypes.Int64DType, np.dtypes.IntDType is np.dtypes.Int32DType, np.dtypes.LongLongDType
type(np.dtypes.Int64DType), type(type(np.dtypes.Int64DType)), type(np.dtype)
type(np.dtype).__name__, type(np.dtype).__module__, type(np.dtype).__mro__
sorted(k for k in vars(type(np.dtype)) if k != '__module__')
np.dtype.type
np.dtype._legacy, np.dtype._abstract, np.dtype._parametric, np.dtype._is_numeric
type(np.dtype).__call__(np.dtype, 'i4')
type(np.dtype)('A', (), {})
type(np.dtype)()
np.dtypes.Int64DType.type = 3
isinstance(np.dtype('i4'), np.dtype), issubclass(np.dtypes.Int32DType, np.dtype), isinstance(np.dtype('i4'), np.dtypes.Int32DType)
hash(np.dtypes.Int32DType) == hash(np.dtypes.Int32DType), np.dtypes.Int32DType == np.dtypes.Int32DType

np.dtypes.Int64DType(3)
np.dtypes.Int64DType(size=3)
np.dtypes.Int64DType() is np.dtype('i8')
np.dtypes.VoidDType()
np.dtypes.VoidDType(3)
np.dtypes.DateTime64DType()
np.dtypes.TimeDelta64DType('s')
np.dtypes.StrDType(3), np.dtypes.BytesDType(3)
np.dtypes.StrDType(0), np.dtypes.BytesDType(0)
np.dtypes.StrDType()
np.dtypes.StrDType(size=3)
np.dtypes.StrDType(3, 4)
np.dtypes.StrDType(-1)
np.dtypes.BytesDType(-1)
np.dtypes.StrDType(2**30)
np.dtypes.StrDType(2**29)
np.dtypes.StrDType(2**70)
np.dtypes.StrDType('3')
np.dtypes.StrDType(3.0)
np.dtypes.BytesDType(2**31 - 1).itemsize
np.dtypes.BytesDType(2**31)
np.dtypes.ObjectDType(), np.dtypes.BoolDType()
np.dtype.__new__(np.dtypes.Int64DType)
np.dtypes.Int64DType.__new__(np.dtype)
np.dtypes.Int64DType.__new__(np.dtypes.Int32DType)
np.dtypes.StrDType.__new__(np.dtypes.BytesDType, 3)
class A(np.dtype): pass
class A(np.dtypes.Int64DType): pass
class A(np.dtypes.StringDType): pass
class A(type(np.dtype('i4')).__mro__[1]): pass
class A(type(np.dtype)): pass
np.dtypes.Int64DType.foo = 3
del np.dtypes.Int64DType.__doc__
object.__new__(np.dtype)
object.__new__(np.dtypes.Int64DType)
np.dtypes._add_dtype_helper.__name__
""")
def test_classes(line, late):
    same_line(line, late)


@lines(r"""
np.dtypes.StringDType()
np.dtypes.StringDType(coerce=False)
np.dtypes.StringDType(coerce=0)
np.dtypes.StringDType(coerce=[])
np.dtypes.StringDType(na_object=None)
np.dtypes.StringDType(na_object=np.nan)
np.dtypes.StringDType(na_object=float('nan'))
np.dtypes.StringDType(na_object='', coerce=False)
np.dtypes.StringDType(na_object="it's")
np.dtypes.StringDType(na_object=np._NoValue)
np.dtypes.StringDType(3)
np.dtypes.StringDType(None)
np.dtypes.StringDType(size=3)
np.dtypes.StringDType(na=3)
class A:\n        def __bool__(self): raise ValueError('no');; np.dtypes.StringDType(coerce=A())
class A:\n        def __repr__(self): raise ValueError('no');; repr(np.dtypes.StringDType(na_object=A()))
class A:\n        def __repr__(self): raise ValueError('no');; np.dtypes.StringDType(na_object=A()) == np.dtypes.StringDType()
np.dtypes.StringDType().na_object
np.dtypes.StringDType(na_object=None).na_object
hasattr(np.dtypes.StringDType(), 'na_object'), hasattr(np.dtypes.StringDType(na_object=1), 'na_object')
o = object();; np.dtypes.StringDType(na_object=o).na_object is o
np.dtypes.StringDType().coerce, np.dtypes.StringDType(coerce=False).coerce
np.dtypes.StringDType().coerce = 3
np.dtypes.StringDType().na_object = 3
np.dtypes.StringDType() is np.dtypes.StringDType()
np.dtypes.StringDType() == np.dtypes.StringDType(), np.dtypes.StringDType() != np.dtypes.StringDType()
np.dtypes.StringDType() == np.dtypes.StringDType(coerce=False)
np.dtypes.StringDType(na_object=None) == np.dtypes.StringDType(), np.dtypes.StringDType(na_object=None) == np.dtypes.StringDType(na_object=None)
np.dtypes.StringDType(na_object=np.nan) == np.dtypes.StringDType(na_object=float('nan'))
np.dtypes.StringDType(na_object=np.nan) == np.dtypes.StringDType(na_object=np.nan)
np.dtypes.StringDType(na_object='a') == np.dtypes.StringDType(na_object='a'), np.dtypes.StringDType(na_object='a') == np.dtypes.StringDType(na_object='b')
class A:\n        def __eq__(self, o): raise ValueError('no');; np.dtypes.StringDType(na_object=A()) == np.dtypes.StringDType(na_object=A())
class A:\n        def __eq__(self, o): return [];; np.dtypes.StringDType(na_object=A()) == np.dtypes.StringDType(na_object=A())
np.dtypes.StringDType() == np.dtypes.StringDType, np.dtypes.StringDType() == 'T', np.dtypes.StringDType() == str
np.dtypes.StringDType() == 3, np.dtypes.StringDType() == None
np.dtypes.StringDType() <= np.dtypes.StringDType()
np.dtypes.StringDType() < 3
hash(np.dtypes.StringDType()) == hash(np.dtypes.StringDType()), hash(np.dtypes.StringDType()) == hash(np.dtypes.StringDType(coerce=False))
hash(np.dtypes.StringDType(na_object=None)) == hash(np.dtypes.StringDType(na_object=None))
hash(np.dtypes.StringDType(na_object=np.nan)) == hash(np.dtypes.StringDType(na_object=np.nan))
hash(np.dtypes.StringDType(na_object=[]))
np.dtypes.StringDType(na_object=[])
str(np.dtypes.StringDType(na_object=None, coerce=False)), repr(np.dtypes.StringDType(na_object=None, coerce=False))
f'{np.dtypes.StringDType()}'
np.dtype('T') is np.dtype('T'), np.dtype(np.dtypes.StringDType(coerce=False))
np.dtype(np.dtypes.StringDType(), copy=True)
np.dtype(np.dtypes.StringDType(), align=True)
np.dtype(np.dtypes.StringDType(), metadata={'a': 1})
np.dtype(np.dtypes.StringDType(), metadata={})
np.dtype((np.dtypes.StringDType(), 3))
np.dtype((np.dtypes.StringDType(), (3,)))
np.dtype([('a', np.dtypes.StringDType())])
np.dtype((np.dtypes.StringDType(), 'V16'))
np.dtype(('V16', np.dtypes.StringDType()))
np.dtype('T3')
np.dtype('T16')
np.dtype('2T')
np.dtype('T,i4')
np.dtype('=T')
np.dtype('>T')
np.dtypes.StringDType().newbyteorder()
np.dtypes.StringDType()['a']
np.dtypes.StringDType() * 2
np.dtypes.StringDType().names = ['a']
np.dtypes.StringDType().__setstate__((3, '|', None, None, None, 5, 1, 0))
np.dtypes.StringDType().__reduce__()
np.dtypes.StringDType(na_object='x').__reduce__()[1:]
np.dtypes.StringDType().type, np.dtypes.StringDType().kind, np.dtypes.StringDType().num, np.dtypes.StringDType().flags, np.dtypes.StringDType().itemsize, np.dtypes.StringDType().alignment
np.dtypes.StringDType().name, np.dtypes.StringDType().str, np.dtypes.StringDType().byteorder, np.dtypes.StringDType().hasobject, np.dtypes.StringDType().isbuiltin
np.dtypes.StringDType().descr
np.dtypes.StringDType().fields, np.dtypes.StringDType().names, np.dtypes.StringDType().subdtype, np.dtypes.StringDType().metadata
np.dtypes.StringDType().base, np.dtypes.StringDType().shape, np.dtypes.StringDType().ndim
np.dtypes.StringDType().isnative, np.dtypes.StringDType().isalignedstruct
sorted(k for k in vars(np.dtypes.StringDType) if k != '__module__')
np.promote_types('T', 'T')
np.promote_types('T', 'i4')
np.promote_types('T', 'O')
np.promote_types(np.dtypes.StringDType(coerce=False), 'T')
np.promote_types(np.dtypes.StringDType(na_object=None), 'T'), np.promote_types('T', np.dtypes.StringDType(na_object=None))
np.promote_types(np.dtypes.StringDType(na_object=None), np.dtypes.StringDType(na_object=''))
np.promote_types(np.dtypes.StringDType(na_object=np.nan), np.dtypes.StringDType(na_object=np.nan))
np.result_type('T', 'T')

# late: needs W-vstring
np.promote_types('T', 'S3'), np.promote_types('T', 'U3')
np.result_type('T', 'U3', 'S3')
""")
def test_string_dtype(line, late):
    same_line(line, late)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("options", [{}, {"coerce": False}, {"na_object": None}, {"na_object": "x", "coerce": False}])
def test_pickles(protocol, options):
    m = np()
    d = sys.modules["numpy.dtypes"].StringDType(**options)
    theirs = pickle.loads(real(string_dtype, options, protocol))
    for back in (theirs, pickle.loads(pickle.dumps(d, protocol))):
        assert back == d and repr(back) == repr(d) and type(back) is type(m.dtype("T"))


def string_dtype(options, protocol):
    import pickle

    return pickle.dumps(np.dtypes.StringDType(**options), protocol)


def test_classes_can_be_pickled():
    m = np()
    for char in "?bBhHiIlLqQefdgFDGOSUVMmT":
        cls = type(m.dtype(char))
        assert pickle.loads(pickle.dumps(cls)) is cls


def test_memory():
    dtypes = np() and sys.modules["numpy.dtypes"]
    x = object()

    def work():
        a, b = dtypes.StringDType(na_object=x), dtypes.StringDType(na_object=x, coerce=False)
        hash(a), a == b, repr(a), a.na_object, a.__reduce__()
        dtypes.StrDType(3), dtypes.Int64DType()

    for _ in range(50):
        work()
    gc.collect()
    before = sys.getrefcount(x), sys.getallocatedblocks()
    for _ in range(3000):
        work()
    gc.collect()
    assert sys.getrefcount(x) == before[0]
    assert sys.getallocatedblocks() - before[1] < 300


@lines("""
np.zeros(2, '>i4').astype(np.dtypes.Int32DType).dtype
np.zeros(2, '>i4').astype(np.dtypes.Int64DType).dtype
np.zeros(2, 'U3').astype(np.dtypes.StrDType).dtype
np.arange(3).astype(np.dtypes.StrDType)
np.arange(3).astype(np.dtypes.BytesDType)
np.arange(3).astype(np.dtypes.Float64DType)
np.arange(3).astype(np.dtypes._IntegerAbstractDType)
np.zeros(2, 'M8[s]').astype(np.dtypes.DateTime64DType).dtype
np.zeros(2, 'i4,f8').astype(np.dtypes.VoidDType).dtype
np.zeros(2, 'U3').astype('U').dtype
""")
def test_astype(line, late):
    same_line(line, late)
