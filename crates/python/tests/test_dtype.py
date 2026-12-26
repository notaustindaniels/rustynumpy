"""`numpy.dtype`: what it is made from, its attributes, texts, comparisons, items and pickles."""

import copy
import ctypes
import gc
import pickle
import sys
import weakref

import pytest
from conftest import lines, np, real, same, same_line

SPECS = [
    "?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d", "g", "F", "D", "G", "O", "S", "U", "V",
    "M8", "m8", "S5", "U5", "V5", ">i4", "<f8", "=c16", ">U3", ">S3", "|b1", "|i4", "M8[25s]", ">m8[D]", "M8[3Y]", "T",
    "i4,f8", "(2,3)i4", "2i4,(3,)f4", "(2,)i4", "O,i4", "i4,", "S3,U2", "p", "P", "int8", "uint16", "float32",
    "complex128", "bool", "object", "str", "bytes", "void", "intp", "longlong", "double", "single", "half", "longdouble",
    "datetime64[ns]", "timedelta64[us]",
    [("a", "i4")], [("a", "i4"), ("b", "f8", (2, 3))], [("a", "i1"), ("b", "i8")],
    [("a", [("x", "u1"), ("y", "S3")]), ("b", "V4")], [(("title", "a"), "i4")], [("", "i4"), ("", "f4")],
    [("a", "i4", 3)], [("a", "i4", (1,))], [("a", "O"), ("b", "M8[s]")], [("a", "T")], [],
    {"names": ["a", "b"], "formats": ["i4", "f8"]},
    {"names": ["a", "b"], "formats": ["i4", "f8"], "offsets": [4, 0]},
    {"names": ["a", "b"], "formats": ["i4", "i1"], "offsets": [0, 2], "itemsize": 16},
    {"names": ["a"], "formats": ["i4"], "titles": ["T"]},
    {"names": ["a", "b"], "formats": ["i1", "f8"], "aligned": True},
    {"a": ("i4", 0), "b": ("f8", 8)}, {"a": ("i4", 0, "title"), "b": ("f8", 4)},
    {"names": [], "formats": []}, {"names": [], "formats": [], "itemsize": 8},
    ("i4", (2, 3)), ("i4", 2), ("i4", 1), ("i4", ()), ("S", 5), ("U", 5), ("V", 5), ("i4", "S4"), (("i4", (2,)), (3,)),
    ("i4", [("a", "i2"), ("b", "i2")]), ("V8", {"names": ["a"], "formats": ["i4"], "offsets": [4]}),
    ("i4", {"metadata": 1}),
]


def everything(spec, align=False):
    def attributes(d):
        found = {}
        for name in ("type num char kind byteorder itemsize alignment flags names shape ndim base "
                     "isbuiltin isnative isalignedstruct metadata hasobject str name").split():
            try:
                found[name] = getattr(d, name)
            except Exception as e:
                found[name] = (type(e).__name__, str(e))
        try:
            found["descr"] = d.descr
        except Exception as e:
            found["descr"] = (type(e).__name__, str(e))
        found["fields"] = d.fields and [(k, v) for k, v in d.fields.items()]
        found["subdtype"] = d.subdtype
        try:
            found["repr"] = repr(d), str(d)
        except Exception as e:
            found["repr"] = (type(e).__name__, str(e))
        found["bool"], found["len"] = bool(d), len(d)
        found["class"] = type(d)
        if hasattr(d, "na_object"):
            return found
        return found, hash(d) == hash(np.dtype(spec, align=align))
    return attributes(np.dtype(spec, align=align))


def convert(x):
    """Lists stand for lists in the table, and pickled arguments keep everything else."""
    return x


# Long doubles have another size here.
LONG = {"g", "G", "longdouble"}


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("spec", [s for s in SPECS if not (isinstance(s, str) and s in LONG)], ids=str)
def test_attributes(spec, align):
    same(everything, spec, align)


@pytest.mark.parametrize("spec, size", [("g", 8), ("G", 16), ("longdouble", 8), ("clongdouble", 16)])
def test_long_double(spec, size):
    d = np().dtype(spec)
    assert (d.itemsize, d.alignment, d.num) == (size, 8, 13 if size == 8 else 16)
    assert d.char == ("g" if size == 8 else "G")


@lines(r"""
np.dtype('i4') is np.dtype('i4')
np.dtype('i4') is np.dtype('>i4').newbyteorder()
np.dtype('M8') is np.dtype('M8')
np.dtype('M8[s]') is np.dtype('M8[s]')
np.dtype('S') is np.dtype('S')
np.dtype('S0') is np.dtype(bytes)
np.dtype('S1') is np.dtype('S1')
np.dtype('T') is np.dtype('T')
np.dtype('i4', copy=True) is np.dtype('i4')
np.dtype('i4', copy=True).isbuiltin
np.dtype('S3', copy=True) == np.dtype('S3')
a = np.dtype('S3');; np.dtype(a) is a
a = np.dtype('S3');; np.dtype(a, copy=True) is a
a = np.dtype([('a','i4')]);; np.dtype(a) is a, np.dtype(a, copy=True) is a
a = np.dtype([('a','i1'),('b','i4')]);; np.dtype(a, align=True) is a, np.dtype(a, align=True).isalignedstruct
np.dtype([('a','i4')])['a'] is np.dtype('i4')
np.dtype([('a','i4')]).fields['a'][0] is np.dtype('i4')
np.dtype(('i4',(2,))).base is np.dtype('i4')
np.dtype('i4').base is np.dtype('i4')
a = np.dtype([('a','i4')]);; a.fields is a.fields, a.names is a.names
np.dtype(None) is np.dtype('f8')
[np.dtype(o + 'M') is np.dtype('M') for o in '<=|>']
[np.dtype(o + 'm').isbuiltin for o in '<=|>']
[np.dtype(o + 'm8').isbuiltin for o in '<=|>']
[np.dtype((t, 0)).isbuiltin for t in (bytes, str, np.void, 'S', '<U')]
[np.dtype(t).isbuiltin for t in ('S0', '0S', '0V ', '<0<U', '()S', '(0)S')]
np.dtype([('a','S3')])['a'] is np.dtype([('a','S3')])['a']
np.array([1]).dtype is np.dtype(int)

np.dtype()
np.dtype('i4', 1, 1, {}, 5)
np.dtype('i4', foo=1)
np.dtype('i4', metadata=1)
np.dtype('i4', metadata=None)
np.dtype('i4', metadata={}).metadata
np.dtype('i4', metadata={'a': 1}).metadata['a']
np.dtype('i4', metadata={'a': 1}).metadata['b']
type(np.dtype('i4', metadata={'a': 1}).metadata).__name__
np.dtype(np.dtype('i4', metadata={'a': 1}), metadata={'b': 2}).metadata.copy()
np.dtype(np.dtype('i4', metadata={'a': 1}), metadata={'a': 2}).metadata.copy()
np.dtype(np.dtype('i4', metadata={'a': 1})).metadata.copy()
np.dtype('i4', metadata={'a': 1}).newbyteorder().metadata.copy()
np.dtype([('a', np.dtype('i4', metadata={'a': 1}))])['a'].metadata.copy()
np.dtype('i4', metadata={'a': 1}) == np.dtype('i4')
hash(np.dtype('i4', metadata={'a': 1})) == hash(np.dtype('i4'))
np.dtype('i4', metadata={'a': 1}).isbuiltin
np.dtype('i4', metadata={'a': 1}) is np.dtype('i4', metadata={'a': 1})
np.dtype('S3', align=1)
np.dtype('i4', align='x')
np.dtype('i1,i4', True)
np.dtype('i1,i4', align=True, copy=False)
np.dtype(dtype='i1,i4', align=True, copy=False, metadata={'x': 3}).metadata.copy()

np.dtype(int)
np.dtype(float)
np.dtype(complex)
np.dtype(bool)
np.dtype(str)
np.dtype(bytes)
np.dtype(object)
np.dtype(memoryview)
np.dtype(list)
np.dtype(dict)
np.dtype(type)
np.dtype(type(None))
import datetime;; np.dtype(datetime.datetime)
import datetime;; np.dtype(datetime.date)
import datetime;; np.dtype(datetime.timedelta)
import decimal;; np.dtype(decimal.Decimal)
class A: pass;; np.dtype(A)
class A(int): pass;; np.dtype(A)
class A(float): pass;; np.dtype(A)
class A(str): pass;; np.dtype(A)
np.dtype(3)
np.dtype(3.5)
np.dtype(object())
np.dtype('foo')
np.dtype('i4foo')
np.dtype('')
np.dtype(' i4')
np.dtype('i4 ')
np.dtype('i3')
np.dtype('i')
np.dtype('4i')
np.dtype('<')
np.dtype('<<i4')
np.dtype('S-3')
np.dtype('S3.5')
np.dtype('S99999999999')
np.dtype('U600000000')
np.dtype('a')
np.dtype('a5')
np.dtype('Float64')
np.dtype('float')
np.dtype('int')
np.dtype('unicode')
np.dtype('é')
np.dtype('\x00')
np.dtype('i4\x00')
np.dtype(b'i4')
np.dtype(b'i4,f8')
np.dtype(b'\xff')
np.dtype(b'foo')
np.dtype('M8[')
np.dtype('M8[]')
np.dtype('M8[xx]')
np.dtype('M8[s/3]')
np.dtype('M8[D/24]')
np.dtype('M8[0s]')
np.dtype('datetime64')
np.dtype('datetime64[s')
np.dtype('timedelta64[25us]')
np.dtype('M8[s]foo')
np.dtype('i4,foo')
np.dtype('i4,,f8')
np.dtype(',i4')
np.dtype('(2,i4')
np.dtype('(2,)(3,)i4')
np.dtype('2,3i4')
np.dtype('(2 , 3)i4')
np.dtype('i4;f8')
np.dtype('i4, f8 ,S3')
np.dtype('(a,)i4')
np.dtype('1i4,2i4')
np.dtype('1i4')
np.dtype('()i4')
np.dtype('(1)i4')
np.dtype('(-1)i4')

np.dtype(())
np.dtype(('i4',))
np.dtype(('i4', 2, 3))
np.dtype(('i4', -1))
np.dtype(('i4', (-1,)))
np.dtype(('i4', (2**31,)))
np.dtype(('i4', 2**31))
np.dtype(('i4', (2**20, 2**20)))
np.dtype(('i4', 'x'))
np.dtype(('i4', 2.5))
np.dtype(('i4', (2.5,)))
np.dtype(('i4', None))
np.dtype(('S', (2,)))
np.dtype(('S', -1))
np.dtype(('U', 2**30))
np.dtype(('S3', 5))
np.dtype(('V', (2, 3)))
np.dtype(('S3', (5,)))
np.dtype(('foo', 2))
np.dtype((object, 2))
np.dtype(('i4', 'i2'))
np.dtype(('i4', 'V4'))
np.dtype(('i4', '(2,)i2'))
np.dtype(('i4', '(3,)i2'))
np.dtype(('i4', 'O'))
np.dtype(('O', 'i8'))
np.dtype(('O', [('a', 'O')]))
np.dtype(('O', [('a', 'i8')]))
np.dtype(('i8', [('a', 'O')]))
np.dtype(('i4', [('a', 'i2'), ('b', 'i4')]))
np.dtype(('i8', [('a', 'i2'), ('b', 'i4')]))
np.dtype(('i4', {'names': ['a'], 'formats': ['i2']}))
np.dtype(('V', [('a', 'i2'), ('b', 'i4')]))
np.dtype((np.void, [('a', 'i2'), ('b', 'i4')]))
np.dtype((np.void, 10))
np.dtype((np.void, (3,)))
np.dtype((np.void, 'i4'))
np.dtype((np.str_, 3)), np.dtype((str, 3)), np.dtype((bytes, 3)), np.dtype((np.bytes_, 3))
np.dtype((np.int32, {'real': (np.int16, 0), 'imag': (np.int16, 2)}))
np.dtype((np.dtype('i4'), {'a': ('i2', 0)}))
np.dtype(('M8[s]', (2,)))
np.dtype(('T', (2,)))

np.dtype([('a',)])
np.dtype([('a', 'i4', 2, 3)])
np.dtype([('a', 'i4'), ('a', 'i4')])
np.dtype([('a', 'i4'), 'b'])
np.dtype([1])
np.dtype(['i4'])
np.dtype(['i4', 'f8'])
np.dtype([('a', 'foo')])
np.dtype([(1, 'i4')])
np.dtype([(b'a', 'i4')])
np.dtype([(None, 'i4')])
np.dtype([(('t', 'a'), 'i4'), ('t', 'i4')])
np.dtype([(('t', 'a'), 'i4'), (('t', 'b'), 'i4')])
np.dtype([(('a', 'a'), 'i4')])
np.dtype([((1, 'a'), 'i4')]).fields
np.dtype([((None, 'a'), 'i4')])
np.dtype([(('t',), 'i4')])
np.dtype([(('t', 'a', 'b'), 'i4')])
np.dtype([(('t', 1), 'i4')])
np.dtype([(('t', b'a'), 'i4')])
np.dtype([('f1', 'i4'), ('', 'i4')])
np.dtype([('f0', 'i4'), ('', 'i4')])
np.dtype([('a', 'i4', (2, 3)), ('b', 'i4', 1), ('c', 'i4', (1,)), ('d', 'i4', ())])
np.dtype([('a', 'S', 5)])
np.dtype([('a', 'S', (5,))])
np.dtype([('a', 'i4', -1)])
np.dtype([['a', 'i4']])
np.dtype([('a', 'i4', None)])
np.dtype([('é', 'i4')]).names
np.dtype([('a b', 'i4'), ("it's", 'i4')])

np.dtype({})
np.dtype({'names': ['a']})
np.dtype({'formats': ['i4']})
np.dtype({'names': ['a'], 'formats': ['i4', 'f8']})
np.dtype({'names': ['a', 'b'], 'formats': ['i4']})
np.dtype({'names': 'ab', 'formats': ['i4', 'f8']})
np.dtype({'names': ('a', 'b'), 'formats': ('i4', 'f8')})
np.dtype({'names': [1], 'formats': ['i4']})
np.dtype({'names': [b'a'], 'formats': ['i4']})
np.dtype({'names': ['a'], 'formats': ['foo']})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': [-1]})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': ['x']})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': [1.5]})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': [2**40]})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': []})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': None})
np.dtype({'names': ['a'], 'formats': ['i4'], 'titles': None})
np.dtype({'names': ['a'], 'formats': ['i4'], 'titles': []})
np.dtype({'names': ['a', 'b'], 'formats': ['i4', 'i4'], 'titles': [None, 't']})
np.dtype({'names': ['a', 'b'], 'formats': ['i4', 'i4'], 'titles': ['t', 't']})
np.dtype({'names': ['a', 'b'], 'formats': ['i4', 'i4'], 'titles': ['b', 't']})
np.dtype({'names': ['a', 'b'], 'formats': ['i4', 'i4'], 'titles': [3, (1, 2)]}).fields
np.dtype({'names': ['a'], 'formats': ['i4'], 'itemsize': 2})
np.dtype({'names': ['a'], 'formats': ['i4'], 'itemsize': -2})
np.dtype({'names': ['a'], 'formats': ['i4'], 'itemsize': 'x'})
np.dtype({'names': ['a'], 'formats': ['i4'], 'itemsize': None})
np.dtype({'names': ['a'], 'formats': ['i4'], 'itemsize': 9})
np.dtype({'names': ['a'], 'formats': ['i4'], 'itemsize': 9}, align=True)
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': [2]}, align=True)
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': [2], 'aligned': True})
np.dtype({'names': ['a'], 'formats': ['i4'], 'offsets': [2], 'aligned': 0})
np.dtype({'names': ['a'], 'formats': ['i4'], 'metadata': {'x': 1}}).metadata.copy()
np.dtype({'names': ['a'], 'formats': ['i4'], 'metadata': None}).metadata
np.dtype({'names': ['a'], 'formats': ['i4'], 'metadata': 3}).metadata
np.dtype({'names': ['a', 'a'], 'formats': ['i4', 'i4']})
np.dtype({'names': ['a', 'b'], 'formats': ['O', 'i4'], 'offsets': [0, 4]})
np.dtype({'names': ['a', 'b'], 'formats': ['O', 'O'], 'offsets': [0, 4]})
np.dtype({'names': ['a', 'b'], 'formats': ['O', 'O'], 'offsets': [0, 4], 'itemsize': None})
np.dtype({'names': ['a', 'b'], 'formats': ['O', 'O'], 'offsets': [0, 4], 'itemsize': 2.0})
np.dtype({'names': ['a', 'b'], 'formats': ['O', 'O'], 'offsets': [0, 8], 'itemsize': 2.0})
np.dtype({'names': ['a', 'b'], 'formats': ['i4', 'i4'], 'offsets': [0, 0]})
np.dtype({'names': ['a'], 'formats': ['i4'], 'foo': 3})
np.dtype({'a': 1})
np.dtype({'a': ('i4',)})
np.dtype({'a': ('i4', 'x')})
np.dtype({'a': ('i4', 0, 't', 5)})
np.dtype({'a': ('i4', 0), 1: ('i4', 4)})
np.dtype({'a': ('i4', 0), 'b': ('i4', 0)})
np.dtype({'b': ('i4', 4), 'a': ('i4', 0)}).names
np.dtype({'a': ['i4', 0]})
from collections import OrderedDict;; np.dtype(OrderedDict(names=['a'], formats=['i4']))
from types import MappingProxyType;; np.dtype(MappingProxyType({'names': ['a'], 'formats': ['i4']}))
np.dtype(np.dtype([('a', 'i4'), ('b', 'f8')]).fields)

# late: needs Y3
np.dtype(('i4', (np.int64(2), 3)))
np.dtype(('i4', np.int64(2)))
np.dtype('i1,i4', align=np.bool(True))
""")
def test_make(line, late):
    same_line(line, late)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@lines(r"""
class A: dtype = np.dtype('i4');; np.dtype(A)
class G: __getattr__ = lambda self, name: 1 / 0\nclass A: dtype = G();; np.dtype(A)
class G: __getattr__ = lambda self, name: 1 / 0\nclass A(np.void): dtype = G();; np.dtype(A)
A = type('A', (np.void,), {'__module__': 3});; np.dtype(A).name, str(np.dtype(A)), np.dtype((A, 3)).itemsize
class A(np.void): pass\ndel A.__module__;; np.dtype(A).name, repr(np.dtype((A, 'i4,i4')))
class A(str): __repr__ = lambda self: 'Q';; np.dtype(A('foo'))
class A(str): __repr__ = lambda self: 1 / 0;; np.dtype(A('foo'))
class A(str): __repr__ = lambda self: 1 / 0;; np.dtype(A('M8[foo]'))
class A(str): __repr__ = lambda self: 'Q';; np.dtype(A('f4')), np.dtype(A('>i4, f8'))
class A: dtype = np.dtype('i4');; np.dtype(A())
class A: dtype = 'i4';; np.dtype(A)
class A: dtype = 'i4';; np.dtype(A())
class A: dtype = 'foo';; np.dtype(A())
class A: dtype = None;; np.dtype(A())
class A: dtype = None;; np.dtype(A)
class A:\n        @property\n        def dtype(self): raise ValueError('x');; np.dtype(A())
class A:\n        @property\n        def dtype(self): raise AttributeError('x');; np.dtype(A())
class A:\n        @property\n        def dtype(self): return np.dtype('i4');; np.dtype(A)
class A:\n        @property\n        def dtype(self): return np.dtype('i4');; np.dtype(A())
class A:\n        __numpy_dtype__ = np.dtype('i2')\n        dtype = np.dtype('i4');; np.dtype(A())
class A:\n        __numpy_dtype__ = np.dtype('i2');; np.dtype(A)
class A: __numpy_dtype__ = 5;; np.dtype(A())
class A: __numpy_dtype__ = 'i4';; np.dtype(A())
class A: __numpy_dtype__ = None;; np.dtype(A())
class A(np.void): dtype = np.dtype([('a','i4')]);; d = np.dtype(A);; d, d.type.__name__
class A(np.void): pass;; d = np.dtype(A);; d.type is A, d.itemsize, d.num, d.name
class A(np.void): pass;; np.dtype((A, [('a','i4')])).type is A
class A(np.void): pass;; np.dtype((A, [('a','i4')])).name
class A(np.void): pass;; np.dtype((A, [('a','i4')])) == np.dtype([('a','i4')])
class A(np.void): pass;; np.dtype((A, [('a','i4')])).char
class A(np.str_): pass;; np.dtype(A).type
class A(np.int64): pass;; np.dtype(A).type
class A(np.float64): pass;; np.dtype(A)
class A(np.datetime64): pass;; np.dtype(A)
class A(np.object_): pass;; np.dtype(A)
class A: _dtype_ = 'i4';; np.dtype(A)
class A:\n        dtype = None;; a = A();; a.dtype = a;; np.dtype(a)
class A:\n        dtype = None;; A.dtype = A;; np.dtype(A)
np.dtype(np.array([1], 'i2'))
np.dtype(np.array([1], 'i2'), copy=True)

np.dtype(np.generic)
np.dtype(np.number)
np.dtype(np.inexact)
np.dtype(np.floating)
np.dtype(np.complexfloating)
np.dtype(np.integer)
np.dtype(np.signedinteger)
np.dtype(np.unsignedinteger)
np.dtype(np.flexible)
np.dtype(np.character)
np.dtype(np.bool), np.dtype(np.int8), np.dtype(np.uint64), np.dtype(np.longlong), np.dtype(np.str_)
np.dtype(np.bytes_), np.dtype(np.void), np.dtype(np.datetime64), np.dtype(np.timedelta64), np.dtype(np.object_)
np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.complex64), np.dtype(np.complex128)

np.dtype(np.dtypes.Int64DType)
np.dtype(np.dtypes.StringDType)
np.dtype(np.dtypes.StrDType)
np.dtype(np.dtype)
np.dtype(type(np.dtype))
np.dtype(np.dtypes.Int64DType())
np.array([1], dtype=np.dtypes.Float32DType)
np.array(['x'], dtype=np.dtypes.StrDType)
np.zeros(2, dtype=np.dtypes.Float32DType)

import ctypes;; np.dtype(ctypes.c_int), np.dtype(ctypes.c_double), np.dtype(ctypes.c_char), np.dtype(ctypes.c_bool)
import ctypes;; np.dtype(ctypes.c_int8 * 3)
import ctypes;; np.dtype(ctypes.c_int16.__ctype_be__)
import ctypes;; np.dtype(ctypes.py_object)
import ctypes;; np.dtype(ctypes.POINTER(ctypes.c_int))
import ctypes;; np.dtype(ctypes.c_void_p)
import ctypes;; np.dtype(ctypes.c_char_p)
import ctypes;; A = type('A', (ctypes.Structure,), {'_fields_': [('a', ctypes.c_uint8), ('b', ctypes.c_double)]});; np.dtype(A)
import ctypes;; A = type('A', (ctypes.Structure,), {'_pack_': 1, '_layout_': 'ms', '_fields_': [('a', ctypes.c_uint8), ('b', ctypes.c_double)]});; np.dtype(A)
import ctypes;; A = type('A', (ctypes.Union,), {'_fields_': [('a', ctypes.c_uint8), ('b', ctypes.c_double)]});; np.dtype(A)
import ctypes;; A = type('A', (ctypes.Structure,), {'_fields_': [('a', ctypes.c_uint8, 3)]});; np.dtype(A)
import ctypes;; A = type('A', (ctypes.Structure,), {});; np.dtype(A)
import ctypes;; A = type('A', (ctypes.Structure,), {'_fields_': [('a', ctypes.c_uint8)]});; np.dtype(A())
import ctypes;; np.dtype(ctypes.c_int(3))
""")
def test_objects(line, late):
    same_line(line, late)


@lines(r"""
np.dtype('i4') == 'i4', np.dtype('i4') == np.int32, np.dtype('i4') == int, np.dtype('i4') == 'foo'
np.dtype('i4') != 'i4', np.dtype('i4') != np.int32, np.dtype('i4') != int, np.dtype('i4') != 'foo'
np.dtype('i4') == None, np.dtype('f8') == None, None == np.dtype('f8'), np.dtype('f8') != None
np.dtype('i4') == object(), np.dtype('i4') == 3, np.dtype('i4') == [('a',)], np.dtype('i4') == (2,)
np.dtype('i4') < 'i8', np.dtype('i4') <= 'i4', np.dtype('i4') > 'i8', np.dtype('i4') >= 'i8'
np.dtype('i4') < 'foo'
np.dtype('i4') < None
np.dtype('i4') < 3
np.dtype('i8') == np.dtype('q'), np.dtype('i8') <= np.dtype('q'), np.dtype('i8') < np.dtype('q')
hash(np.dtype('i8')) == hash(np.dtype('q'))
np.dtype('<i4') == np.dtype('>i4'), hash(np.dtype('<i4')) == hash(np.dtype('>i4'))
np.dtype('S3') < np.dtype('S5'), np.dtype('S3') == np.dtype('S5'), np.dtype('S3') < np.dtype('U3')
np.dtype('M8[s]') == np.dtype('M8[1000ms]'), np.dtype('m8') == np.dtype('m8')
np.dtype('M8') == np.dtype('M8[s]'), np.dtype('m8') == np.dtype('M8')
np.dtype([('a','i4')]) == [('a','i4')], np.dtype([('a','i4')]) == [('b','i4')]
np.dtype([('a','i4')]) == np.dtype([(('t','a'),'i4')]), hash(np.dtype([('a','i4')])) == hash(np.dtype([(('t','a'),'i4')]))
np.dtype([('a','i4')]) == np.dtype([('a','i4')], align=True)
np.dtype([('a','i4')]) == np.dtype([('a','i4')], metadata={'x':1})
np.dtype(('i4',(2,))) == np.dtype(('i4',2)), np.dtype(('i4',(2,))) == np.dtype(('i4',(1,2)))
np.dtype([]) == np.dtype([]), np.dtype([]) == np.dtype('V0'), np.dtype('V') == np.dtype([])
np.dtype({'names':[],'formats':[],'itemsize':8}) == np.dtype('V8')
np.dtype('T') == np.dtype('T'), np.dtype('T') == 'T', np.dtype('T') == np.dtypes.StringDType(coerce=False)
np.dtype('T') < np.dtype('T')
np.dtype('i4') == np.dtype('T'), np.dtype('T') == np.dtype('i4')
np.dtype('O') == object, np.dtype('O') == dict, np.dtype('O') == list
np.dtype([('a','i4'),('b','i4')]) == np.dtype([('b','i4'),('a','i4')])
a = {np.dtype('i4'): 1, np.dtype('f8'): 2};; a[np.dtype('int32')], a[np.dtype(float)]

# late: needs W-datetime
np.dtype('M8[s]') < np.dtype('M8[ms]'), np.dtype('M8[s]') > 'M8[D]', np.dtype('m8[s]') <= 'm8[Y]', np.dtype('M8') < 'M8[s]'

np.dtype([('a','i4'),('b','f8')])['b']
np.dtype([('a','i4'),('b','f8')])[0], np.dtype([('a','i4'),('b','f8')])[-1]
np.dtype([('a','i4'),('b','f8')])[2]
np.dtype([('a','i4'),('b','f8')])[-3]
np.dtype([('a','i4'),('b','f8')])['c']
np.dtype([('a','i4'),('b','f8')])[['b']]
np.dtype([('a','i4'),('b','f8')])[['b','a']]
np.dtype([('a','i4'),('b','f8')])[['b','b']]
np.dtype([('a','i4'),('b','f8')])[['b','c']]
np.dtype([('a','i4'),('b','f8')])[[]]
np.dtype([('a','i4'),('b','f8')])[[1]]
np.dtype([('a','i4'),('b','f8')])[('a',)]
np.dtype([('a','i4'),('b','f8')])[1.5]
np.dtype([('a','i4'),('b','f8')])[b'a']
np.dtype([('a','i4'),('b','f8')])[None]
np.dtype([('a','i4'),('b','f8')])[np.array(1)]
np.dtype([('a','i4'),('b','f8')])[True]
np.dtype([('a','i4'),('b','f8')])[2**70]
np.dtype([('a','i4'),('b','f8')])[0:1]
np.dtype([(('t','a'),'i4'),('b','f8')])['t']
np.dtype([(('t','a'),'i4'),('b','f8')])[['t']]
np.dtype([(('t','a'),'i4'),('b','f8')])[['a']].fields
np.dtype([('a','i1'),('b','f8')], align=True)[['b']]
np.dtype('i4')['a']
np.dtype('i4')[0]
np.dtype('T')['a']
np.dtype([('a','i4')], metadata={'x':1})[['a']].metadata
len(np.dtype('i4')), len(np.dtype('i4,i4')), len(np.dtype([]))
bool(np.dtype('i4')), bool(np.dtype([])), bool(np.dtype('T'))
'a' in np.dtype([('a','i4')])
list(np.dtype([('a','i4')]))

np.dtype('i4') * 3
3 * np.dtype('i4')
np.dtype('i4') * 0
np.dtype('i4') * -1
np.dtype('i4') * 1
np.dtype('i4') * 2.5
np.dtype([('a','i4')]) * 2
np.dtype('S') * 2
np.dtype('i4') * 2 * 3
np.dtype('i4') + np.dtype('i4')

np.dtype('i4').newbyteorder(), np.dtype('i4').newbyteorder('S'), np.dtype('i4').newbyteorder('>'), np.dtype('i4').newbyteorder('=')
np.dtype('i4').newbyteorder('big'), np.dtype('i4').newbyteorder('little'), np.dtype('i4').newbyteorder('native'), np.dtype('i4').newbyteorder('I')
np.dtype('i4').newbyteorder('foo')
np.dtype('i4').newbyteorder('')
np.dtype('i4').newbyteorder(3)
np.dtype('i4').newbyteorder(None)
np.dtype('i4').newbyteorder(b'S')
np.dtype('i4').newbyteorder(new_order='S')
np.dtype('i4').newbyteorder('S', 'S')
np.dtype('i1').newbyteorder('S'), np.dtype('S3').newbyteorder('S'), np.dtype('U3').newbyteorder('S'), np.dtype('O').newbyteorder('S')
np.dtype('i4,(2,)f8,S3').newbyteorder(), np.dtype('M8[s]').newbyteorder()
np.dtype([('a',[('b','i4')])]).newbyteorder('>')
np.dtype('T').newbyteorder()
np.dtype('i4').newbyteorder('=') is np.dtype('i4')

a = np.dtype([('a','i4'),('b','f8')]);; a.names = ['x','y'];; a, a.fields['x'], a.names
a = np.dtype([('a','i4'),('b','f8')]);; a.names = ('b','a');; a
a = np.dtype([('a','i4'),('b','f8')]);; a.names = ['x']
a = np.dtype([('a','i4'),('b','f8')]);; a.names = ['x', 1]
a = np.dtype([('a','i4'),('b','f8')]);; a.names = ['x', 'x']
a = np.dtype([('a','i4'),('b','f8')]);; a.names = ['x', '']
a = np.dtype([('a','i4'),('b','f8')]);; a.names = 'xy';; a
a = np.dtype([('a','i4'),('b','f8')]);; a.names = 3
a = np.dtype([('a','i4'),('b','f8')]);; a.names = None
a = np.dtype([('a','i4'),('b','f8')]);; del a.names
a = np.dtype([('a','i4'),('b','f8')]);; a.names = {'x', 'y'}
a = np.dtype([(('t','a'),'i4'),('b','f8')]);; a.names = ['x','y'];; a
a = np.dtype([(('t','a'),'i4'),('b','f8')]);; a.names = ['t','y'];; a.names
a = np.dtype('i4');; a.names = ['x']
a = np.dtype([('a','i4')]);; h = hash(a);; a.names = ['b'];; h == hash(a), hash(a) == hash(np.dtype([('b','i4')]))
b = np.zeros(2, [('a','i4')]);; c = b[:1];; b.dtype.names = ['q'];; b.dtype, c.dtype, b['q'], c['q'], b.dtype is c.dtype
b = np.zeros(2, [('a','i4')]);; b.dtype.names = ['q'];; b.dtype.names = ['r'];; b['r'], b.tolist()
d = np.dtype([('a','i4')]);; b = np.zeros(2, d);; d.names = ['q'];; b.dtype.names, b.dtype is d
d = [np.dtype([('a','i4')]) for _ in range(100)];; b = [np.zeros(1, e) for e in d];; [setattr(e, 'names', [f'n{i}']) for i, e in enumerate(d)];; d = d[::3];; [setattr(e, 'names', [f'm{i}']) for i, e in enumerate(d)];; [a.dtype.names for a in b]
d = np.dtype([('a','i4')]);; b = np.zeros(2, d);; d.names = ['q'];; b['a']

np.dtype('i4').foo
np.dtype('i4').kind = 'x'
np.dtype('i4').foo = 3
del np.dtype('i4').num
np.dtype([('a','i4')]).fields['a'] = 3
np.dtype('i4').__array_priority__
np.dtype([('a','i4')]).fields.keys()
np.dtype('i4').names is None, np.dtype('i4').fields is None, np.dtype('i4').metadata is None, np.dtype('i4').subdtype is None
np.dtype.__name__, np.dtype.__module__, np.dtype.__qualname__, np.dtype.__mro__, type(np.dtype)
sorted(k for k in dir(np.dtype) if k not in ('__slotnames__', '__module__'))
sorted(k for k in vars(np.dtype) if k not in ('__slotnames__', '__module__'))
sorted(k for k in vars(np.dtypes.Int64DType) if k != '__module__')
np.dtype.__class_getitem__(int)
np.dtype[int]
np.dtype[int, float]
np.dtype[()]
np.dtype[np.dtype]
np.dtypes.Int64DType[int]
np.dtype[int].__args__, np.dtype[int].__origin__ is np.dtype
np.dtype.__hash__(3)
np.dtype.num.__get__(3)
import weakref;; weakref.ref(np.dtype('i4'))
np.dtype('i4')()
np.dtype('i4').__init__()
np.dtype('i4').__sizeof__() > 10
""")
def test_methods(line, late):
    same_line(line, late)


@lines(r"""
f'{np.dtype("i4")}', f'{np.dtype("i4")!r}', '%s' % np.dtype('S3')
repr(np.dtype('i4,f8')), str(np.dtype('i4,f8'))
repr(np.dtype('i1,f8', align=True)), str(np.dtype('i1,f8', align=True))
repr(np.dtype([('a','i4',(2,)),('b',[('c','>f4')])])), str(np.dtype([('a','i4',(2,)),('b',[('c','>f4')])]))
repr(np.dtype({'names':['a','b'],'formats':['i4','f8'],'offsets':[8,0],'titles':['x',None],'itemsize':20}))
repr(np.dtype(('i4',(2,3)))), str(np.dtype(('i4',(2,3))))
repr(np.dtype((np.int32,[('a','i2'),('b','i2')]))), str(np.dtype((np.int32,[('a','i2'),('b','i2')])))
repr(np.dtype('M8[s]')), str(np.dtype('M8[s]')), str(np.dtype('m8')), repr(np.dtype('>M8[25us]'))
repr(np.dtype('S')), repr(np.dtype('U')), repr(np.dtype('V')), repr(np.dtype('O')), repr(np.dtype('?'))
repr(np.dtype('i4', metadata={'a': 1})), repr(np.dtype([('a','i4')], metadata={'a': 1}))
repr(np.dtype([('a','i4')], align=True)), repr(np.dtype([], align=True)), str(np.dtype([]))
repr(np.dtype([('é\t\'"', 'i4')]))
np.dtype('i4').name, np.dtype('S3').name, np.dtype('U3').name, np.dtype('V3').name, np.dtype('O').name, np.dtype('i4,i4').name
np.dtype('S').name, np.dtype('U0').name, np.dtype(('i4',(2,))).name, np.dtype('M8').name, np.dtype('M8[3s]').name
np.dtype('T').name, np.dtype('T').str, np.dtype('T').char, np.dtype('T').num
""")
def test_text(line, late):
    same_line(line, late)


@lines(r"""
np.dtype('i4').__reduce__()
np.dtype('>i4').__reduce__()
np.dtype('S3').__reduce__(), np.dtype('U3').__reduce__(), np.dtype('V3').__reduce__(), np.dtype('O').__reduce__(), np.dtype('?').__reduce__()
np.dtype('M8[3s]').__reduce__()
np.dtype('m8').__reduce__()
np.dtype([('a','i4'),('b','S3')]).__reduce__()
np.dtype([('a','i4'),('b','S3')], align=True).__reduce__()
np.dtype([(('t','a'),'i4')]).__reduce__()
np.dtype(('i4',(2,3))).__reduce__()
np.dtype(('i4',[('a','i2'),('b','i2')])).__reduce__()
np.dtype('i4', metadata={'a': 1}).__reduce__()
np.dtype([('a','i4')], metadata={'a': 1}).__reduce__()
np.dtype('M8[s]', metadata={'a': 1}).__reduce__()
np.dtype('O,i4').__reduce__()
class A(np.void): pass;; np.dtype((A, [('a','i4')])).__reduce__()[1][0].__name__
np.dtype('i4').__reduce__(1)
import pickle;; a = pickle.loads(pickle.dumps(np.dtype('?')));; a, a is np.dtype('?'), a.isbuiltin, a.flags
import pickle;; a = pickle.loads(pickle.dumps(np.dtype('>M8[s]')));; a, a.isbuiltin, a.flags
import copy;; a = np.dtype('i4');; copy.copy(a) is a, copy.deepcopy(a) is a, copy.copy(a) == a
np.dtypes.StringDType(coerce=False).__reduce__()[1]
np.dtypes.StringDType(na_object=None).__reduce__()[1]

a = np.dtype('V8');; a.__setstate__((3, '|', None, ('a',), {'a': (np.dtype('i4'), 0)}, 8, 1, 16));; a
a = np.dtype('i4');; a = np.dtype('i4', copy=True);; a.__setstate__((3, '>', None, None, None, -1, -1, 0));; a
a = np.dtype('i4', copy=True);; a.__setstate__((4, '>', None, None, None, -1, -1, 0, {'x': 1}));; a, a.metadata.copy()
a = np.dtype('i4', copy=True);; a.__setstate__((5, '>', None, None, None, -1, -1, 0))
a = np.dtype('i4', copy=True);; a.__setstate__((1, '>'))
a = np.dtype('i4', copy=True);; a.__setstate__(())
a = np.dtype('i4');; a.__setstate__((3, '>', None, None, None, -1, -1, 0));; np.dtype('i4')
a = np.dtype('V8');; a.__setstate__((3, 'x', None, None, None, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, 5, None, None, None, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, b'|', None, None, None, 8, 1, 0));; a
a = np.dtype('V8');; a.__setstate__((3, b'||', None, None, None, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, '|', (np.dtype('i4'), (2,)), None, None, 8, 4, 0));; a
a = np.dtype('V8');; a.__setstate__((3, '|', (np.dtype('i4'), 2), None, None, 8, 4, 0));; a
a = np.dtype('V8');; a.__setstate__((3, '|', (np.dtype('i4'), 'x'), None, None, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, '|', 5, None, None, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, '|', None, ('a',), None, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, '|', None, None, {'a': (np.dtype('i4'), 0)}, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, '|', None, ('a',), 5, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((3, '|', None, 5, {'a': (np.dtype('i4'), 0)}, 8, 1, 0))
a = np.dtype('V8');; a.__setstate__((2, '|', None, ('a',), {'a': (np.dtype('i4'), 0)}, 8, 1, 0));; a
a = np.dtype('V8');; a.__setstate__(('|', None, {-1: ['a'], 'a': (np.dtype('i4'), 0)}, 8, 1));; a
a = np.dtype('M8');; a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, (b'D', 3, 1, 1))));; a
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, ({'x': 1}, ('D', 3, 1, 1))));; a, a.metadata.copy()
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, (b'D', 3, 1, 5))));; a
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, ('D', 0, 1, 1))))
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, ('q', 1, 1, 1))))
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, ('D', 3, 1))))
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, ('D',))))
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, (None, 'D')))
a = np.dtype('M8[s]');; a.__setstate__((4, '>', None, None, None, -1, -1, 0, 5))
a = np.dtype('S3');; a.__setstate__((3, '|', None, None, None, 5, 1, 0));; a
a = np.dtype('T');; a.__setstate__((3, '|', None, None, None, 5, 1, 0))
""")
def test_reduce(line, late):
    same_line(line, late)


@pytest.mark.parametrize("spec", [s for s in SPECS if not (isinstance(s, str) and s in LONG or s == [("a", "T")] or s == ("i4", {"metadata": 1}))], ids=str)
@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle(spec, protocol):
    d = np().dtype(spec)
    theirs = pickle.loads(real(pickled, spec, protocol))
    ours = pickle.dumps(d, protocol)
    facts = real(pickled_facts, spec)
    for back in (theirs, pickle.loads(ours), copy.copy(d), copy.deepcopy(d)):
        assert type(back) is type(theirs)
        assert back == d and hash(back) == hash(d) and repr(back) == repr(d)
        if d.char != "T":
            assert (back.flags, back.alignment, back.isalignedstruct) == facts


def pickled_facts(spec):
    import copy

    d = copy.copy(np.dtype(spec))
    return None if d.char == "T" else (d.flags, d.alignment, d.isalignedstruct)


def pickled(spec, protocol):
    import pickle

    return pickle.dumps(np.dtype(spec), protocol)



@pytest.mark.parametrize("state, error", [
    ("3", SystemError),
    ("(3, '|', None, (1,), {'a': (d('i4'), 0)}, 8, 1, 0)", SystemError),
    ("(1, '|', None, ('a',), {'a': (d('i4'), 0)}, 8, 1)", SystemError),
    # NumPy makes an object of these with which it crashes sooner or later.
    ("(3, '|', None, ('a', 'b'), {'a': (d('i4'), 0)}, 8, 1, 0)", SystemError),
    ("(3, '|', (d('i4'), -2), None, None, 8, 1, 0)", ValueError),
    ("(3, '|', None, ('a',), {'a': (d('i4'), 6)}, 8, 1, 0)", ValueError),
    ("(3, '|', None, ('a',), {'a': (d('i4'), -2)}, 8, 1, 0)", TypeError),
    ("(3, '|', None, ('a',), {'a': 5}, 8, 1, 0)", (ValueError, TypeError, SystemError)),
    ("(3, '|', None, None, None, -8, 1, 0)", ValueError),
    ("(3, '|', (d('O'), 1), None, None, 8, 1, 0)", None),
])
def test_corrupt_pickles(state, error):
    m = np()
    d = m.dtype("V8")
    state = eval(state, {"d": m.dtype})
    if error is None:
        d.__setstate__(state)
        assert m.zeros(2, [("a", d)])["a"].shape == (2, 1)
        return
    with pytest.raises(error):
        d.__setstate__(state)
    repr(d), d.fields, d.descr, m.zeros(2, [("a", d)]).tobytes()


def test_recursion():
    m = np()
    endless = []
    endless.append(("f", endless))
    with pytest.raises(RecursionError):
        m.dtype(endless)
    endless = {"names": ["self"], "formats": [None], "offsets": [0]}
    endless["formats"][0] = endless
    with pytest.raises(RecursionError):
        m.dtype(endless)
    deep = "i4"
    for _ in range(100000):
        deep = (deep, (1,))
    with pytest.raises(RecursionError):
        m.dtype(deep)
    # Objects like these are fine if they are made step by step.
    d = m.dtype("i4")
    for _ in range(100000):
        d = m.dtype((d, (1,)))
    # Not everything can be done with them (NumPy crashes).
    with pytest.raises(RecursionError):
        d.newbyteorder()
    with pytest.raises(RecursionError):
        m.promote_types(d, d)
    with pytest.raises(ValueError, match=r"number of dimensions must be within \[0, 64\]"):
        m.zeros(2, d)
    assert not m.can_cast(d, d) and d == d and hash(d)
    held = d.base
    del d, held
    d = m.dtype("i4")
    for _ in range(500):
        d = m.dtype([("a", d)])
    assert m.can_cast(d, m.promote_types(d, d)) and hash(d) == hash(d.newbyteorder("="))
    assert m.zeros(1, d).tobytes() == bytes(4)
    with pytest.raises(RecursionError):
        m.dtype([("a", d)])


def test_unit_divided_by_zero():
    """NumPy crashes."""
    with pytest.raises(ValueError):
        np().dtype("m8[s/0]")


def test_references():
    """Nothing keeps dtypes or what they refer to alive."""
    m = np()

    class Thing:
        pass

    def refs(make):
        thing = Thing()
        gone = weakref.ref(thing)
        make(thing)
        del thing
        gc.collect()
        return gone() is None

    assert refs(lambda t: m.dtype("i4", metadata={"t": t}))
    assert refs(lambda t: m.dtype([("a", "i4")], metadata={"t": t}).newbyteorder().metadata)
    assert refs(lambda t: m.StringDType(na_object=t))
    assert refs(lambda t: m.zeros(3, m.dtype("i4", metadata={"t": t})))
    assert refs(lambda t: m.dtype([(((t, 1), "a"), "i4")]).fields)


@pytest.mark.parametrize("make", [
    "m.dtype('i4')", "m.dtype([('a', 'i4'), ('b', 'S3', 2)]).fields", "m.dtype('S3').name", "repr(m.dtype('i4,i4'))",
    "m.dtype({'names': ['a'], 'formats': ['i4'], 'titles': ['t']}).descr", "hash(m.dtype('i4,S3'))",
    "m.dtype([('a', 'i4')]) == [('a', 'i4')]", "m.StringDType(na_object=x)", "m.dtype('i4,i4')[['f0']]",
    "m.dtype('i4', metadata={'x': x})", "pickle.loads(pickle.dumps(m.dtype('i4,i4')))", "m.result_type('i4', 3.0, [('a', 'i4')][0][1])",
    "m.can_cast('i4', 'f8')", "m._get_castingimpl(type(m.dtype('i4')), type(m.dtype('i8')))",
])
def test_memory(make):
    m, x = np(), object()
    code = compile(make, "make", "eval")
    scope = {"m": m, "x": x, "pickle": pickle}
    for _ in range(50):
        eval(code, scope)
    gc.collect()
    before = sys.getrefcount(x), sys.getrefcount(m.dtype("i4")), sys.getallocatedblocks()
    for _ in range(3000):
        eval(code, scope)
    gc.collect()
    after = sys.getrefcount(x), sys.getrefcount(m.dtype("i4")), sys.getallocatedblocks()
    assert after[:2] == before[:2]
    assert after[2] - before[2] < 300


def test_ctypes_is_found():
    assert np().dtype(ctypes.c_int).num == 5
