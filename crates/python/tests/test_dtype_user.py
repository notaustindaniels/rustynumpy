"""Dtypes that do not belong to NumPy, against the two of its test modules: `rational` is registered
like old extensions do it, and `_ScaledFloatTestDType` brings its own class and has parameters."""

import sys
import types

import pytest

from conftest import compiled, lines, same, same_line, selftest


class rational:
    def __init__(self, n=0, d=1):
        self.n, self.d = n, d

    def __repr__(self):
        return f"rational({self.n},{self.d})" if self.d != 1 else f"rational({self.n})"

    def __eq__(self, other):
        return isinstance(other, rational) and (self.n, self.d) == (other.n, other.d)

    __hash__ = None


rational.__module__ = "numpy._core._rational_tests"
rational.__qualname__ = "rational"


@pytest.fixture(autouse=True)
def modules(monkeypatch):
    own = types.ModuleType("numpy._core._rational_tests")
    selftest().register_fraction(rational)
    own.rational = rational
    monkeypatch.setitem(sys.modules, "numpy._core._rational_tests", own)
    module = compiled("numpy._core._multiarray_umath")
    monkeypatch.setattr(module, "_get_sfloat_dtype", selftest().scaled_dtype)
    monkeypatch.setitem(sys.modules, "numpy._core._multiarray_umath", module)


@lines(r"""
d
str(d)
d.name
d.char
d.kind
d.num>=256
d.type
d.itemsize
d.alignment
d.flags
d.isbuiltin
d.isnative
d.byteorder
d.str
d.descr
d.hasobject
type(d)
type(d).__mro__
type(d).type
type(d)._legacy
type(d)._abstract
type(d)._parametric
type(d).__module__
type(d).__name__
d is np.dtype(rational)
type(d)()
np.dtype[rational]
np.dtype(rational,copy=True) is d
np.dtype(rational,metadata={'a':1})
np.dtype(rational,metadata={'a':1})==d
d.newbyteorder()
d.newbyteorder() is d
d=='i8'
hash(d)==hash(np.dtype(rational))
d.__reduce__()
pickle.loads(pickle.dumps(d))
np.dtype([('a',rational),('b','i1')],align=True)
np.dtype((rational,2))
np.dtype((rational,(2,3))).base is d
d*3
np.dtype('i4,'+d.char)
np.dtype('V')<d
d<=d
np.can_cast(rational,'f8')
np.can_cast('i4',rational)
np.can_cast('i8',rational)
np.can_cast(rational,'i8','unsafe')
np.can_cast(rational,'S','unsafe')
np.can_cast(rational,'O')
np.promote_types(rational,'i4')
np.promote_types(rational,'f4')
np.promote_types(rational,'f8')
np.promote_types('i1',rational)
np.promote_types(rational,'S2')
np.promote_types(rational,rational)
np.result_type(rational,1)
np.result_type(rational,1.)
np.result_type(rational,1j)
np.min_scalar_type(np.zeros((),rational))
g(type(d),type(np.dtype('f8')))
g(type(np.dtype('i4')),type(d))
g(type(d),type(d))
g(type(d),type(np.dtype('f8')))._resolve_descriptors((d,None))
g(type(np.dtype('i4')),type(d))._resolve_descriptors((np.dtype('i4'),None))
g(type(d),type(d))._resolve_descriptors((d,d))
g(type(d),type(np.dtype('S')))
g(type(d),type(np.dtype('S')))._resolve_descriptors((d,None))
g(type(d),type(np.dtype('O')))
g(type(d),type(np.dtype('V')))
g(type(d),type(np.dtype('V')))._resolve_descriptors((d,None))
g(type(d),type(np.dtype('M8')))
g(type(d),type(np.dtype('M8')))._resolve_descriptors((d,None))
np.zeros(2,rational)
[(x.n, x.d) for x in np.zeros(2,rational).tolist()]
a = np.zeros(2,rational);; a[1] = rational(1, 2);; x = a.item(1);; x.n, x.d
np.zeros(2,rational).fill('x')
np.zeros(1,rational).__setitem__(0,1.5)
np.zeros(2,rational).fill([1])
np.dtype(d.char)
type(d)(1)
np.dtype(type(d))
type(d).names
d.fields
d.names
d.base is d
d.shape
d.isalignedstruct
d.metadata
bool(d)
len(d)

np.array([rational(1,2),3],rational)
np.array([rational(1,2)])
np.array([1,2]).astype(rational)
np.array([rational(1,2)]).astype('f8')
""")
def test_registered(line, late):
    start = "from numpy._core._rational_tests import rational;; d = np.dtype(rational);; g = np.umath._get_castingimpl;; import pickle;; "
    same_line(start + line, late)


def test_number_of_a_registered_dtype():
    """`np.dtype` refuses it. The number depends on how many dtypes were registered before."""

    def refusal():
        from numpy._core._rational_tests import rational

        num = np.dtype(rational).num
        try:
            return np.dtype(num)
        except TypeError as error:
            return str(error).replace(str(num), "NUM")

    same(refusal)


@lines(r"""
SF
SF.__mro__
SF.__name__, SF.__module__
SF._legacy, SF._abstract, SF._parametric
SF.type
SF()
SF() is SF()
SF(1.0) is SF()
SF(2.0)
SF(scaling=2)
SF('x')
SF(1, 2)
SF(factor=1)
s, str(s), s.name
s.num, s.char, s.kind, s.type
s.itemsize, s.alignment, s.byteorder
s.flags
s.isbuiltin, s.isnative, s.hasobject
s.descr
s.str
s.fields, s.names, s.shape, s.base is s, s.metadata, len(s), bool(s)
s.scaled_by(2.0), s.scaled_by(2)
s.scaled_by(2.0).get_scaling()
s.__reduce__()
s == SF(2.0), s == SF(-2.0), s == SF(3.0), s == 'f8', 'f8' == s, s != SF(2.0)
s < SF(3.0)
s <= SF(2.0)
np.dtype(s) is s
np.dtype(SF)
np.dtype(s, copy=True)
np.dtype(s, metadata={'a': 1})
np.dtype((s, 2))
np.dtype([('a', s), ('b', 'i1')])
np.dtype([('a', s), ('b', 'i1')], align=True).itemsize
s.newbyteorder()
s.newbyteorder('S')
hash(s) == hash(SF(2.0))
np.dtype[s]
np.can_cast(s, SF(3.0)), np.can_cast(s, SF(3.0), 'same_kind'), np.can_cast(s, SF(-2.0), 'equiv'), np.can_cast(s, SF(2.0), 'no')
np.can_cast(s, 'f8'), np.can_cast(s, 'f8', 'same_kind')
np.can_cast('f8', s), np.can_cast('f8', s, 'same_kind')
np.can_cast(s, '?'), np.can_cast(s, '?', 'unsafe')
np.can_cast(s, 'i4', 'unsafe')
np.can_cast('f4', s, 'unsafe')
np.promote_types(s, 'f8')
np.promote_types('f8', s)
np.promote_types(s, 'f4')
np.promote_types(s, 'M8')
np.promote_types(s, SF(3.0)), np.promote_types(SF(3.0), s)
np.promote_types(s, s) is s
np.result_type(s, SF(4.0), 'f8')
np.result_type(s, 1.0)
np.result_type(s, 1)
g(SF, SF), g(type(np.dtype('f8')), SF), g(SF, type(np.dtype('f8'))), g(SF, type(np.dtype('?')))
g(SF, type(np.dtype('i4')))
[g(*c)._supports_unaligned for c in [(SF, SF), (SF, type(np.dtype('f8'))), (type(np.dtype('f8')), SF)]]
g(SF, SF)._resolve_descriptors((s, None))
g(SF, SF)._resolve_descriptors((s, SF(3.0)))
g(SF, SF)._resolve_descriptors((s, SF(-2.0)))
g(SF, SF)._resolve_descriptors((np.dtype('f8'), s))
a = np.array([1., 2., 3.]).view(SF(2.0));; a.tolist(), a.dtype
a = np.array([1., 2., 3.]).view(SF(2.0));; b = np.zeros(3).view(SF(4.0));; g(SF, SF)._simple_strided_call((a, b));; b.view('f8').tolist()
a = np.array([1., 2., 3.]).view(SF(2.0));; b = np.zeros(3).view(SF(float('inf')));; g(SF, SF)._simple_strided_call((a, b))
a = np.array([1., 0., 3.]).view(SF(2.0));; b = np.array([1, 1, 1], '?');; g(SF, type(b.dtype))._simple_strided_call((a, b));; b.tolist()
a = np.array([1., 2., 3.]).view(SF(2.0));; a.astype(SF(4.0)).view('f8').tolist()
a = np.array([1., 2., 3.]).view(SF(2.0));; a.astype(SF).view('f8').tolist()
a = np.array([1., 2., 3.]).view(SF(2.0));; a.astype('f8').tolist()
a = np.array([1., 2., 3.]).view(SF(2.0));; a.astype('i4')
a = np.zeros(2).view(SF(2.0));; a[0] = 5.;; a.tolist(), a.view('f8').tolist()
a = np.zeros(2).view(SF(2.0));; a.fill(5.);; a.tolist()
a = np.zeros(2).view(SF(2.0));; a.item(0)
np.zeros(2, SF(2.0)).dtype
np.zeros(2, SF).dtype

a = np.zeros(2).view(SF(2.0));; a.fill(5)
""")
def test_class(line, late):
    start = "SF = __import__('numpy._core._multiarray_umath', fromlist=['x'])._get_sfloat_dtype();; s = SF(2.0);; g = np.umath._get_castingimpl;; "
    same_line(start + line, late)


def test_registering_twice():
    s = selftest()
    assert s.register_fraction(rational) is s.register_fraction(rational)
    assert s.scaled_dtype() is s.scaled_dtype()
