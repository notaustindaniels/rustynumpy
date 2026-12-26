"""`np.array` of any object: dtypes, shapes, errors (`array_coercion.c`)."""

import sys

import pytest
from conftest import lines, same_each, same_line


def convert(t, options):
    from samples import objects

    calls = []
    objs = objects(np, calls)
    objs[0:0] = [[...]]
    objs[0][0] = objs[0]  # it contains itself
    for o in objs:
        t(lambda: np.array(o, **options))
    # iterators are no sequences
    t(lambda: np.array(iter([1, 2]), **options).shape)
    t(lambda: np.array((i for i in range(3)), **options).shape)
    t(lambda: calls)


@pytest.mark.parametrize(
    "options",
    [
        {}, {"dtype": "i4"}, {"dtype": "O"}, {"dtype": "S"}, {"dtype": "U"}, {"dtype": "S2"},
        {"dtype": "M8"}, {"dtype": "M8[D]"}, {"dtype": "m8[s]"}, {"dtype": "V"}, {"dtype": "V3"},
        {"dtype": "?"}, {"dtype": "D"}, {"dtype": "i4,f8"}, {"dtype": "i4,(2,)i4"}, {"dtype": "T"},
        {"dtype": "u1"}, {"dtype": "f2"}, {"dtype": ">f8"}, {"dtype": "c"},
        {"copy": False}, {"copy": None}, {"ndmin": 3}, {"ndmax": 1}, {"ndmax": 0}, {"order": "F"},
        {"order": "C", "ndmin": 2}, {"dtype": "O", "ndmax": 1}, {"dtype": "f8", "copy": False},
    ],
    ids=str,
)
def test_all_objects(options):
    same_each(convert, options, late="F-object, W-datetime and W-vstring")


def assign(t, dtype, shape):
    from samples import objects

    calls = []
    for o in objects(np, calls):
        def run():
            a = np.zeros(shape, dtype)
            a[...] = o
            return a

        t(run)
    t(lambda: calls)


@pytest.mark.parametrize("dtype", ["i4", "f8", "O", "S2", "U3", "M8[D]", "V3", "i4,f8", "T", "?"])
@pytest.mark.parametrize("shape", [(), (2,), (2, 2)], ids=str)
def test_assign_all_objects(dtype, shape):
    same_each(assign, dtype, shape, late="F-object, W-datetime and W-vstring")


def discover(t, dtype):
    from numpy._core._multiarray_umath import _discover_array_parameters
    from samples import objects

    calls = []
    for o in objects(np, calls):
        t(lambda: _discover_array_parameters(o, dtype))
    t(lambda: calls)
    t(lambda: _discover_array_parameters())
    t(lambda: _discover_array_parameters(1, 2, 3))
    t(lambda: _discover_array_parameters(1, "zz"))
    t(lambda: _discover_array_parameters(1, foo=3))
    t(lambda: _discover_array_parameters(1, dtype=np.dtype("S").__class__))


@pytest.mark.parametrize("dtype", [None, "f8", "S", "M8", "O", "i4,i4"])
def test_discover(dtype):
    same_each(discover, dtype, late="F-object, W-datetime and W-vstring")


def of_scalar(t, char):
    # One element, alone and in a list, to every other dtype.
    values = {"M": 5, "m": 5, "V": b"abc", "S": b"12", "U": "12"}
    dtype = {"M": "M8[D]", "m": "m8[h]", "V": "V3"}.get(char, char)
    value = np.array([values.get(char, 3)]).astype(dtype)[0]
    for to in [*"bhilqBHILQfdFDe?SUVOT", "S6", "U6", "V2", "V9", "M8", "m8", "M8[s]", "m8[m]", "S1",
               "i4,i4", ">i4", ">U5"]:
        t(lambda: np.array(value, to))
        t(lambda: np.array([value], to))
        t(lambda: np.array([value, value], to))

        def store():
            a = np.zeros((), to)
            a[()] = value
            return a

        t(store)


@pytest.mark.parametrize("char", "bhilqBHILQefdFD?SUVMm")
def test_scalars(char):
    same_each(of_scalar, char, late="F-object, W-datetime and W-vstring")


@lines(r"""
np.array([type('B',(bytes,),{})(b'ab')])
np.array(type('B',(bytes,),{})(b'5'))
np.array([type('B',(bytes,),{})(b'12')])
np.array([type('I',(int,),{})(5), type('F',(float,),{})(2)])
np.array([type('I',(int,),{})(5)],'O')[0].__class__.__name__
np.array(type('S',(str,),{})('abc'))
np.array([type('S',(str,),{})('abc')],'S')
np.array([''])
np.array('', dtype='S')
np.array([], dtype='S')
np.array([], dtype='S5')
np.array(5, dtype='S0')
np.array(5, dtype='U0')
np.array(100, dtype='V')
np.array([1,2], dtype='(2,)i4')
np.array(np.array([1,2]), dtype='(2,)i4')
np.array([[1,2],[3,4]], dtype='(2,)i4')
np.array([(1,2),(3,4)], dtype='(2,)i4')
np.array([1, None, [2]], dtype=object)
np.array([[1,2],[3]], dtype=object)
np.array([[1,2],3], dtype=object)
np.array(['abc','def'], dtype='c')
np.array('abc', dtype='c')
np.array([np.arange(2), np.arange(3)], dtype=object)
l=[];; l.append(l);; np.array([l,l,l],dtype=object).shape
l=[];; l.append(l);; np.array([l,[None],l],dtype=object).shape
l=[];; l.append(l);; np.array(l,'f8')
np.array(1,dtype=np.dtype)
np.array([1.5]*1000).sum() == 1500
np.array([1,2,3]*400 + [2.5]).dtype
np.array([1]*20 + [2**63]).dtype
np.array([1]*20 + [2**64]).dtype
np.array([1]*20 + [True])
np.array([True]*20 + [2])
np.array([1.5]*20 + ['x']).dtype
np.array([float('nan'), 1], 'i8')
np.array([float('inf')], 'i4')
np.array(np.array([float('nan')])[0], 'i4').shape
np.array([300], 'i1')
np.array([-1], 'u1')
np.array([-1, 2**64-1], 'u8')
np.array(300, 'i1')
np.array(np.array([300])[0], 'i1')
np.array(['x'], 'i4')
np.array(['5', '7'], 'i4')
np.array('1+2j', 'D')
np.array(['2020-01-01', '2021-02'], 'M8')
np.array(['2020-01-01', 'NaT', ''], 'M8')
np.array(['nonsense'], 'M8')
np.array([b'2020'], 'M8')
np.array([1, 2], 'M8')
np.array([1, '2020'], 'M8[s]')
np.array([None, 'NaT'], 'm8')
np.array([[1, 2], [3, 4]], '(2,)f4')
np.array(range(3), 'S')
a=np.empty(2,'O');; a[0]=[1,2];; a[1]=(3,4);; np.array(a.tolist())
a=np.zeros((2,2));; a[0]=[1,[2,3]]
a=np.zeros((2,2));; a[0]=[1,2,3]
a=np.zeros((2,2));; a[:]=[[1,2]]
a=np.zeros((2,2));; a[:]=[[1],[2]]
a=np.zeros((2,2));; a[:]=[[[1,2],[3,4]]]
a=np.zeros((2,2));; a[:]=np.ones((1,1,2,2))
a=np.zeros((2,2));; a[:]=np.ones((2,1,2,2))
a=np.zeros((2,2),order='F');; a[:]=[[1,2],[3,4]]
a=np.zeros(3,'(2,)i4,i2');; a[:]=[((1,2),3)]*3
a=np.zeros(3,'(2,)i4,i2');; a[0]=(5,3)
a=np.zeros(3,'(2,)i4,i2');; a[0]=(5,3,1)
a=np.zeros(3,'(2,)i4,i2');; a[0]=[(1,2),3]

# late: needs W-datetime
np.array('1970-01-01','M8[D]').astype('S6')

# late: needs F-object
np.array([np.arange(3), np.arange(3)], dtype=object)
np.array([np.arange(4).reshape(2,2), np.arange(2).reshape(2,1)], dtype=object)
""")
def test_details(line, late):
    same_line(line, late)


def texts_without_size(t, dtype):
    if dtype.startswith("np."):
        dtype = eval(dtype)
    t(lambda: np.array("ab", dtype))
    t(lambda: np.array(b"ab", dtype))
    t(lambda: np.array(["ab", "c"], dtype))
    t(lambda: np.array(np.array(["ab", "c"]), dtype))
    t(lambda: np.array(np.array([b"ab", b"c"]), dtype))
    t(lambda: np.array(np.array(["ab", None, 5], "O"), dtype))
    t(lambda: np.array(np.array([], "O"), dtype))
    t(lambda: np.array([], dtype))
    t(lambda: np.array(np.array([1.5, 2]), dtype))
    t(lambda: np.fromiter([], dtype))
    t(lambda: np.fromiter(["a", "b"], dtype))
    t(lambda: np.arange(3, dtype=dtype))
    t(lambda: np.zeros(2, dtype))
    t(lambda: np.empty(0, dtype))


@pytest.mark.parametrize(
    "dtype",
    ["V", "V0", "S", "S0", "U", "U0", "M8", "m8", "a", "c", "b", "V0,i4", "(0,)i4", "T", "O", "f8",
     "np.dtype('S')", "np.dtype('S0')", "np.dtype", "int", "float",
     *(f"np.dtypes.{n}DType" for n in ["Bytes", "Str", "Void", "DateTime64", "TimeDelta64", "String",
                                       "Object", "Int8", "Float64"])],
)
def test_texts_without_size(dtype):
    same_each(texts_without_size, dtype, late="F-object, W-datetime and W-vstring")


def changes_while_read(t):
    # Objects whose conversion changes the lists around them.
    class Shrinks:
        def __init__(self, victim):
            self.victim = victim

        def __array__(self, dtype=None, copy=None):
            self.victim.clear()
            raise AttributeError

    class Float(float):
        pass

    def shrinking(where):
        outer = [1.0] * 100
        outer[where] = Shrinks(outer)
        return np.array(outer)

    t(lambda: shrinking(0))
    t(lambda: shrinking(50))
    t(lambda: shrinking(99))

    class Converts:
        def __init__(self, victim, change):
            self.victim, self.change = victim, change

        def __float__(self):
            self.change(self.victim)
            return 5.0

    for change in (list.clear, lambda l: l.append(1), lambda l: l.pop(), lambda l: l.reverse(),
                   lambda l: l.__setitem__(3, [1, 2])):
        def run():
            l = [1.0] * 8
            l[2] = Converts(l, change)
            return np.array(l, dtype="f8")

        t(run)

        def inner():
            l = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
            l[0][0] = Converts(l, change)
            return np.array(l, dtype="f8")

        t(inner)


def test_lists_that_change():
    same_each(changes_while_read)


def object_arrays_to(t):
    import datetime

    for x in (b"aaa", "aaa", 5, 1.5, None, [1, 2], np.array([b"ab"])[0], np.array(["ab"])[0], True,
              2**70, 1j, np.array([3], "f4")[0], np.array([5], "M8[D]")[0], "2020-01-01",
              np.array(5), datetime.date(2020, 2, 3), datetime.timedelta(1, 2, 3)):
        a = np.empty(1, "O")
        a[0] = x
        for to in ["S", "U", "V", "M8", "m8", "T", "S2", "f4", "i8", "?", "M8[s]"]:
            t(lambda: a.astype(to))
            t(lambda: np.array(a, to))


def test_object_arrays():
    same_each(object_arrays_to, late="F-object")


def rational(t):
    from numpy._core._rational_tests import rational as R

    r = R(1, 2)
    for x in (r, [r], [r, 1], [1, r], [r, 1.5], [r, "a"], [[r], [1]], np.array(r), [np.array(r)],
              [None, r]):
        for k in ({}, dict(dtype=R), dict(dtype="f8"), dict(dtype="O"), dict(dtype=np.dtype(R)),
                  dict(dtype="i4"), dict(dtype="S")):
            t(lambda: str(np.array(x, **k).tolist()))
            t(lambda: str(np.array(x, **k).dtype))
    for x in ([1, 2], ["1/2"], [1.5], np.array([1, 2]), [np.array([3], "i1")[0]]):
        t(lambda: str(np.array(x, R).tolist()))


# late: needs Y-helpers
def test_rational():
    try:
        same_each(rational)
    except NotImplementedError:
        pytest.skip("late: needs Y-helpers")


def test_references():
    """Nothing is lost or kept, on the good paths and on the bad ones."""
    from conftest import np as namespace

    np = namespace()

    class Own:
        pass

    class Bad:
        def __float__(self):
            raise ValueError

    own, bad = Own(), Bad()
    before = sys.getrefcount(own), sys.getrefcount(bad)
    for _ in range(50):
        a = np.array([[own] * 3] * 2)
        more = sys.getrefcount(own) - before[0]
        assert more == 6
        del a
        for args in (([own, [1, 2]],), ([1, own], "f8"), ([bad, own], "f8"), ([[bad], [own]], "f8"),
                     ([own, "a"], "M8"), ([(own, bad)], "O,f8"), ([(own, own)], "O,O,O")):
            with pytest.raises((ValueError, TypeError)):
                np.array(*args)
        del args
        a = np.zeros(3, "O")
        a[:] = [own, bad, own]
        a[:] = [[own]]
        del a
    after = sys.getrefcount(own), sys.getrefcount(bad)
    assert after == before


def subclasses_of_int(t):
    """Their dtype depends on the value, so that no item stands for the others."""

    class Whole(int):
        pass

    for values in ([1, 2**63], [2**63, 1], [1, 2**70], [2**70, 1], [2**63, 2**64 - 1], [-1, 2**63]):
        items = [Whole(value) for value in values]
        t(lambda: np.array(items))
        t(lambda: np.array([items, items]))
        t(lambda: np.array(items, "f8"))
        t(lambda: np.array(items, "i8"))


def test_subclasses_of_int():
    same_each(subclasses_of_int)
