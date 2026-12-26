"""The functions that make arrays: options, layouts and errors (`multiarraymodule.c`)."""

import pytest
from conftest import lines, same_each, same_line

OPTIONS = [
    dict(copy=False), dict(copy=False, dtype="i4"), dict(copy=False, dtype="f8"),
    dict(copy=False, order="F"), dict(copy=False, order="C"), dict(copy=False, order="A"),
    dict(copy=None, order="F"), dict(copy=None, dtype=">i4"), dict(order="A"), dict(order="F"),
    dict(order="K"), dict(subok=True), dict(subok=True, copy=None), dict(ndmin=3),
    dict(ndmin=3, order="F"), dict(ndmin=65), dict(ndmin=-1), dict(ndmin=2**40), dict(ndmin="a"), dict(ndmin=2**70), dict(ndmin=1.5),
    dict(ndmax=1), dict(ndmax=2), dict(ndmax=65), dict(ndmax=-1), dict(ndmin=2, ndmax=1),
    dict(dtype="S"), dict(copy=False, dtype="S"), dict(dtype=None, order=None),
    dict(copy="x"), dict(copy=2), dict(order="X"), dict(order=5), dict(order=b"F"), dict(foo=3),
    dict(dtype="i4", order="F", copy=None, ndmin=3, subok=True),
]


def of_arrays(t, options):
    class Sub(np.ndarray):
        pass

    x = np.arange(12, dtype="i4").reshape(3, 4)
    for a in (x, x.T, x[::2], x[:, ::-1], x.astype(">i4"), x[:1], x[:0], np.array(5), x.view(Sub)):
        t(lambda: np.array(a, **options))
        t(lambda: np.array(a, **options) is a)
        t(lambda: type(np.array(a, **options).base).__name__)


@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_array_of_arrays(options):
    same_each(of_arrays, options)


def as_arrays(t, name, options):
    class Sub(np.ndarray):
        pass

    convert = getattr(np, name)
    x = np.arange(12, dtype="i4").reshape(3, 4)
    x4 = x.astype("i4", order="F")
    for a in (x, x.T, x[::2], x4, np.array(5), 5, [1, 2], [[1, 2], [3, 4]], x.view(Sub), x.astype(">i4")):
        t(lambda: convert(a, **options))
        t(lambda: convert(a, **options) is a)


@pytest.mark.parametrize("name", ["asarray", "asanyarray", "ascontiguousarray", "asfortranarray"])
@pytest.mark.parametrize(
    "options",
    [{}, dict(dtype="i4"), dict(dtype="f8"), dict(dtype=">i4"), dict(dtype="S"), dict(dtype="zz"),
     dict(order="F"), dict(order="C"), dict(order="K"), dict(device="cpu"), dict(device="gpu"),
     dict(device=None), dict(copy=True), dict(copy=False), dict(copy=None), dict(like=2), dict(like=None),
     dict(foo=1)],
    ids=str,
)
def test_as_array(name, options):
    same_each(as_arrays, name, options)


@lines(r"""
np.array()
np.array(1,2,3)
np.array(1,object=2)
np.array(object=2)
np.array(object=2,dtype='f4')
np.asarray()
np.asarray(1,2,3,4,5)
np.asarray(a=1)
np.asarray(1,None,'F')
np.asanyarray(1,None,'F')
np.ascontiguousarray(1,None,'F')
np.ascontiguousarray(a=[1])
np.asfortranarray()
x=np.arange(3);; [np.asarray(x,'q').dtype.char, np.asarray(x,'q').base is x, np.asarray(x,'l') is x]
x=np.arange(3);; [np.array(x,'q').dtype.char, np.array(x,'q',copy=None).dtype.char]
d=np.dtype('i8',metadata={'a':1});; [np.asarray(np.arange(3),d).dtype.metadata, np.array([1,2],d).dtype is d, np.array(np.arange(3),d).dtype.metadata]
d=np.dtype('i8',metadata={'a':1});; [np.zeros(2,d).dtype is d, np.empty(2,d).dtype is d, np.arange(2,dtype=d).dtype is d]
x=np.array([b'abc']);; [np.asarray(x,'S3') is x, np.asarray(x,'S') is x, np.asarray(x,x.dtype) is x]
np.array(np.arange(4).reshape(2,2),dtype='(2,)i4')
np.array([[1,2],[3,4]],dtype='(2,)i4',order='C')
np.array(5,dtype='(2,)i4',order='F')
x=np.array([(1,2)],'i,i')[0];; [np.asarray(x).base is x, np.asarray(x)]
x=np.zeros(2,'i,i');; np.asarray(x[1])['f1'][...]=5;; x
x=np.zeros(2,'i,i');; x.flags.writeable=False;; np.asarray(x[1])
x=np.array([(1,2)],'i,i')[0];; np.array(x,copy=False)
x=np.array([(1,2)],'i,i')[0];; np.asarray(x,'i4,i4')
np.array(np.array([b'abc'],'V3')[0])
np.zeros()
np.zeros(3,foo=1)
np.zeros(3,like=5)
np.empty(3,like=5)
np.arange(3,like=5)
np.array(3,like=5)
np.array(3,like=np.arange(2))
np.array([1,2,3],copy=np._CopyMode.IF_NEEDED) if hasattr(np,'_CopyMode') else 1
np.copyto(1,2)
x=np.zeros(3);; np.copyto(x,[1,2,3]);; x
x=np.zeros(3);; np.copyto(x,5,where=[True,False,True]);; x
x=np.zeros(3);; np.copyto(x,5,where=[1,0,1]);; x
x=np.zeros(3,'i4');; np.copyto(x,5.5)
x=np.zeros(3,'i4');; np.copyto(x,5.5,casting='unsafe');; x
x=np.zeros(3,'i4');; np.copyto(x,[1.5]);; x
x=np.zeros(3,'i4');; np.copyto(x,5,casting='what')
x=np.zeros(3,'i4');; np.copyto(x,[1,2]);; x
x=np.zeros(3,'O');; np.copyto(x,None);; x
x=np.zeros(3,'i1');; np.copyto(x,300);; x
x=np.zeros((2,3));; np.copyto(x,[1,2,3],where=[[True],[False]]);; x
""")
def test_details(line, late):
    same_line(line, late)


def filled(t, args, kwargs):
    shapes = {"array": np.array([2, 3]), "array0": np.array(3), "scalar": np.array([3], "i2")[0]}
    args = tuple(shapes.get(a, a) if isinstance(a, str) else a for a in args)
    t(lambda: np.zeros(*args, **kwargs))
    # The elements of `empty` are not defined.
    t(lambda: (lambda x: (x.shape, x.strides, x.dtype, x.flags.f_contiguous))(np.empty(*args, **kwargs)))


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((3,), {}), ((3, "i4"), {}), (((2, 3), "i4", "F"), {}), (((2, 3), "i4", "A"), {}),
        (((2, 3), "i4", "K"), {}), (((2, 3), None, None), {}), ((-1,), {}), (("a",), {}),
        (((2.5,),), {}), ((2.5,), {}), ((None,), {}), (((),), {}), (([2, 3],), {}),
        (((2**62, 8),), {}), (((2**40, 2**40),), {}), (((1,) * 65,), {}), (((1,) * 64,), {}),
        (("array",), {}), (("array0",), {}), (("scalar",), {}), ((3, "S"), {}), ((3, "U"), {}),
        ((3, "(2,)i4"), {}), (((0, 3),), {}), ((True,), {}), ((2**70,), {}), (((2, -3),), {}),
        ((2,), dict(dtype="O")), ((2,), dict(dtype="O,(2,)O")), ((2,), dict(dtype="T")),
        ((2,), dict(device="cpu")), ((2,), dict(device="x")), ((2,), dict(order="F", dtype="M8[s]")),
        ((), dict(shape=2)), (((2, 0, 2**62, 2**62),), {}), ((range(3),), {}), ((2, "V"), {}),
    ],
    ids=repr,
)
def test_filled(args, kwargs):
    same_each(filled, args, kwargs)


def arange(t, args, kwargs):
    t(lambda: np.arange(*args, **kwargs))


INF, NAN = float("inf"), float("nan")


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((5,), {}), ((1, 5), {}), ((1, 5, 2), {}), ((5.5,), {}), ((1, 2, 0.3), {}), ((), {}),
        ((), dict(stop=3)), ((), dict(start=3)), ((), dict(step=3)), ((1,), dict(step=3)),
        ((None, 5), {}), ((5, None), {}), ((5, None, 2), {}), ((None,), {}), ((1, 5, 0), {}),
        ((5, 1), {}), ((5, 1, -1), {}), ((3,), dict(dtype="f4")), ((3,), dict(dtype="S")),
        ((3,), dict(dtype="O")), ((3,), dict(dtype="?")), ((2,), dict(dtype="?")), ((1j,), {}),
        ((3 + 3j,), {}), ((2**65,), {}), ((2**62,), {}), (("a",), {}), (((1,), (2,)), {}),
        ((3,), dict(dtype=None)), ((3,), dict(device="cpu")), ((3,), dict(device="x")), ((NAN,), {}),
        ((INF,), {}), ((3,), dict(dtype=">i2")), ((3,), dict(dtype="i4,i4")),
        ((3,), dict(dtype="e")), ((2**70, 2**70 + 3), {}), (("a", "b"), {}), ((None, None), {}),
        ((1, 2, None), {}), ((1, 2, "a"), {}), (([1],), {}), ((True,), {}), ((1, 5, 2, "f4"), {}),
        ((1, 5, 2, "f4", 6), {}), ((5,), dict(start=1)), ((3,), dict(dtype="U")), ((0.1, 1, 0.1), {}),
        ((2,), dict(dtype="M8[s]")), ((3,), dict(dtype="m8[s]")), ((127,), dict(dtype="i1")),
        ((300,), dict(dtype="i1")),
    ],
    ids=repr,
)
def test_arange(args, kwargs):
    same_each(arange, args, kwargs)


def arange_of_objects(t):
    import datetime
    from decimal import Decimal
    from fractions import Fraction

    class Fl(float):
        pass

    day = np.array(["2020-01-01", "2020-01-05"], "M8")
    for args in ((Decimal(1), Decimal(3)), (Fraction(1, 2), 5), (Fraction(1, 2), Fraction(5), Fraction(1, 3)),
                 (Decimal(3),), (np.array(1, object), 4), (object(),), (Fl(3),), (np.array(3),),
                 (np.array([3]),), (np.array([3, 4]),), (np.array([3], "i1")[0],),
                 (np.array([1.5], "f4")[0], 4), (day[0], day[1]), (day[0], 3),
                 (day[0], day[1], np.array([12], "m8[h]")[0]), (day[1] - day[0],), (day[0],),
                 (datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)), ("2020-01-01", "2020-01-04"), (np.array(["3"])[0],), (np.array("3"),),
                 (np.array(b"a"), 3), (day[0], day[1], 1), (1, 3, day[1] - day[0])):
        for kwargs in ({}, dict(dtype="f8"), dict(dtype=">i4"), dict(dtype="D"), dict(dtype="M8[D]")):
            t(lambda: np.arange(*args, **kwargs))


def test_arange_of_objects():
    same_each(arange_of_objects, late="W-datetime")


def test_subarrays_in_fortran_order():
    """NumPy leaves these partly undefined."""
    from conftest import np as namespace

    np = namespace()
    rows = [[1, 2], [3, 4]]
    want = [[[1, 1], [2, 2]], [[3, 3], [4, 4]]]
    for x in (rows, np.array(rows), np.array(rows, order="F")):
        a = np.array(x, dtype="(2,)i4", order="F")
        assert a.tolist() == want and a.flags.f_contiguous
    a = np.array([[(1, 2), (2, 3)], [(3, 4), (4, 5)]], dtype="(2,)i4", order="F")
    assert a.tolist() == [[[1, 2], [2, 3]], [[3, 4], [4, 5]]]


def test_arange_that_is_too_long():
    """In C this length is an overflow, which gives an empty array."""
    from conftest import np as namespace

    with pytest.raises(ValueError, match="too big"):
        namespace().arange(2**63)


def arange_of_times(t):
    import datetime

    day, hour = np.array(["2020-01-01", "2020-01-05"], "M8"), np.array([12], "m8[h]")[0]
    dates = (None, 3, "2020-01-01", "2020-01-04T12", "NaT", "nonsense", datetime.date(2020, 1, 3),
             datetime.datetime(2020, 1, 2, 5), datetime.timedelta(1), day[0], day[1], hour, day[1] - day[0], 1.5,
             np.array([4], "i2")[0], np.array("2020-02", "M8[M]"), np.array(2, "m8[Y]"), True)
    for dtype in (None, "M8", "M8[D]", "M8[h]", "m8", "m8[h]", "m8[M]"):
        for start in dates:
            if start is not None and not (dtype is None and isinstance(start, (str, float))):
                t(lambda: np.arange(start, dtype=dtype))
            for stop in dates:
                t(lambda: np.arange(start, stop, dtype=dtype))
    for step in (None, 1, 2, -1, 0, hour, -hour, day[0], datetime.timedelta(0, 3600), "3", "NaT", 1.5):
        for start, stop in ((day[0], day[1]), (day[1], day[0]), (day[0], 3), (hour, 5 * hour), (day[0], None)):
            for dtype in (None, "M8[h]", "m8[m]"):
                t(lambda: np.arange(start, stop, step, dtype))


def test_arange_of_times():
    same_each(arange_of_times, late="W-datetime")


def test_arange_of_swapped_times():
    """NumPy forgets to swap the values."""
    from conftest import np as namespace

    np = namespace()
    try:
        a = np.arange(1, 4, dtype=">m8[s]")
    except TypeError as error:
        if "Cannot cast" in str(error):
            pytest.xfail("late: needs W-datetime")
        raise
    assert a.dtype.str == ">m8[s]" and a.astype("i8").tolist() == [1, 2, 3]


def numbers_with_fields(t):
    d = np.dtype(("i4", [("a", "<i2"), ("b", "<i2")]))
    x = np.arange(3, dtype="i4").view(d)
    t(lambda: x)
    t(lambda: np.array([1, 2], d))
    t(lambda: np.array([(1, 2)], d))
    t(lambda: np.array([[1, 2]], d)["a"])
    t(lambda: np.array(x))
    t(lambda: np.array([x[0], 3], d))
    t(lambda: np.promote_types(d, d))
    t(lambda: x + 1)
    t(lambda: x == x)
    t(lambda: x.astype("f8"))


def test_numbers_with_fields():
    same_each(numbers_with_fields)


def unpickled(t):
    import pickle

    for dtype in ("i4,S3", "i4", "V5", [("a", ">f8", (2,)), ("b", "M8[s]")], "i2,O"):
        x = np.zeros(2, dtype)[0]
        y = pickle.loads(pickle.dumps(x))
        t(lambda: y)
        t(lambda: (y.base is None, y.flags.owndata, y.flags.writeable, type(y).__name__))
        t(lambda: (np.asarray(y).base is y, np.asarray(y).flags.owndata))
        t(lambda: np.array([y, y]))
        t(lambda: np.array(y, "V2"))
        a = np.zeros(2, dtype)
        a[1] = y
        t(lambda: a)


def test_unpickled():
    same_each(unpickled, late="W-datetime")


def full_of_none(t):
    none = np.array(None).tobytes()
    for dtype in ("O", "O,O", "O,(3,)O", "(2,3)O", [("a", "i4"), ("b", [("c", "O", 2)])]):
        for make in (np.empty, np.ndarray, lambda s, d: np.empty(s, d, order="F")):
            t(lambda: make((2, 3), dtype).tobytes().count(none))
            t(lambda: make((2, 3), dtype))


def test_empty_is_full_of_none():
    same_each(full_of_none)


def arange_like_python(t):
    """Everything but plain numbers is subtracted, divided and added by Python."""

    class Three:
        def __init__(self):
            self.calls = []

        def __array__(self, dtype=None, copy=None):
            self.calls.append((dtype, copy))
            return np.array(3)

        def __index__(self):
            return 3

        def __add__(self, other):
            return 1

        def __sub__(self, other):
            return 3

        __radd__, __rsub__ = __add__, __sub__

    class Items(list):
        def __sub__(self, other):
            return 3

    class Whole(int):
        pass

    three = Three()
    t(lambda: np.arange(three))
    t(lambda: three.calls)
    t(lambda: np.arange(Items()))
    t(lambda: np.arange(Items([1.5, 2.5])))
    t(lambda: np.arange(np.array([(1,)], "i4,")[0]))
    yes, no = np.bool_(True), np.bool_(False)
    for args in ((yes,), (yes, yes), (no, yes), (0, 3, yes), (True, 3, no), (0, yes), (1.5, no, -1)):
        t(lambda: np.arange(*args))
        t(lambda: np.arange(*args, dtype="f4"))
        t(lambda: np.arange(*(np.array(arg) for arg in args)))
    for dtype in (None, object, "f4"):
        for args in ((1, 3, np.float32(0.3)), (np.float32(1.5), 3), (np.uint8(3),), (np.int64(1), 4), (0.5, 3)):
            t(lambda: np.arange(*args, dtype=dtype))
            t(lambda: [type(item).__name__ for item in np.arange(*args, dtype=dtype).tolist()])
    # The second element is part of finding the length, with all its errors.
    for step in (300, 2**40):
        t(lambda: np.arange(np.int8(3), np.int8(100), step, dtype="f4"))
        t(lambda: np.arange(np.int8(3), Whole(4), step))
    for args in ((-3, 0.1, np.array([1, 2])), (np.array([1, 2]),), (np.array([3]),), (0, np.array([3]), np.array([1]))):
        t(lambda: np.arange(*args))


def test_arange_like_python():
    same_each(arange_like_python, late="F-object")


def too_many_dimensions(t):
    for ndim in (62, 63, 64):
        dtype = np.dtype(("i4", (1,) * ndim))
        t(lambda: np.frombuffer(b"abcd", dtype))
        t(lambda: np.fromiter([], dtype))
        t(lambda: np.array(memoryview(bytes(4)).cast("i"), dtype).ndim)


def test_too_many_dimensions():
    same_each(too_many_dimensions)


def two_wrong_arguments(t):
    """The first argument that is wrong gives the error, in the order of the parameters."""
    import itertools

    wrong = {"dtype": (3, "zz"), "device": ("gpu", 3), "order": ("x",), "copy": ("x",), "like": (3,)}
    functions = {
        np.array: ((1,), "dtype copy order like"),
        np.asarray: ((1,), "dtype order device copy like"),
        np.asanyarray: ((1,), "dtype order device copy like"),
        np.zeros: (("a",), "dtype order device like"),
        np.empty: ((-1,), "dtype order device like"),
        np.arange: ((3,), "dtype device like"),
        np.fromiter: ((3,), "dtype like"),
        np.frombuffer: ((3,), "dtype like"),
        np.fromstring: ((3,), "dtype like"),
    }
    for function, (args, names) in functions.items():
        for one, two in itertools.combinations(names.split(), 2):
            for first, second in itertools.product(wrong[one], wrong[two]):
                t(lambda: function(*args, **{one: first, two: second}))
                t(lambda: function(*args, **{two: second, one: first}))


def test_two_wrong_arguments():
    same_each(two_wrong_arguments)


def scalars_of_objects(t):
    """The types of numbers convert objects like `np.array`, and ask them once."""

    class Offers:
        def __init__(self, value):
            self.value, self.calls = value, 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            return np.array(self.value)

    class Float(float):
        pass

    class Index:
        def __index__(self):
            return 7

    for kind in (np.float64, np.float32, np.int64, np.uint8, np.bool_, np.complex128):
        for value in (3, [1, 2]):
            offers = Offers(value)
            t(lambda: kind(offers))
            t(lambda: offers.calls)
        for value in (Float(2.5), Index(), "12", b"12", "x", None, [], [[1]], {}, 2**70, memoryview(b"ab")):
            t(lambda: kind(value))


def test_scalars_of_objects():
    same_each(scalars_of_objects)
