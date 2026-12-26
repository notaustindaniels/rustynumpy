"""Python objects to elements of all dtypes and back: `a[()] = value`, `a.item()`."""

import datetime
import gc
import sys
from decimal import Decimal
from fractions import Fraction

import pytest
from conftest import lines, np, same, same_line

TEXTS = [
    "", "abc", "abcdef", "a\x00b", "a\x00\x00", "\x00", "äö", "\U0001f600x", "12", " 7 ", "1.5e3",
    b"", b"abc", b"abcdef", b"a\x00b", b"a\x00", b"\xff\xfe", b"12",
]
NUMBERS = [0, 1, -1, 300, 2**31, 2**63, 2**64, 10**30, True, False, 1.5, -0.0, 1e300, float("inf"), float("nan"), 1e-7, 123456789.123456789,
           2 + 3j, 1j, complex("nan"), None]
OTHERS = [[], [1], [1, 2], (), (1,), (1, 2), ("ab", 3), {}, {"a": 1}, bytearray(b"ab"), Decimal("1.25"), Fraction(1, 3), range(2), int, Ellipsis]
DATES = [
    datetime.date(2020, 2, 29), datetime.datetime(2020, 2, 29, 12, 30, 15, 123456), datetime.datetime(1, 1, 1), datetime.datetime(9999, 12, 31, 23, 59, 59),
    datetime.timedelta(0), datetime.timedelta(3, 5, 7), datetime.timedelta(-3, 5, 7), datetime.timedelta.max, datetime.timedelta.min,
    datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc),
    datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=-5, minutes=-30))),
    "2020-02-29", "2020-02", "2020", "2020-02-29T12:30", "2020-02-29T12:30:15.123456789", "NaT", "nat", "", "today?", "2020-13-01", "20200229",
    b"2020-02-29", b"NaT", "2020-01-01T00:00Z", 0, 5, -5, 2**40, 2**63 - 1, -(2**63), 2**63, 1.5, None, True, "5", b"5", "x",
]


def store(dtype, value):
    a = np.zeros((), dtype)
    a[()] = value
    return a.tobytes()


def store_all(dtype, values):
    found = []
    for value in values:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                a = np.zeros((), dtype)
                a[()] = value
                got = a.tobytes()
            except Exception as e:
                got = type(e).__name__, str(e), type(e.__cause__).__name__
        found.append((repr(value), got, [(w.category.__name__, str(w.message)) for w in caught]))
    return found


STRINGS = ["S1", "S3", "S8", "U1", "U3", ">U8", "V1", "V4", "S0", "U0", "V0"]


@pytest.mark.parametrize("dtype", STRINGS)
@pytest.mark.parametrize("values", [TEXTS, NUMBERS, OTHERS, DATES], ids=["texts", "numbers", "others", "dates"])
def test_strings(dtype, values):
    same(store_all, dtype, values)


@pytest.mark.parametrize("dtype", ["i4", "?", ">f8", "D", "O"])
@pytest.mark.parametrize("values", [TEXTS, OTHERS, DATES], ids=["texts", "others", "dates"])
def test_numbers(dtype, values):
    if dtype != "O":
        same(store_all, dtype, values)


DATETIMES = [f"{kind}[{unit}]" for kind in ("M8", "m8") for unit in ("Y", "M", "W", "D", "h", "3m", "s", "ms", ">us", "ns", "as")] + ["M8", "m8", ">M8[s]"]
DATETIMES = [f">{d.replace('>', '')}" if ">" in d else d for d in DATETIMES]


@pytest.mark.parametrize("dtype", DATETIMES)
def test_datetimes(dtype):
    same(store_all, dtype, DATES)


STRUCTS = [
    ("i4,f8", [(1, 2.5), (1,), (1, 2, 3), 5, [1, 2], "ab", None, (None, 1), ("x", 1), (1, "2"), b"12345678", ()]),
    ([("a", "i4")], [(1,), 1, "3", [1], (1, 2), None, b"abcd", 2.5]),
    ([], [(), 1, (1,), None]),
    ([("a", "S3"), ("b", "U2")], [("abcd", "x"), (b"a", 1), (1, 2)]),
    ([("a", [("b", "i2"), ("c", "f4")]), ("d", "M8[D]")], [((1, 2), "2020-01-01"), ((1,), 0), (1, None), (1, 2, 3)]),
    ([("a", "i4", (2,))], [([1, 2],), ([1],), (1,), ([1, 2, 3],), 7, ((1, 2),)]),
    ([("a", "i4", (2, 2))], [([[1, 2], [3, 4]],), ([1, 2],), (1,), ([1, 2, 3],)]),
    ({"names": ["a", "b"], "formats": ["i4", ">f4"], "offsets": [8, 1], "itemsize": 16}, [(1, 2), (1,), 1]),
]


@pytest.mark.parametrize("dtype, values", STRUCTS, ids=lambda x: str(x)[:40])
def test_structured(dtype, values):
    same(store_all, dtype, values)


def load_all(dtype, datas):
    found = []
    for data in datas:
        a = np.ndarray((), dtype, data)
        try:
            found.append(a.item())
        except Exception as e:
            found.append((type(e).__name__, str(e)))
    return found


@pytest.mark.parametrize("dtype", ["S1", "S4", "U1", "U2", ">U2", "V4", "i4,f8", [("a", "S2"), ("b", ">i2")], [("a", "i2", (2,))],
                                   [("a", "i2", (2, 2))], [("a", [("b", "i2"), ("c", "?")]), ("d", "u1")], [("a", "M8[D]")], [], "V0", "S0", "U0"], ids=str)
def test_load(dtype):
    datas = [bytes(16), b"abcdefghijklmnop", b"a\0\0\0b\0\0\0c\0\0\0d\0\0\0", b"a\0b\0\0\0\0c" * 2, b"\0" * 7 + b"\1" + b"\0\1" * 4, b"\0\0\0a" * 4]
    same(load_all, dtype, datas)


INTEGERS = [0, 1, -1, 18321, -719162, -719163, 2932896, 2932897, 10**9, -(10**9), 10**12, -(10**12), 1600000000123456789, 10**15, 2**62, 2**63 - 1, -(2**63), -(2**63) + 1]


@pytest.mark.parametrize("dtype", DATETIMES)
def test_load_datetimes(dtype):
    order = "big" if dtype[0] == ">" else "little"
    same(load_all, dtype, [n.to_bytes(8, order, signed=True) for n in INTEGERS])


def assign_around_holes(statement):
    """Bytes that a dtype leaves out belong to somebody else. (The padding of `align=True` does not,
    and NumPy fills it with anything.)"""
    whole = [("x", "i2"), ("y", "i2"), ("z", "i2")]
    ends = {"names": ["x", "z"], "formats": ["i2", "i2"], "offsets": [0, 4], "itemsize": 6}
    found = []
    for base, dtype in [(whole, ends), ([("n", whole)], [("n", ends)]), (whole, [("n", (ends, (1,)))]),
                        ("V6", {"names": ["x"], "formats": ["S2"], "offsets": [2], "itemsize": 6})]:
        a, b = np.zeros(4, base), np.zeros(4, base)
        a.view("i1")[:] = 1
        b.view("i1")[:] = 2
        exec(statement, {"a": a.view(dtype), "b": b.view(dtype)})
        found.append(a.view("i1").tolist())
    return found


@pytest.mark.parametrize("statement", ["a[...] = b", "a[::-1] = b", "a[0] = b[1]", "a[0] = b[1:2]", "a[...] = b[1]", "a.fill(b[0])", "a[1:] = b[:-1]", "a[::2] = b[:2].copy()",
                                       "a[...] = b.astype(b.dtype)", "a[1:] = a[:-1]", "a[...] = b[0].item()"])
def test_holes_are_kept(statement):
    assert same(assign_around_holes, statement)[0] == "value"


def nested_subarrays(values):
    def plain(x):
        if hasattr(x, "tolist"):
            return x.shape, x.dtype.str, x.tolist()
        return [plain(y) for y in x] if isinstance(x, (list, tuple)) else x

    d = np.dtype((("i2", (2,)), (3,)))
    fields = np.dtype([("a", d), ("b", "S1")])
    a = np.zeros(2, fields)
    parts = [a["a"], np.zeros((), "V12").view(d), np.zeros(2, "V20").getfield(d, 2), np.ndarray((2,), d, bytearray(99), 1, (20,)), np.ndarray((2,), d), np.zeros(2, d, order="F")]
    found = [(x.shape, x.dtype, x.strides) for x in parts]
    for value in values:
        for make in (lambda: a.__setitem__(1, value) or a, lambda: np.array([value], fields)):
            try:
                made = make()
                found.append((made.tobytes(), plain(made.tolist()), plain(made[-1].item())))
            except Exception as e:
                found.append((type(e).__name__, str(e)))
    return found


def test_nested_subarrays():
    grid = [[1, 2], [3, 4], [5, 6]]
    found = same(nested_subarrays, [3, (3, 4), ([1, 2], 0), (grid, 0), ([[1], [3], [5]], 0), ([[1, 2]], 0), ([1, 2, 3], 0), ([[1, 2], [3]], 0), ([], 0), ("12", 0)])
    assert found[0] == "value"


def many_dimensions(count):
    d = np.dtype((("i1", (1,) * count), (1,) * 32))
    one = np.zeros((), [("a", d)])
    found = []
    for make in [lambda: np.zeros((), d), lambda: np.ndarray((), d, bytearray(9)), lambda: np.ndarray((1,), d, bytearray(9), 0, (1,)), lambda: np.zeros((), "i1").view(d),
                 lambda: one["a"], lambda: np.zeros(1, one.dtype)["a"], lambda: one.item()[0], lambda: one.tolist()[0], lambda: np.array([([5],)], one.dtype)["a"][0]]:
        try:
            found.append(make().shape)
        except SystemError as e:  # NumPy hides the error in another one
            found.append(str(e.__cause__))
        except ValueError as e:
            found.append(str(e))
    return found


@pytest.mark.parametrize("count", [31, 32, 33])
def test_many_dimensions(count):
    assert same(many_dimensions, count)[0] == "value"


def huge_and_empty(shape):
    """The strides of these arrays do not fit into an integer."""
    d = np.dtype(("i1", shape))
    one, of_objects = np.zeros(1, [("a", d)]), np.dtype(("O", shape))

    def attempt(what):
        try:
            result = what()
            return getattr(result, "shape", None) or result
        except ValueError as e:
            return str(e)
        except SystemError as e:  # NumPy hides the error in another one
            return str(e.__cause__)

    def store(value):
        one[0] = value
        return one.dtype.itemsize

    return [attempt(what) for what in [
        lambda: d.newbyteorder().itemsize, lambda: np.zeros((), d), lambda: np.zeros(3, "V0").view(d), lambda: one["a"], lambda: one.tolist()[0][0].shape,
        lambda: one[0].item()[0].shape, lambda: store(([],)), lambda: one.astype([("a", d)]), lambda: one.astype([("a", ("i2", shape))]),
        lambda: one.astype([("a", ("i2", (2,)))]).tolist()[0][0].tolist(), lambda: np.zeros(2, [("a", of_objects), ("b", "O")]).copy(), lambda: np.promote_types(d, d).itemsize]]


@pytest.mark.parametrize("shape", [(0, 2**31 - 1, 65537, 65536, 3), (65536, 65537, 0, 2**31 - 1), (3, 0, 2**31 - 1, 2**31 - 1), (2**31 - 1, 0, 2**31 - 1, 2**31 - 1, 2**31 - 1)], ids=str)
def test_huge_and_empty(shape):
    kind, found = same(huge_and_empty, shape)[:2]
    assert kind == "value" and "overflow" not in str(found)


@lines(r"""
a = np.zeros((), 'U3');; a[()] = np.array('xyz');; a
a = np.zeros((), 'S3');; a[()] = np.array(b'xyzw');; a
a = np.zeros((), 'S3');; a[()] = np.array(12);; a
a = np.zeros((), 'S3');; a[()] = np.array(1.5);; a
a = np.zeros((), 'i4');; a[()] = np.array('12');; a
a = np.zeros((), 'i4,f8');; a[()] = np.array((1, 2.0), 'i4,f8');; a
a = np.zeros((), 'i4,f8');; a[()] = np.array((1, 2.0), 'i2,f4');; a
a = np.zeros(2, 'i4,f8');; a[0] = (1, 2);; a[1] = a[0];; a
a = np.zeros(2, 'S3');; a[0] = 'x';; a[1:] = 'long text';; a
a = np.zeros(2, 'S3');; a.fill('abcde');; a
a = np.zeros(2, 'U3');; a.fill(b'abcde');; a
a = np.zeros(2, 'V3');; a.fill(b'abcde');; a
a = np.zeros(2, 'V3');; a.fill(b'a');; a
a = np.zeros(2, 'i4,i4');; a.fill((1, 2));; a
a = np.zeros(2, 'i4,i4');; a.fill(3);; a
a = np.zeros(2, 'S3');; a[0] = 'ä'
a = np.zeros(2, 'S3');; a[0] = ['ab']
a = np.zeros(2, 'S3');; a[0] = memoryview(b'ab')
a = np.zeros(2, 'V3');; a[0] = memoryview(b'ab');; a
a = np.zeros(2, 'V3');; a[0] = bytearray(b'abcd');; a
a = np.zeros(2, 'V3');; a[0] = 'ab'
class A:\n        def __str__(self): raise KeyError('x');; a = np.zeros((), 'S3');; a[()] = A()
class A:\n        def __str__(self): return 'q';; a = np.zeros((), 'S3');; a[()] = A();; a
class A(str):\n        def __str__(self): return 'q';; a = np.zeros((), 'S3');; a[()] = A('abc');; a
class A(bytes):\n        def __str__(self): return 'q';; a = np.zeros((), 'U3');; a[()] = A(b'abc');; a
class A:\n        def __len__(self): return 0\n        def __getitem__(self, i): raise IndexError;; a = np.zeros((), 'S9');; a[()] = A();; a
np.array([b'ab', b'c'], 'S3').tolist(), np.array(['ab', 'c'], 'U3').tolist()
np.array([(1, 2.5), (3, 4.5)], 'i4,f8').tolist()
np.array([(1, [1, 2])], [('a', 'i4'), ('b', 'f8', (2,))]).tolist()
a = np.array([(1, [1, 2])], [('a', 'i4'), ('b', 'f8', (2,))]);; b = a.tolist()[0][1];; b[0] = 7;; a, b.base is a
a = np.array([(1, [1, 2])], [('a', 'i4'), ('b', 'f8', (2,))]);; b = a.item()[1];; b[0] = 7;; a, b.base is a
np.array([(1, (2, 3))], [('a', 'i4'), ('b', [('c', 'i1'), ('d', 'i2')])]).tolist()
np.array(b'\1\2\3', 'V3').tolist()

np.array([(1, 2.5), (3, 4.5)], 'i4,f8')
np.array([1, 2], 'm8[s]').tolist()

# late: needs Y4
np.array(['2020-01-01', 'NaT'], 'M8[D]')
import datetime;; np.array([datetime.date(2020, 1, 1)], 'M8[D]').tolist()

a = np.zeros(2, 'T');; a[0] = 'text' * 9;; a.tolist()
a = np.zeros(2, np.dtypes.StringDType(na_object=None));; a[0] = None;; a.tolist()
a = np.zeros(2, np.dtypes.StringDType(na_object='x'));; a[0] = 'x';; a[1] = 'y';; a.tolist()
a = np.zeros(2, 'T');; a[0] = 5;; a.tolist()
a = np.zeros(2, 'T');; a[0] = None;; a.tolist()
a = np.zeros(2, 'T');; a[0] = b'ab';; a.tolist()
a = np.zeros(2, 'T');; a[0] = b'\xff'
a = np.zeros(2, 'T');; a[0] = '\ud800'
a = np.zeros(2, np.dtypes.StringDType(coerce=False));; a[0] = 5
a = np.zeros(2, np.dtypes.StringDType(coerce=False));; a[0] = b'5'
a = np.zeros(2, 'T');; a[0] = 'a\0b';; a.tolist()
class A(str): pass;; a = np.zeros(2, 'T');; a[0] = A('x');; a.tolist(), type(a.tolist()[0]).__name__
class A:\n        def __str__(self): raise KeyError('x');; a = np.zeros((), 'T');; a[()] = A()
""")
def test_lines(line, late):
    same_line(line, late)


def store_long(char, value):
    a = np.zeros((), char)
    a[()] = value
    return a.astype("d" if char == "g" else "D").tobytes()


@pytest.mark.parametrize("value", [1.5, "2.5", b"-3", 2**70, float("inf"), True, "1e5", "1e5 ", " 1e5", "x", "", b"", b"1x", None, [], [1], "1+2j", 2 + 1j], ids=repr)
@pytest.mark.parametrize("char", "gG")
def test_long_double(char, value):
    same(store_long, char, value)


@pytest.mark.parametrize("dtype, value", [
    ("S3", "abc"), ("U3", b"ab"), ("V3", b"abc"), ("i4,S3", (1, "a")), ("M8[s]", datetime.datetime(2020, 1, 1)),
    ("m8[s]", datetime.timedelta(1)), ("M8[s]", "2020-01-01"), ([("a", "O"), ("b", "i4")], (sys, 3)),
])
def test_memory(dtype, value):
    m = np()
    a = m.zeros((), dtype)

    def work():
        a[()] = value
        a.item()

    for _ in range(50):
        work()
    gc.collect()
    before = sys.getrefcount(value), sys.getrefcount(sys), sys.getallocatedblocks()
    for _ in range(3000):
        work()
    gc.collect()
    assert (sys.getrefcount(value), sys.getrefcount(sys)) == before[:2]
    assert sys.getallocatedblocks() - before[2] < 300
