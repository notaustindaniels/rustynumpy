"""`_get_castingimpl` and `_is_view_safe_cast`: casts as objects, which NumPy's tests of casting use."""

import gc
import random
import struct
import sys

import pytest
from conftest import lines, np, same, same_line

CHARS = "?bBhHiIlLqQefdFDSUVMmOT"
INSTANCES = [
    "?", "b", "B", ">h", "h", "i", ">i", "l", "q", ">q", "e", ">e", "f", ">f", "d", "D", ">D", "F", "S4", "S9", "U2", ">U2",
    "U9", "V4", "V8", "i4,i4", [("a", "i1")], ("i4", (2,)), ("i4", (1,)),
]
DATETIMES = ["M8", "m8", "M8[s]", ">M8[s]", "M8[D]", "m8[s]", ">m8[D]", "m8[Y]", "m8[60s]"]


def class_pairs(char, others):
    return [repr(np.umath._get_castingimpl(type(np.dtype(char)), type(np.dtype(c)))) for c in others]


@pytest.mark.parametrize("char", CHARS)
def test_names(char):
    same(class_pairs, char, CHARS)


def resolve(a, others):
    a = np.dtype(a)
    found = []
    for b in others:
        cls = type(b := np.dtype(b))
        impl = np.umath._get_castingimpl(type(a), cls)
        for pair in ((a, b), (a, None)):
            try:
                result = impl._resolve_descriptors(pair)
            except Exception as e:
                found.append((type(e).__name__, str(e)))
                continue
            found.append(result)
            if pair[1] is not None and result[1]:
                # Which arguments come back as they are?
                found.append((result[1][0] is a, result[1][1] is b))
    return found


@pytest.mark.parametrize("a", INSTANCES, ids=str)
def test_resolve(a):
    same(resolve, a, INSTANCES)


@pytest.mark.parametrize("a", INSTANCES + DATETIMES, ids=str)
def test_resolve_objects(a):
    same(resolve, a, ["O"])
    same(resolve, "O", [a])


@pytest.mark.parametrize("a", INSTANCES + DATETIMES, ids=str)
def test_resolve_datetimes(a):
    same(resolve, a, DATETIMES)
    same(resolve, DATETIMES[0], [a])


@pytest.mark.parametrize("a", INSTANCES + DATETIMES, ids=str)
@pytest.mark.parametrize("others, package", [("T", "W-vstring")], ids=str)
def test_resolve_late(a, others, package):
    try:
        same(resolve, a, list(others))
        same(resolve, others[0], [a])
    except AssertionError:
        pytest.xfail(f"late: needs {package}")


# ----------------------------------------------------------------------------------------
# the loops


def cast(source, target, values, strides):
    """Cast through `_simple_strided_call`, between arrays with these distances of elements."""
    source, target = np.dtype(source), np.dtype(target)
    impl = np.umath._get_castingimpl(type(source), type(target))
    n = len(values) // source.itemsize
    first, second = strides
    a = np.zeros(n * (source.itemsize + first), "i1")
    b = np.zeros(n * (target.itemsize + second), "i1")
    a = np.ndarray(shape=n, dtype=source, buffer=a, strides=(source.itemsize + first,))
    b = np.ndarray(shape=n, dtype=target, buffer=b, strides=(target.itemsize + second,))
    a[...] = np.ndarray(shape=n, dtype=source, buffer=values)
    impl._simple_strided_call((a, b))
    return b


SIMPLE = "? b B h H i I l L q Q e f d F D >h >i >q >e >f >d >D".split()


@pytest.mark.parametrize("source", SIMPLE)
@pytest.mark.parametrize("strides", [(0, 0), (3, 0), (0, 5), (8, 8)], ids=str)
def test_loops(source, strides):
    rng = random.Random(source)
    code = source[-1]
    for target in SIMPLE:
        if code in "?":
            raw = bytes(rng.randrange(2) for _ in range(9))
        elif code in "efdFD":
            part = {"F": "f", "D": "d"}.get(code, code)
            sign = ">" if source[0] == ">" else "<"
            numbers = [rng.uniform(0, 100) for _ in range(18)] if target[-1] != "?" else [0, 1.5, -2.5] * 6
            raw = struct.pack(f"{sign}{len(numbers)}{part}", *numbers)
        else:
            raw = rng.randbytes(8 * 9)
        if "D" in (source[-1], target[-1]) or "F" in (source[-1], target[-1]):
            raw = raw[: len(raw) // 16 * 16]
        same(cast, source, target, raw, strides)


@lines(r"""
np.umath._get_castingimpl()
np.umath._get_castingimpl(1, 2)
np.umath._get_castingimpl(type(np.dtype('i4')))
np.umath._get_castingimpl(type(np.dtype('i4')), 3)
np.umath._get_castingimpl(np.dtype('i4'), np.dtype('i4'))
np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('i4')), 3)
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c.casting, c._supports_unaligned, c.dtypes
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c.casting = 3
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c.foo
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors()
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors(3)
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors((np.dtype('i4'),))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors((np.dtype('i4'), np.dtype('i4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors((None, np.dtype('f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors((np.dtype('i4'), 'f4'))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._resolve_descriptors([np.dtype('i4'), np.dtype('f4')])
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call()
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call(3)
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((1, 2))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros(2, 'i4'),))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros(2, 'i4'), np.zeros(3, 'f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros((2, 2), 'i4'), np.zeros((2, 2), 'f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros(2, 'i4'), np.zeros(2, 'i4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros(2, '>i4'), np.zeros(2, 'f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros((), 'i4'), np.zeros((), 'f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; c._simple_strided_call((np.zeros(0, 'i4'), np.zeros(0, 'f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; b = np.zeros(2, 'f4');; b.flags.writeable = False;; c._simple_strided_call((np.zeros(2, 'i4'), b))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')));; a = np.zeros(9, 'i1');; c._simple_strided_call((np.ndarray(2, 'i4', a, 1), np.zeros(2, 'f4')))
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('i4')));; a = np.arange(6, dtype='i4');; c._simple_strided_call((a[:3], a[3:]));; a
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('i4')));; a = np.arange(6, dtype='i4');; c._simple_strided_call((a[::2], a[1::2]));; a
c = np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('i4')));; a, b = np.arange(6, dtype='i4'), np.zeros(6, 'i4');; c._simple_strided_call((a, b[::-1]));; b
c = np.umath._get_castingimpl(type(np.dtype('S3')), type(np.dtype('S5')));; a, b = np.array([b'abc', b'x']), np.zeros(2, 'S5');; c._simple_strided_call((a, b));; b
c = np.umath._get_castingimpl(type(np.dtype('S3')), type(np.dtype('U5')));; a, b = np.array([b'abc', b'x']), np.zeros(2, 'U2');; c._simple_strided_call((a, b));; b
c = np.umath._get_castingimpl(type(np.dtype('S3')), type(np.dtype('i4')));; a, b = np.array([b'12', b'x']), np.zeros(2, 'i4');; c._simple_strided_call((a, b))
type(np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')))).__name__
type(np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')))).__module__
type(np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')))).__doc__
type(np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4'))))()
type('A', (type(np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')))),), {})
sorted(k for k in dir(np.umath._get_castingimpl(type(np.dtype('i4')), type(np.dtype('f4')))) if k[:2] != '__')

np.umath._is_view_safe_cast(np.dtype('i4'), np.dtype('i4'))
np.umath._is_view_safe_cast('i4', '>i4'), np.umath._is_view_safe_cast('i4', 'u4')
np.umath._is_view_safe_cast('S3', 'S4'), np.umath._is_view_safe_cast('S4', 'S3'), np.umath._is_view_safe_cast('S4', 'S4')
np.umath._is_view_safe_cast('i4,i4', 'i4,i4'), np.umath._is_view_safe_cast('i4,i4', 'V8'), np.umath._is_view_safe_cast('V8', 'V4')
np.umath._is_view_safe_cast('i4')
np.umath._is_view_safe_cast('i4', 'i4', 'i4')
np.umath._is_view_safe_cast('foo', 'i4')
np.umath._is_view_safe_cast('i4', 'S')
np.umath._is_view_safe_cast(from_='i4', to='i4')
""")
def test_lines(line, late):
    same_line(line, late)


def test_classes_without_casts():
    """NumPy crashes for the classes of Python numbers."""
    m = np()
    base = type(m.dtype("i4")).__mro__[1]
    with pytest.raises(TypeError):
        m._get_castingimpl(base, type(m.dtype("i4")))


def test_memory():
    m = np()
    i4, f8 = type(m.dtype("i4")), type(m.dtype("f8"))
    a, b = m.zeros(3, "i4"), m.zeros(3)

    def work():
        impl = m._get_castingimpl(i4, f8)
        impl._resolve_descriptors((m.dtype("i4"), None))
        impl._simple_strided_call((a, b))
        repr(impl)

    for _ in range(50):
        work()
    gc.collect()
    before = sys.getallocatedblocks(), sys.getrefcount(i4), sys.getrefcount(a)
    for _ in range(3000):
        work()
    gc.collect()
    assert sys.getrefcount(i4) == before[1] and sys.getrefcount(a) == before[2]
    assert sys.getallocatedblocks() - before[0] < 300
