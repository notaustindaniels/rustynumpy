"""The buffer protocol in both directions (`buffer.c`) and `np.frombuffer`."""

import gc

import pytest
from conftest import lines, same_each, same_line

DTYPES = [
    *"bhilqBHILQfdFDe?", ">i4", "<i4", ">f8", ">c16", "S3", "S0", "U2", ">U2", "V4", "V0", "O", "M8[s]", "m8",
    "T", "i4,f8", "(2,)i4", [("a", "i4"), ("b", "S2")], [("a", "i1"), ("b", ">f8")],
    [("a", [("x", "u1"), ("y", "i2", (2, 3))]), ("b", "?")],
    {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [4, 12], "itemsize": 20},
    {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [4, 0]},
    {"names": ["a", "b"], "formats": ["i4", "i2"], "offsets": [0, 2]},
    {"names": ["b", "a"], "formats": ["i1", "i8"], "aligned": True},
    [("a", "O")], [("a", "M8[s]")], [("a b", "i4")], [("a:b", "i4")], [("\xe9", "i4")], [],
    [("a", "S0"), ("b", "i4")], [("a", "U1")], [(("title", "a"), "i4")],
]


def both_ways(t, dtype):
    def seen(a):
        m = memoryview(a)
        return (m.format, m.itemsize, m.ndim, m.shape, m.strides, m.readonly, m.contiguous,
                m.c_contiguous, m.f_contiguous, m.nbytes)

    a = np.zeros((2, 3), dtype)
    t(lambda: seen(a))
    t(lambda: seen(np.zeros((), dtype)))
    t(lambda: seen(np.zeros((0, 3), dtype)))
    t(lambda: np.asarray(memoryview(a)))
    t(lambda: np.asarray(memoryview(a)).dtype)
    t(lambda: bytes(a) if not a.dtype.hasobject else None)
    if a.dtype.hasobject:
        return
    t(lambda: np.frombuffer(np.zeros(4, dtype), dtype))
    t(lambda: np.frombuffer(np.zeros(4, dtype), "u1"))
    t(lambda: np.frombuffer(bytes(64), dtype))


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_dtypes(dtype):
    same_each(both_ways, dtype, late="F-object")


def layouts(t):
    import ctypes

    class Py_buffer(ctypes.Structure):
        _fields_ = [
            ("buf", ctypes.c_void_p), ("obj", ctypes.py_object), ("len", ctypes.c_ssize_t),
            ("itemsize", ctypes.c_ssize_t), ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
            ("format", ctypes.c_char_p), ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
            ("strides", ctypes.POINTER(ctypes.c_ssize_t)), ("suboffsets", ctypes.c_void_p),
            ("internal", ctypes.c_void_p),
        ]

    get, release = ctypes.pythonapi.PyObject_GetBuffer, ctypes.pythonapi.PyBuffer_Release
    get.argtypes = [ctypes.py_object, ctypes.POINTER(Py_buffer), ctypes.c_int]
    release.argtypes = [ctypes.POINTER(Py_buffer)]

    def buffer(o, flags):
        view = Py_buffer()
        get(o, ctypes.byref(view), flags)
        n = view.ndim
        seen = (view.len, view.itemsize, view.readonly, n, view.format,
                view.shape[:n] if view.shape else None, view.strides[:n] if view.strides else None)
        release(ctypes.byref(view))
        return seen

    x = np.arange(24.0).reshape(2, 3, 4)
    readonly = x.copy()
    readonly.flags.writeable = False
    SIMPLE, WRITABLE, FORMAT, ND, STRIDES = 0, 1, 4, 8, 16 | 8
    C, F, ANY, INDIRECT = 32 | STRIDES, 64 | STRIDES, 128 | STRIDES, 256 | STRIDES
    all_flags = [SIMPLE, WRITABLE, FORMAT, ND, STRIDES, C, F, ANY, INDIRECT, ND | FORMAT, ND | WRITABLE,
                 STRIDES | FORMAT | WRITABLE, INDIRECT | FORMAT, INDIRECT | FORMAT | WRITABLE, C | WRITABLE]
    for a in (x, x.T, x[::2], x[:, ::-1], x[:1, :1], readonly, np.array(5), np.zeros((2, 0, 3)),
              np.asfortranarray(x), np.arange(5)[::-1], np.zeros(3, "M8[s]"), np.zeros(3, "O"), np.zeros((1,) * 64)):
        for flags in all_flags:
            t(lambda: buffer(a, flags))
        t(lambda: memoryview(a))
        t(lambda: np.asarray(memoryview(a)))
        t(lambda: np.array(memoryview(a), copy=False))


def test_layouts_and_flags():
    same_each(layouts, late="F-object")


def of_other_objects(t):
    import array
    import mmap

    eight = memoryview(b"abcdefgh")
    for o in (array.array("d", [1, 2]), array.array("w", "ab") if hasattr(array.array, "clear") else b"",
              bytearray(b"abcd"), b"abcd", mmap.mmap(-1, 16), eight.cast("i"), eight.cast("c"),
              eight.cast("b", (2, 4)), eight.cast("P"), eight.cast("?"), eight.cast("n"), eight[::2],
              eight[::-1], memoryview(b"")):
        t(lambda: np.asarray(o))
        t(lambda: np.array(o, copy=False))
        t(lambda: type(np.asarray(o).base).__name__)
        t(lambda: np.array([o, o]))
        for args in (("u1",), ("u1", 2, 1), ("f8",), ("i2", -1, 2)):
            t(lambda: np.frombuffer(o, *args))
        t(lambda: np.frombuffer(o, "u1").base is o)
        t(lambda: type(np.frombuffer(o, "u1").base).__name__)
        if not isinstance(o, bytes):
            t(lambda: np.asarray(o).__setitem__(0, 1))


def test_other_objects():
    same_each(of_other_objects)


@lines(r"""
np.frombuffer(b'abcd','u1',count=0)
np.frombuffer(b'abcd','u1',count=1)
np.frombuffer(b'abcd','u1',count=5)
np.frombuffer(b'abcd','u1',count=2**62)
np.frombuffer(b'abcd','i8',count=2**62)
np.frombuffer(b'abcd','u1',offset=1)
np.frombuffer(b'abcd','u1',offset=4)
np.frombuffer(b'abcd','u1',offset=5)
np.frombuffer(b'abcd','u1',offset=-1)
np.frombuffer(b'abcd','u1',count=-2)
np.frombuffer(b'abcd','S')
np.frombuffer(b'abcd','S0')
np.frombuffer(b'abcd','V0')
np.frombuffer(b'abcd','(2,)u1')
np.frombuffer(b'abcd','(2,2)u1',count=1)
np.frombuffer(b'abcd','(0,)i4')
np.frombuffer(b'abcd',[])
np.frombuffer(b'abcd','O')
np.frombuffer(b'abcd','T')
np.frombuffer(b'abcd',[('a','O')])
np.frombuffer(b'abcd'*2,None)
np.frombuffer(b'abcd','i2,i2')
np.frombuffer(b'abcd','i4',like=5)
np.frombuffer(b'abcd',foo=1)
np.frombuffer(b'abcd',count='a')
np.frombuffer(b'')
np.frombuffer()
np.frombuffer(5)
np.frombuffer(None)
np.frombuffer('abc')
np.frombuffer(np.arange(4.))
np.frombuffer(np.arange(4.).reshape(2,2).T)
np.frombuffer(np.arange(4.)[::2])
np.frombuffer(np.arange(6,dtype='u1').reshape(2,3),'u1')
np.frombuffer(buffer=b'abcd',dtype='u1',count=2,offset=1)
b=bytearray(b'abcd');; x=np.frombuffer(b,'u1');; b.append(5)
b=bytearray(b'abcd');; x=np.frombuffer(b,'u1');; x[0]=0;; b.hex()
b=bytearray(b'abcd');; x=np.frombuffer(b,'u1');; del x;; b.append(5);; b.hex()
b=bytearray(b'abcd');; x=np.asarray(b);; b.append(5)
b=bytearray(b'abcd');; x=np.asarray(b)[1:];; x[0]=0;; b.hex()
b=bytearray(b'abcd');; x=np.asarray(b);; del x;; b.append(5);; b.hex()
x=np.arange(3);; m=memoryview(x);; x.resize(10)
x=np.arange(3);; m=memoryview(x);; m[1]=7;; x
x=np.arange(3);; m=memoryview(x);; x.shape=(3,1);; [m.shape, memoryview(x).shape]
x=np.zeros((2,3),'i4,f8');; memoryview(x)[0,0]

# late: needs F-object
np.array([memoryview(b'ab'),memoryview(b'cd')],'O')[0]
""")
def test_frombuffer(line, late):
    same_line(line, late)


def test_lifetime():
    """A view keeps the array alive, and gives everything back."""
    from conftest import np as namespace

    np = namespace()

    class Sub(np.ndarray):
        alive = 0

        def __array_finalize__(self, other):
            Sub.alive += 1

        def __del__(self):
            Sub.alive -= 1

    a = np.arange(6, dtype="i4").reshape(2, 3).view(Sub)
    m = memoryview(a)
    b = np.asarray(m)
    c = np.asarray(memoryview(b[1:]))
    del a, m, b
    gc.collect()
    assert c.tolist() == [[3, 4, 5]] and Sub.alive == 1
    del c
    gc.collect()
    assert Sub.alive == 0
