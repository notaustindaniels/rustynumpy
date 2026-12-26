"""DLPack (`dlpack.c`)."""

import gc

import pytest
from conftest import same_each


def export(t, dtype):
    def text(o):
        return repr(o).partition(" at 0x")[0]

    x = np.zeros((2, 3), dtype)
    t(lambda: text(x.__dlpack__()))
    t(lambda: text(x.__dlpack__(max_version=(1, 0))))
    t(lambda: np.from_dlpack(x))
    t(lambda: np.from_dlpack(x[:0]))
    t(lambda: np.from_dlpack(x, copy=True))


@pytest.mark.parametrize("dtype", [*"bhilqBHILQfdgFDGe?SUOMm", ">i4", "i4,i4", "V3", "T"])
def test_dtypes(dtype):
    same_each(export, dtype)


def options(t):
    def text(o):
        return repr(o).partition(" at 0x")[0]

    x = np.arange(24.0).reshape(2, 3, 4)
    for y in (x, x.T, x[::2], x[:, ::-1], np.array(5.0), np.zeros((0, 3)), x[:, :, :0], np.zeros((1,) * 64),
              x.view("u1")[..., 1:9].view("V8")):
        t(lambda: np.from_dlpack(y))
        t(lambda: y.__dlpack_device__())
    r = x.copy()
    r.flags.writeable = False
    t(lambda: np.from_dlpack(r))
    t(lambda: r.__dlpack__())
    t(lambda: text(r.__dlpack__(copy=True)))
    t(lambda: np.from_dlpack(r, copy=True))
    for k in (dict(stream=1), dict(stream=None), dict(max_version=1), dict(max_version=(1,)),
              dict(max_version=("a", 0)), dict(max_version=(2, 0)), dict(max_version=(0, 5)),
              dict(max_version=None), dict(max_version=(1, 0, 0)), dict(dl_device=(1, 0)),
              dict(dl_device=(2, 0)), dict(dl_device=(1, 1)), dict(dl_device="x"), dict(dl_device=(1,)),
              dict(dl_device=("a", 2)), dict(dl_device=None), dict(copy=True), dict(copy=False),
              dict(copy=None), dict(copy=5), dict(copy="a"), dict(foo=1)):
        t(lambda: text(x.__dlpack__(**k)))
    t(lambda: x.__dlpack__(1))
    t(lambda: x.__dlpack_device__(1))
    for k in (dict(copy=True), dict(copy=False), dict(copy=None), dict(device="cpu"), dict(device="gpu"),
              dict(device=None), dict(device=5), dict(foo=1), dict(copy=3)):
        t(lambda: np.from_dlpack(x, **k))
    t(lambda: np.from_dlpack(5))
    t(lambda: np.from_dlpack())
    t(lambda: np.from_dlpack(x, 1))


def test_options():
    same_each(options)


def producers(t):
    def text(o):
        return repr(o).partition(" at 0x")[0]

    x = np.arange(4.0)
    seen = []

    class New:
        def __init__(self, f):
            self.f = f

        def __dlpack__(self, **k):
            seen.append(sorted(k.items(), key=str))
            return self.f(**k)

    class Old:
        def __init__(self, f):
            self.f = f

        def __dlpack__(self):
            return self.f()

    def fail(**k):
        raise TypeError("mine")

    t(lambda: np.from_dlpack(New(lambda **k: 5)))
    t(lambda: np.from_dlpack(New(fail)))
    for k in ({}, dict(copy=True), dict(copy=False), dict(copy=None), dict(device="cpu")):
        t(lambda: np.from_dlpack(New(x.__dlpack__), **k))
        t(lambda: np.from_dlpack(Old(x.__dlpack__), **k))
    t(lambda: seen)
    # A capsule can be used once.
    for version in (None, (1, 0)):
        capsule = x.__dlpack__(max_version=version)
        for _ in range(2):
            t(lambda: np.from_dlpack(New(lambda **k: capsule)))
            t(lambda: text(capsule))
    y = np.from_dlpack(x)
    t(lambda: text(y.base))
    t(lambda: y[1:].__dlpack_device__())
    t(lambda: np.from_dlpack(y[1:]))
    t(lambda: text(np.from_dlpack(y).base))
    x[0] = 9
    t(lambda: y)


def test_producers():
    same_each(producers)


def registry(t):
    from numpy._core import _multiarray_umath as mu

    add, replace = mu._register_dlpack_dtype, mu._dlpack_registry_replace
    old = replace({}, {})
    try:
        t(lambda: type(old))
        dtype, other = np.dtype("V2"), np.dtype([("a", "i2")])
        for args in (((4, 16), dtype), ((4, 16), dtype), ((4, 16), np.dtype("V2")), ((5, 16), dtype),
                     ((4, 8), dtype), ((300, 16), dtype), ((-1, 16), dtype), ((4, 16), "V2"), ((4, 16), other),
                     ((1,), dtype), (5, dtype), ((4, 800), np.dtype("V100")), ((4, "a"), dtype),
                     ((2, 64), np.dtype("f8")), ()):
            t(lambda: add(*args))
        z = np.zeros(3, dtype)
        t(lambda: np.from_dlpack(z))
        t(lambda: np.from_dlpack(z).dtype is dtype)
        t(lambda: np.from_dlpack(np.zeros(3, other)))
        t(lambda: replace({(4, 16): 5}, {dtype: (1,)}))
        t(lambda: np.from_dlpack(z))
        for tables in (({(4, 16): 5}, {dtype: (4, 16)}), ({}, {dtype: (4, 16)}), ({}, {dtype: (4, 8)}),
                       ({}, {dtype: ("a", 8)})):
            replace(*tables)
            t(lambda: np.from_dlpack(z))
        t(lambda: replace(1, 2))
        t(lambda: replace({}))
    finally:
        replace(*old)


def test_registry():
    same_each(registry)


def test_lifetime():
    """The memory lives as long as an array or a capsule needs it."""
    from conftest import np as namespace

    np = namespace()

    class Sub(np.ndarray):
        alive = 0

        def __array_finalize__(self, other):
            Sub.alive += 1

        def __del__(self):
            Sub.alive -= 1

    for version in (None, (1, 0)):
        a = np.arange(5.0).view(Sub)
        capsule = a.__dlpack__(max_version=version)
        del a
        assert Sub.alive == 1
        del capsule  # not used
        assert Sub.alive == 0
        a = np.arange(5.0).view(Sub)
        b = np.from_dlpack(a)[1:]
        del a
        gc.collect()
        assert b.tolist() == [1, 2, 3, 4] and Sub.alive == 1
        del b
        assert Sub.alive == 0


def odd_tensors(t):
    """Tensors that other libraries could make, without memory or with wrong numbers in them."""
    import ctypes

    c = ctypes

    class DataType(c.Structure):
        _fields_ = [("code", c.c_uint8), ("bits", c.c_uint8), ("lanes", c.c_uint16)]

    class Tensor(c.Structure):
        _fields_ = [
            ("data", c.c_void_p), ("device", c.c_int), ("id", c.c_int32), ("ndim", c.c_int32),
            ("dtype", DataType), ("shape", c.POINTER(c.c_int64)), ("strides", c.POINTER(c.c_int64)),
            ("offset", c.c_uint64), ("context", c.c_void_p), ("deleter", c.c_void_p),
        ]

    capsule = c.pythonapi.PyCapsule_New
    capsule.restype = c.py_object
    capsule.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p]
    numbers = (c.c_double * 8)(*range(8))
    kept = []

    class Producer:
        def __init__(self, ndim, shape, dtype=(2, 64, 1), device=1, data=True, offset=0, strides=None):
            shape = (c.c_int64 * 70)(*shape)
            strides = None if strides is None else (c.c_int64 * 70)(*strides)
            address = c.addressof(numbers) if data else None
            tensor = Tensor(address, device, 0, ndim, DataType(*dtype), shape, strides, offset, None, None)
            kept.append((tensor, shape, strides))
            self.capsule = capsule(c.addressof(tensor), b"dltensor", None)

        def __dlpack__(self, **kwargs):
            return self.capsule

    ones = [1] * 70
    for ndim in (0, 1, 2, 64, 65, -1, -(2**31)):
        t(lambda: np.from_dlpack(Producer(ndim, ones)))
    for shape in ([0], [0, 3], [3, 0], [-1], [2, -1], [2**62, 2**62]):
        for data in (True, False):
            t(lambda: np.from_dlpack(Producer(len(shape), shape, data=data)))
            t(lambda: np.from_dlpack(Producer(len(shape), shape, data=data, strides=ones)))
    for code, bits in ((0, 8), (0, 24), (1, 64), (2, 8), (2, 128), (3, 64), (4, 16), (5, 128), (6, 8), (6, 1)):
        for lanes in (0, 1, 2):
            t(lambda: np.from_dlpack(Producer(1, [2], (code, bits, lanes))))
    for device in (0, 1, 2, 3, 4, 7, 11, 13):
        t(lambda: np.from_dlpack(Producer(1, [2], device=device)))
    t(lambda: np.from_dlpack(Producer(2, [2, 2], offset=8, strides=[1, 2])))
    t(lambda: np.from_dlpack(Producer(1, [3], offset=32, strides=[-2])))
    t(lambda: np.from_dlpack(Producer(1, [3], strides=[0])))


def test_odd_tensors():
    same_each(odd_tensors)
