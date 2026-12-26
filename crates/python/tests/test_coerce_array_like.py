"""Objects that offer themselves as arrays: `__array_interface__`, `__array_struct__`, `__array__`
(`ctors.c`)."""

import pytest
from conftest import lines, same_each, same_line


def interface(t, change):
    base = np.arange(12, dtype="i4").reshape(3, 4)
    good = dict(base.__array_interface__)
    address = good["data"][0]
    if "data" in change and "address" in str(change["data"]):
        change = dict(change)
        change["data"] = tuple(address if x == "address" else x for x in change["data"])

    class Like:
        def __init__(self, interface):
            self.__array_interface__ = interface
            self.base = base

    changed = {k: v for k, v in {**good, **change}.items() if v is not ...}
    t(lambda: np.asarray(Like(changed)))
    t(lambda: np.array(Like(changed), copy=False))
    t(lambda: type(np.asarray(Like(changed)).base).__name__)
    t(lambda: np.asarray([Like(changed)]))
    t(lambda: np.asarray(Like(changed), "f8"))


@pytest.mark.parametrize(
    "change",
    [
        {}, dict(version=...), dict(version=2),
        dict(typestr=...), dict(typestr=5), dict(typestr=b"<i4"), dict(typestr="zz"),
        dict(typestr="<U1"), dict(typestr="i4"),
        dict(typestr="|V4", descr=[("a", "i4")]), dict(typestr="|V4", descr=[("a", "i2")]),
        dict(typestr="|V4", descr=[("", "|V4")]), dict(typestr="|V4", descr=5),
        dict(typestr="|V4", descr="x"), dict(typestr="|V4", descr=[("a", "zz")]),
        dict(descr=[("a", "i4")]),
        dict(shape=...), dict(shape=5), dict(shape=[3, 4]), dict(shape=(3,)), dict(shape=()),
        dict(shape=(3.5,)), dict(shape=(-1,)), dict(shape=(1,) * 65), dict(shape=(2**62, 2**62)),
        dict(shape=("a",)), dict(shape=(0, 5)), dict(shape=(2**70,)),
        dict(strides=(16, 4)), dict(strides=(16,)), dict(strides=[16, 4]), dict(strides=5),
        dict(strides=("a", "b")), dict(strides=(0, 0)), dict(strides=(16, 4), shape=(2, 2)),
        dict(data=...), dict(data=None), dict(data=("address",)), dict(data=("address", 2, 3)),
        dict(data=("a", True)), dict(data=(1.5, True)), dict(data=("address", True)),
        dict(data=("address", "x")), dict(data=("address", [])),
        dict(data=(0, False)), dict(data=(0, False), shape=(0,)), dict(data=(2**70, False)),
        dict(data=5), dict(data=b"x" * 48), dict(data=bytearray(48)),
        dict(data=b"x" * 64, offset=16), dict(data=b"x" * 64, offset="a"),
        dict(data=b"x" * 64, offset=1.5), dict(data="abc"), dict(offset=4),
        dict(data=..., shape=()), dict(data=..., shape=(1,)), dict(data=..., shape=(2,)),
        dict(data=..., shape=...),
    ],
    ids=lambda c: repr(c)[:70],
)
def test_interface(change):
    same_each(interface, change)


def test_interface_outside_of_the_buffer():
    """NumPy reads what lies outside."""
    from conftest import np as namespace

    np = namespace()

    class Like:
        def __init__(self, **interface):
            self.__array_interface__ = dict(version=3, typestr="<i4", **interface)

    text = "__array_interface__ data is too small for the requested array"
    good = Like(shape=(2, 2), data=bytes(20), offset=4)
    assert np.asarray(good).tolist() == [[0, 0], [0, 0]]
    for bad in (dict(shape=(4,), data=bytes(15)), dict(shape=(4,), data=bytes(20), offset=5),
                dict(shape=(4,), data=bytes(20), offset=-1), dict(shape=(4,), data=bytes(16), strides=(8,)),
                dict(shape=(4,), data=bytes(16), strides=(-4,)),
                dict(shape=(2, 2), data=bytes(16), strides=(2**62, 4))):
        with pytest.raises(ValueError, match=text):
            np.asarray(Like(**bad))


@lines(r"""
class E: __array_interface__=5;; np.asarray(E())
class E: __array_interface__=None;; np.asarray(E())
class E: __array_interface__={};; np.asarray(E())
class E: __array_interface__=property(lambda s: 1/0);; np.asarray(E())
class E: __array_interface__=property(lambda s: s.nothing);; np.asarray(E(),'O').shape
class E: __array_interface__=property(lambda s: 1/0);; np.asarray(E,'O').shape
class E: __array_struct__=property(lambda s: 1/0);; np.asarray(E())
class E: __array_struct__=property(lambda s: 1/0);; np.asarray(E,'O').shape
class E: __array_struct__=5;; np.asarray(E())
class E: __array__=property(lambda s: 1/0);; np.asarray(E())
class E: __array__=None;; np.asarray(E())
class E: __array__=5;; np.asarray(E())
class E:\n    def __array__(s,dtype=None,copy=None): return np.arange(2);; np.asarray(E,'O').shape
class M(type):\n    def __array__(s,dtype=None,copy=None): return np.arange(2);; class E(metaclass=M): pass;; np.asarray(E)
class F(float): __array_interface__=dict(version=3,shape=(),typestr='<f8');; np.asarray(F(2.5))
class F(float): __array_interface__=dict(version=3,shape=(1,),typestr='<f8');; np.asarray(F(2.5))
class F(float): __array_interface__=dict(version=3,shape=(2,),typestr='<f8');; np.asarray(F(2.5))
class F(float): __array_interface__=dict(version=3,shape=(0,),typestr='<f8');; np.asarray(F(2.5))
x=np.arange(6);; class E: __array_struct__=x.__array_struct__;; np.asarray(E())
x=np.arange(6);; class E: __array_struct__=x.__array_struct__;; type(np.asarray(E()).base).__name__
x=np.arange(12.).reshape(3,4,order='F')[::2];; class E: __array_struct__=x.__array_struct__;; np.asarray(E())
x=np.arange(6,dtype='>i4');; class E: __array_struct__=x.__array_struct__;; np.asarray(E())
x=np.zeros(3,'i4,f8');; class E: __array_struct__=x.__array_struct__;; np.asarray(E())
x=np.arange(3);; x.flags.writeable=False;; class E: __array_struct__=x.__array_struct__;; np.asarray(E())
x=np.arange(3);; class E: __array_struct__=x.__array_struct__;; np.array(E(),copy=False)
x=np.arange(3);; class E: __array_struct__=x.__array_struct__;; np.array([E(),E()])

# late: needs W-datetime
x=np.zeros(3,'M8[s]');; class E: __array_struct__=x.__array_struct__;; np.asarray(E())
""")
def test_attributes(line, late):
    same_line(line, late)


def protocol(t, name, copy, dtype):
    from samples import classes

    calls = []
    cls = classes(np, calls)[name]
    make = {
        "Gives": lambda: cls(5),
        "Raises": lambda: cls(TypeError("__array__() got an unexpected keyword argument 'copy'")),
    }.get(name, cls)
    for convert in (np.array, np.asarray, np.asanyarray):
        t(lambda: convert(make(), dtype=dtype, copy=copy))
        t(lambda: convert([make()], dtype=dtype, copy=copy))
        t(lambda: convert([make(), make()], dtype=dtype, copy=copy))
    t(lambda: np.array(make(), dtype=dtype, copy=copy, subok=True))
    t(lambda: np.array(make(), dtype=dtype, copy=copy, order="F", ndmin=2))
    t(lambda: calls)


@pytest.mark.parametrize(
    "name", ["NoArguments", "NoCopy", "Obeys", "AnyArguments", "Subclass", "Gives", "Raises"]
)
@pytest.mark.parametrize("copy", [None, True, False])
@pytest.mark.parametrize("dtype", [None, "i4", "f8", "S"])
def test_protocol(name, copy, dtype):
    same_each(protocol, name, copy, dtype)


def method_of_ndarray(t):
    class Sub(np.ndarray):
        pass

    x = np.arange(3)
    for a in (x, x.view(Sub), np.array(5), x.astype(">i4")):
        for args, kwargs in (((), {}), ((None,), {}), (("i4",), {}), ((np.dtype("i8"),), {}), ((), {"copy": True}),
                             ((), {"copy": False}), ((), {"copy": None}), (("f8",), {"copy": False}),
                             (("f8", True), {}), ((), {"copy": 5}), ((), {"copy": "a"}), (("zz",), {}),
                             ((1, 2, 3), {}), ((), {"foo": 1}), ((), {"dtype": "f4"}), (("S",), {})):
            t(lambda: a.__array__(*args, **kwargs))
            t(lambda: a.__array__(*args, **kwargs) is a)


def test_method_of_ndarray():
    same_each(method_of_ndarray)


def ctypes_objects(t):
    import ctypes

    class St(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int), ("b", ctypes.c_double)]

    class Un(ctypes.Union):
        _fields_ = [("a", ctypes.c_int), ("b", ctypes.c_double)]

    class BE(ctypes.BigEndianStructure):
        _fields_ = [("a", ctypes.c_int)]

    class Nested(ctypes.Structure):
        _fields_ = [("s", St * 2), ("c", ctypes.c_char * 3)]

    for o in ((ctypes.c_int * 3)(1, 2, 3), ((ctypes.c_int * 3) * 2)(), ctypes.c_double(5), St(1, 2),
              (St * 2)(), Un(), (Un * 2)(), BE(), ctypes.c_char(b"a"), (ctypes.c_char * 4)(b"a"),
              ctypes.c_wchar("a"), ctypes.c_bool(1), ctypes.c_void_p(4), Nested(), (Nested * 2)()):
        t(lambda: np.asarray(o))
        if not isinstance(o, (Nested, Nested * 2)):
            # NumPy finds a wrong size for subarrays of structures with gaps.
            t(lambda: np.array([o, o]))
        t(lambda: type(np.asarray(o).base).__name__)


def test_ctypes():
    same_each(ctypes_objects)


def without_memory(t):
    """What NumPy makes of a `NULL` pointer, a missing pointer and strings without a length."""

    class Like:
        def __init__(self, **interface):
            self.__array_interface__ = dict(version=3, **interface)

        def __repr__(self):
            return "Like"

    class Number(Like):
        def __float__(self):
            return 2.5

    for typestr in ("|S0", "<U0", "|V0", "|S3", "<i4", "<f8", "|b1", "|V4"):
        for shape in ((), (0,), (1,), (2,), (0, 3), (2, 0)):
            for more in ({}, dict(data=(0, False)), dict(data=(0, True))):
                for strides in ({}, dict(strides=(4,)), dict(strides=("a",)), dict(strides=5)):
                    if typestr == "|V0" and shape == (2,) and strides:
                        continue  # NumPy shows the strides of elements without a size
                    like = dict(typestr=typestr, shape=shape, **more, **strides)
                    t(lambda: np.asarray(Like(**like)))
                    t(lambda: type(np.asarray(Like(**like)).base).__name__)
    for shape in ((), (0,), (1,), (2,)):
        t(lambda: np.asarray(Number(typestr="<f8", shape=shape)))
        t(lambda: np.asarray(Number(typestr="<i4", shape=shape)))


def test_interface_without_memory():
    same_each(without_memory, late="F-object")


def struct_with_dimensions(t):
    import ctypes

    class Interface(ctypes.Structure):
        _fields_ = [
            ("two", ctypes.c_int), ("nd", ctypes.c_int), ("typekind", ctypes.c_char),
            ("itemsize", ctypes.c_int), ("flags", ctypes.c_int),
            ("shape", ctypes.POINTER(ctypes.c_ssize_t)), ("strides", ctypes.c_void_p),
            ("data", ctypes.c_void_p), ("descr", ctypes.c_void_p),
        ]

    capsule = ctypes.pythonapi.PyCapsule_New
    capsule.restype = ctypes.py_object
    capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    data, shape = (ctypes.c_int * 4)(1, 2, 3, 4), (ctypes.c_ssize_t * 70)(*[1] * 70)

    class Like:
        def __init__(self, nd):
            address = ctypes.addressof(data)
            self.interface = Interface(2, nd, b"i", 4, 0x701, shape, None, address, None)
            self.__array_struct__ = capsule(ctypes.addressof(self.interface), None, None)

    for nd in (0, 1, 64, 65, 70, -1, -(2**31)):
        t(lambda: np.asarray(Like(nd)))


def test_struct_with_dimensions():
    same_each(struct_with_dimensions)
