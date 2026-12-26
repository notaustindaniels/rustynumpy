"""Conversions of objects do not lose memory, and survive code that runs in the middle."""

import gc
import sys

import pytest
from conftest import np as namespace

np = namespace()


class Gives:
    def __init__(self, result):
        self.result = result

    def __array__(self, dtype=None, copy=None):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Interface:
    __array_interface__ = np.arange(1000.0).__array_interface__


class Struct:
    keep = np.arange(1000.0)
    __array_struct__ = keep.__array_struct__


def resident():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


def raises(f, *args, **kwargs):
    try:
        f(*args, **kwargs)
    except (ValueError, TypeError, BufferError, OSError, RuntimeError):
        return
    raise AssertionError("no error")


BIG = np.arange(1000.0)
TEXT = "0.5 " * 1000
CASES = {
    "list": lambda: np.array([[1.5] * 100] * 10),
    "objects": lambda: np.array([object() for _ in range(1000)]),
    "strings": lambda: np.array(["x" * 100] * 10),
    "arrays": lambda: np.array([BIG, BIG]),
    "ragged": lambda: raises(np.array, [[1.5] * 1000, [2]]),
    "ragged objects": lambda: np.array([[1.5] * 1000, [2]], dtype=object),
    "wrong element": lambda: raises(np.array, [object() for _ in range(1000)] + ["x"], "f8"),
    "wrong field": lambda: raises(np.array, [(object(), "x")] * 100, "O,f8"),
    "array method": lambda: np.array([Gives(BIG), Gives(BIG)]),
    "array method fails": lambda: raises(np.array, [Gives(BIG), Gives(ValueError("x" * 1000))]),
    "interface": lambda: np.array(Interface()),
    "struct": lambda: np.asarray(Struct()),
    "new struct": lambda: BIG.copy().__array_struct__,
    "new interface": lambda: np.asarray(type("X", (), {"__array_interface__": BIG.__array_interface__})()),
    "memoryview": lambda: np.asarray(memoryview(np.zeros(1000))),
    "buffer format": lambda: memoryview(np.zeros(10, [("a" * 500, "i4")])),
    "frombuffer": lambda: np.frombuffer(bytes(8000)),
    "frombuffer fails": lambda: raises(np.frombuffer, bytes(8001)),
    "fromiter": lambda: np.fromiter((object() for _ in range(1000)), "O"),
    "fromiter fails": lambda: raises(np.fromiter, [object()] * 1000 + [2], "f8"),
    "fromiter too short": lambda: raises(np.fromiter, iter([object()] * 500), "O", 1000),
    "fromstring": lambda: np.fromstring(TEXT, sep=" "),
    "fromstring fails": lambda: raises(np.fromstring, TEXT + "x", sep=" "),
    "dlpack": lambda: np.from_dlpack(np.zeros(1000)),
    "unused capsule": lambda: np.zeros(1000).__dlpack__(max_version=(1, 0)),
    "assignment": lambda: np.zeros((3, 100), "O").__setitem__(..., [[object()] * 100]),
    "assignment fails": lambda: raises(np.zeros((3, 100)).__setitem__, ..., [["x" * 1000] * 100]),
    "arange": lambda: np.arange(10**30, 10**30 + 100),
    "ufunc": lambda: np.add([1.5] * 100, [2] * 100),
}


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize("name", CASES)
def test_memory_does_not_grow(name):
    run = CASES[name]
    for _ in range(1000):
        run()
    gc.collect()
    before = resident()
    for _ in range(4000):
        run()
    gc.collect()
    assert resident() - before < 1 << 20


def test_code_in_the_middle():
    """Elements whose conversion changes the target or the source."""
    target = np.zeros(4, "O")

    class Evil:
        def __init__(self, act):
            self.act = act

        def __float__(self):
            self.act()
            return 1.0

        def __array__(self, dtype=None, copy=None):
            self.act()
            return np.arange(3.0)

        def __len__(self):
            self.act()
            return 2

        def __getitem__(self, i):
            self.act()
            if i > 1:
                raise IndexError
            return float(i)

    lists = [[1.0] * 3 for _ in range(4)]

    def shrink():
        for l in lists:
            if isinstance(l, list):
                l.clear()

    lists[1] = Evil(shrink)
    lists[2] = Evil(shrink)
    with pytest.raises((ValueError, RuntimeError)):
        np.array(lists)

    a = np.zeros(1000)
    l = [1.0] * 1000
    l[5] = Evil(lambda: a.resize(1, refcheck=False))
    with pytest.raises((ValueError, RuntimeError)):
        a[:] = l
    assert a.flags.owndata

    target[:] = [target, target, None, target]
    target[:] = [None] * 4

    b = np.zeros(3)
    b[...] = Evil(lambda: setattr(b, "dtype", "i8") if b.dtype != "i8" else None)
    assert b.shape == (3,)
