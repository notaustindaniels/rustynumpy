"""Who owns the memory and the objects of arrays, and that nothing is lost or freed too early."""

import gc
import mmap
import random
import sys
import threading
import weakref

import pytest
from conftest import np as namespace
from conftest import same, selftest

np = namespace()


# ----------------------------------------------------------------------------------------
# reference counts


def counted(operation, *kinds):
    """The change of the number of references to an object after 50 calls."""
    marker = object()

    def run():
        a = np.zeros((2, 3), "O")
        a[...] = [[marker] * 3] * 2
        for _ in range(50):
            operation(a, marker)

    before = sys.getrefcount(marker)
    run()
    gc.collect()
    return sys.getrefcount(marker) - before


class Sub(np.ndarray):
    pass


class Finalized(np.ndarray):
    def __array_finalize__(self, like):
        self.like = type(like)


def catch(f):
    try:
        f()
    except Exception:
        pass


OPERATIONS = {
    "item": lambda a, m: a[0, 1],
    "row": lambda a, m: a[0][1],
    "set": lambda a, m: a.__setitem__((0, 1), m),
    "set row": lambda a, m: a.__setitem__(0, [m, None, m]),
    "set all": lambda a, m: a.__setitem__(..., m),
    "set wrong": lambda a, m: catch(lambda: a.__setitem__(0, [m, m])),
    "copy": lambda a, m: a.copy(),
    "copy F": lambda a, m: a.copy("F"),
    "astype": lambda a, m: a.astype("O"),
    "ravel": lambda a, m: a.T.ravel(),
    "flatten": lambda a, m: a.flatten("F"),
    "view": lambda a, m: a.view(Sub)[0].T,
    "finalize": lambda a, m: a.view(Finalized)[0].copy(),
    "tolist": lambda a, m: a.tolist(),
    "iter": lambda a, m: [list(row) for row in a],
    "iter 1-d": lambda a, m: list(a[0]),
    "fill": lambda a, m: a.fill(m),
    "resize": lambda a, m: a.copy().resize(1, refcheck=False),
    "grow": lambda a, m: a.copy().resize(20, refcheck=False),
    "reduce": lambda a, m: a.__reduce__(),
    "setstate": lambda a, m: np.zeros(1).__setstate__(a.__reduce__()[2]),
    "setstate wrong": lambda a, m: catch(lambda: np.zeros(1).__setstate__((1, (9,), a.dtype, False, [m]))),
    "deepcopy": lambda a, m: a.__deepcopy__({id(m): m}),
    "array": lambda a, m: np.array([m, m, m], "O"),
    "fields": lambda a, m: np.zeros(3, "O,i4").__setitem__(1, (m, 5)),
    "wrap": lambda a, m: a.__array_wrap__(a),
    "buffer": lambda a, m: memoryview(a).shape,
    "unaligned": lambda a, m: np.zeros(3, "i1,O").__setitem__(slice(None), (1, m)),
    "nested": lambda a, m: np.zeros((), "O").__setitem__((), np.array([m], "O")),
}


@pytest.mark.parametrize("name", OPERATIONS)
def test_references_to_elements(name):
    assert counted(OPERATIONS[name]) == 0


def resident():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


LOOPS = {
    "arrays": lambda: np.zeros(1000),
    "views": lambda: np.zeros(1000)[1:].reshape(27, 37).T,
    "subclasses": lambda: np.zeros(1000).view(Finalized)[1:],
    "attributes": lambda: (np.zeros(3).shape, np.zeros(3).flags, np.zeros(3).dtype, np.zeros(3).__array_interface__),
    "buffers": lambda: memoryview(np.zeros((10, 100))).cast("B"),
    "foreign": lambda: np.ndarray(1000, "u1", bytearray(1000))[1:],
    "errors": lambda: catch(lambda: np.zeros(1000)[2000]),
    "resized": lambda: np.zeros(10).resize(1000),
    "warned": lambda: np.zeros(1000).astype("f4", "K", "unsafe"),
    "pickles": lambda: np.zeros(0).__setstate__(np.zeros(1000).__reduce__()[2]),
    "ufuncs": lambda: np.zeros(1000) + 1,
    "dtypes": lambda: np.zeros(100, [("a", "i4"), ("b", "S5")])["b"],
}


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize("name", LOOPS)
def test_memory_does_not_grow(name):
    run = LOOPS[name]
    for _ in range(2000):
        run()
    before = resident()
    for _ in range(4000):
        run()
    assert resident() - before < 1 << 20


# ----------------------------------------------------------------------------------------
# how long memory lives


def test_views_keep_the_memory():
    a = np.arange(1000)
    view, inner, buffer = a[10:20], a[10:20][5:], memoryview(a)
    iterator = iter(a)
    del a
    gc.collect()
    trash = [np.zeros(1000) for _ in range(50)]
    assert view.tolist() == list(range(10, 20)) and inner.tolist() == list(range(15, 20))
    assert buffer.tolist() == list(range(1000)) and sum(int(i) for i in iterator) == 499500
    del trash


def test_foreign_memory_lives_as_long_as_views():
    class Memory(bytearray):
        pass

    memory = Memory(80)
    gone = weakref.ref(memory)
    a = np.ndarray(10, "i8", memory)
    view = a[1:]
    del memory, a
    gc.collect()
    assert gone() is not None and view.tolist() == [0] * 9
    del view
    gc.collect()
    assert gone() is None


def test_memory_that_could_move():
    for make in (lambda b: b, memoryview, lambda b: memoryview(b)[2:]):
        data = bytearray(range(16))
        a = np.ndarray(8, "u1", make(data))
        assert a.base is data
        view = a[1:]
        del a
        # NumPy would be left with memory that was freed.
        with pytest.raises(BufferError):
            data.extend(bytes(100000))
        del view
        data.extend(bytes(100000))


def test_strides_of_objects():
    """They cannot lead to places where no references are."""
    a = np.zeros((4, 2), [("n", "i2"), ("o", "O")])
    b = np.empty(6, "O")
    c = a["o"]
    with pytest.warns(DeprecationWarning):
        for array, strides in ((a, (4, 0)), (b, (4,)), (c, (8, 8))):
            before = array.strides
            with pytest.raises(ValueError, match="not compatible with available memory"):
                array.strides = strides
            assert array.strides == before
        a.strides = (10, 20)
        b.strides = (0,)
        c.strides = (10, 10)
    assert [a.tolist()[3], b.tolist(), c.tolist()[3]] == [[(0, 0)] * 2, [None] * 6, [0, 0]]


def test_files_in_memory_can_be_closed():
    memory = mmap.mmap(-1, 100)
    a = np.ndarray(8, "u1", memory)
    b = np.ndarray(8, "u1", memoryview(memory))
    assert a.base is memory and b.base is memory
    memory.close()


def test_buffers_after_changes():
    # Layouts are kept as long as the array: see `array::buffer`.
    a = np.arange(12)
    buffer = memoryview(a)
    a._set_shape((3, 4))
    second = memoryview(a)
    a._set_dtype(np.dtype("f8"))
    third = memoryview(a)
    assert (buffer.shape, buffer.format, second.shape, second.format) == ((12,), "l", (3, 4), "l")
    assert (third.shape, third.format) == ((3, 4), "d")
    assert second.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]


def test_resize_with_views():
    a = np.arange(4)
    view = a[1:]
    buffer = memoryview(a)
    a.resize(100000, refcheck=False)
    trash = [np.zeros(4) for _ in range(100)]
    assert view.tolist() == [1, 2, 3] and buffer.tolist() == [0, 1, 2, 3]
    assert a[:5].tolist() == [0, 1, 2, 3, 0]
    del trash


def test_cycles_through_attributes():
    class Holder(np.ndarray):
        pass

    a = np.zeros(3).view(Holder)
    a.me = a
    gone = weakref.ref(a)
    del a
    gc.collect()
    assert gone() is None


def test_code_that_runs_in_the_middle():
    # Every one of these changes the array while a method works on it.
    a = np.arange(6)

    class Reshapes:
        def __index__(self):
            a._set_shape((6,) if a.ndim == 2 else (2, 3))
            return 1

        def __float__(self):
            a.resize(1, refcheck=False)
            return 5.0

    assert a[Reshapes()].tolist() in ([3, 4, 5], 1)
    a = np.arange(6)
    a[Reshapes()] = 7
    a = np.arange(6)
    a[2] = Reshapes()
    a = np.arange(6.0)
    a[2] = Reshapes()
    a = np.arange(6.0)
    a.fill(Reshapes())
    a = np.arange(6)
    a.item(Reshapes())
    a = np.arange(6)
    a.transpose(Reshapes(), 0) if a.ndim == 2 else None

    class Drops:
        def __del__(self):
            b.fill(None)

    b = np.zeros(5, "O")
    b[1] = Drops()
    b[1] = 3
    b[1:] = [Drops(), Drops(), Drops(), Drops()]
    b[1:] = 4
    b[0] = Drops()
    b.resize(0, refcheck=False)
    b = np.zeros(5, "O")
    b[0] = Drops()
    b.__setstate__((1, (2,), np.dtype("O"), False, [1, 2]))


@pytest.mark.xfail(raises=(TypeError, NotImplementedError), reason="late: needs F-object")
def test_code_that_runs_during_casts():
    class Shrinks:
        def __float__(self):
            a.resize(1, refcheck=False)
            return 5.0

    a = np.arange(6.0)
    a[...] = np.array([Shrinks()] * 6, "O")
    a = np.array([Shrinks()] * 6, "O")
    b = a.astype("f8")
    assert b.tolist() == [5.0] * 6


@pytest.mark.parametrize("dtype", ["i8,f8", "V16", "f8", "S9"])
def test_indices_that_change_the_array(dtype):
    class Index:
        def __init__(self, array, size):
            self.array, self.size = array, size

        def __index__(self):
            self.array.resize(self.size, refcheck=False)
            return 700

    for size in (0, 701, 100000):
        a = np.zeros(1000, dtype)
        a[700:] = np.array([(7, 0.5)], "i8,f8").view("V16") if dtype == "V16" else 7
        want = a[700].tobytes()
        # The element is that of the array as it was before the index was looked at.
        x = a[Index(a, size)]
        # Whoever gets the memory next must not be seen in the element.
        others = [np.full(1000, 1.25, "c16") for _ in range(20)]
        assert x.tobytes() == want and len(others) == 20
        if dtype == "i8,f8":
            x["f0"] = 3
            assert x["f0"] == 3 and all((o == 1.25).all() for o in others)


def test_elements_that_change_the_array():
    class Last:
        def __init__(self, function):
            self.function = function

        def __del__(self):
            self.function()

    for assign in (
        lambda a: a.fill(3),
        lambda a: a.__setitem__(2, 1),
        lambda a: setattr(a, "flat", 5),
        lambda a: setattr(a, "flat", a),
        lambda a: a.resize(2, refcheck=False),
    ):
        for size in (1, 100000):
            a = np.empty(5, "O")
            box = [a]
            a[2] = Last(lambda box=box, size=size: [a.resize(size, refcheck=False) for a in box])
            a[4] = Last(lambda box=box: [a.fill(None) for a in box])
            assign(a)
            assert len(a.tolist()) == a.size
            box.clear()


def test_threads():
    shared = np.arange(1000)
    failures = []

    def work(seed):
        rng = random.Random(seed)
        for _ in range(300):
            i = rng.randrange(999)
            view = shared[i:]
            if int(view[0]) != i or view.base is not shared:
                failures.append(i)
            shared.flags.writeable = bool(i % 2)
            memoryview(shared).tolist()
            _ = shared.dtype, shared.view(Finalized)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not failures


# ----------------------------------------------------------------------------------------
# base objects


def test_circular_base():
    a, b = np.arange(4), np.arange(4)
    s = selftest()
    with pytest.raises(ValueError, match="Cannot create a circular NumPy array 'base' dependency"):
        s.set_base(a, a)
    s.set_base(a, b)
    assert a.base is b
    with pytest.raises(ValueError, match="Cannot set the NumPy array 'base' dependency more than once"):
        s.set_base(a, b)


def test_writeback():
    s = selftest()
    original = np.arange(3)
    copy = original.astype("f8")
    s.set_writeback_base(copy, original)
    assert copy.base is original and copy.flags.writebackifcopy and not original.flags.writeable
    copy[1] = 9
    assert s.resolve_writeback(copy) is True
    assert original.tolist() == [0, 9, 2] and original.flags.writeable
    assert copy.base is None and not copy.flags.writebackifcopy
    assert s.resolve_writeback(copy) is False

    s.set_writeback_base(copy, original)
    copy[1] = 5
    s.discard_writeback(copy)
    assert original.tolist() == [0, 9, 2] and original.flags.writeable and copy.base is None

    s.set_writeback_base(copy, original)
    copy.setflags(uic=False)
    assert copy.base is None and not copy.flags.writebackifcopy

    original.flags.writeable = False
    with pytest.raises(ValueError, match="WRITEBACKIFCOPY base is read-only"):
        s.set_writeback_base(copy, original)


def test_forgotten_writeback():
    s = selftest()
    original = np.arange(3)
    copy = original.copy()
    s.set_writeback_base(copy, original)
    copy[0] = 7
    with pytest.warns(RuntimeWarning, match="WRITEBACKIFCOPY detected in clearing of array"):
        del copy
    assert original.tolist() == [7, 1, 2] and original.flags.writeable


# ----------------------------------------------------------------------------------------
# random indices and shapes


def random_views(seed):
    import random

    rng = random.Random(seed)
    results = []
    for _ in range(60):
        shape = tuple(rng.randrange(0, 5) for _ in range(rng.randrange(0, 5)))
        size = 1
        for n in shape:
            size *= n
        kind = rng.choice(["i8", ">i2", "f4", "S3", "O", "i1,f8", "?"])
        if kind == "O":
            a = np.array(list(range(size)), "O").reshape(shape)
        elif kind == "i1,f8":
            a = np.zeros(size, kind).reshape(shape)
        else:
            a = np.arange(size).astype(kind).reshape(shape)
        for _ in range(rng.randrange(1, 5)):
            index = []
            for n in a.shape:
                what = rng.randrange(8)
                if what < 3:
                    bounds = [rng.choice([None, *range(-n - 2, n + 3)]) for _ in range(2)]
                    index.append(slice(*bounds, rng.choice([None, 1, 2, -1, -3])))
                elif what < 5:
                    index.append(rng.randrange(-n - (rng.random() < 0.05), max(n, 1)))
                elif what == 5:
                    index.append(None)
                elif what == 6 and ... not in index:
                    index.append(...)
            index = tuple(index) if len(index) != 1 or rng.random() < 0.5 else index[0]
            what = rng.randrange(6)
            try:
                if what < 3:
                    b = a[index]
                elif what == 3:
                    b = a.transpose(rng.sample(range(a.ndim), a.ndim))
                elif what == 4:
                    a[index] = rng.choice([7, 0])
                    b = a
                else:
                    b = a.reshape(rng.choice([(-1,), (1, -1), a.shape[::-1]]), order=rng.choice("CFA"))
            except (IndexError, ValueError, TypeError) as e:
                results.append((type(e).__name__, str(e)))
                continue
            if not hasattr(b, "ravel") or b.ndim == 0:
                results.append(b.item() if hasattr(b, "item") else b)
                break
            a = b
            results.append(a if rng.random() < 0.3 else (a.shape, a.tobytes("A") if kind != "O" else a.tolist()))
            buffer = memoryview(a)
            results.append((buffer.format, buffer.shape, buffer.strides, buffer.contiguous))
    return results


@pytest.mark.parametrize("seed", range(40))
def test_random_views(seed):
    same(random_views, seed)
