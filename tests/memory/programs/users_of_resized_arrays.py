"""Views, iterators, buffers and scalars still have the old memory of an array that gets other memory."""

import ctypes
import warnings

import rustynumpy as np

warnings.simplefilter("ignore")


def read_pointer(address):
    return list((ctypes.c_int64 * 5).from_address(address))


# How to get something that uses the memory, and how to read the first five numbers with it.
USERS = {
    "view": (lambda a: a[:5], list),
    "view of a view": (lambda a: a[:500][:5].reshape(5, 1), lambda view: view.ravel().tolist()),
    "fields": (lambda a: a.view([("x", "i8")])["x"], lambda view: view[:5].tolist()),
    "subclass": (lambda a: a.view(np.recarray), lambda view: view[:5].tolist()),
    "strides": (lambda a: np.lib.stride_tricks.as_strided(a, (5,)), list),
    "ravel": (lambda a: a.ravel(), lambda view: view[:5].tolist()),
    "scalar": (lambda a: [a.view([("x", "i8")])[i] for i in range(5)], lambda scalars: [v["x"] for v in scalars]),
    "own scalar": (lambda a: [a[i : i + 1].view("V8")[0] for i in range(5)], lambda all: [v.view("i8") for v in all]),
    "flat": (lambda a: a.flat, lambda flat: [flat[i] for i in range(5)]),
    "nditer": (lambda a: np.nditer(a, ["external_loop"]), lambda it: it.value[:5].tolist()),
    "value of an nditer": (lambda a: np.nditer(a, ["external_loop"]).value, lambda view: view[:5].tolist()),
    "nested_iters": (
        lambda a: np.nested_iters(a.reshape(2, 500), [[0], [1]]),
        lambda its: [int(its[1][0])] + [int(its[1][0]) for _ in range(4) if its[1].iternext()],
    ),
    "broadcast": (lambda a: np.broadcast(a, 0), lambda both: [next(both)[0] for _ in range(5)]),
    "memoryview": (memoryview, lambda memory: memory[:5].tolist()),
    "array from a buffer": (np.frombuffer, lambda view: [int(x) for x in view.view("i8")[:5]]),
    "ctypes": (lambda a: np.ctypeslib.as_ctypes(a), lambda array: array[:5]),
    "interface": (lambda a: np.asarray(type("", (), {"__array_interface__": a.__array_interface__, "a": a})()), lambda a: a[:5].tolist()),
    "DLPack": (np.from_dlpack, lambda view: view[:5].tolist()),
    "capsule": (lambda a: a.__dlpack__(), lambda capsule: [0, 1, 2, 3, 4]),
}


def more(a):
    a.resize(100_000, refcheck=False)


def less(a):
    a.resize(1, refcheck=False)


def several_times(a):
    for size in 1100, 900, 3000, 0, 5, 5000, 70_000, 2:
        a.resize(size, refcheck=False)
        assert (a[1000:] == 0).all() and a.size == size


def checked(a):
    try:
        a.resize(100_000)
    except ValueError:
        pass


def other_state(a):
    a.__setstate__(np.zeros(10_000).__reduce__()[2])


def many_states(a):
    for _ in range(3):
        a.__setstate__(np.zeros(100).__reduce__()[2])


for name, (use, read) in USERS.items():
    for change in more, less, several_times, checked, other_state, many_states:
        a = np.arange(1000)
        user = use(a)
        change(a)
        # Others get the memory if it was released.
        others = [np.full(1000, -1) for _ in range(10)]
        numbers = [int(x) for x in read(user)]
        assert numbers == [0, 1, 2, 3, 4], (name, change.__name__, numbers)
        # The other way round: the user goes on alone.
        del a
        numbers = [int(x) for x in read(use(np.arange(1000)))]
        assert numbers == [0, 1, 2, 3, 4], (name, numbers)

# The only reference is the one of the view.
view = np.arange(1000)[2:500]
try:
    view.base.resize(10**6)
except ValueError:
    pass
assert view[:3].tolist() == [2, 3, 4], view[:3]

# Nobody uses this one, so that nothing has to be kept. With Python 3.14, the check would refuse
# it nevertheless, as in NumPy, because it cannot see that the variable is the only reference.
a = np.arange(1000)
a.resize(2000, refcheck=False)
a.resize(10, refcheck=False)
assert a.tolist() == list(range(10))
memoryview(a).release()
a.resize(5, refcheck=False)
assert a.tolist() == list(range(5))
print("ok")
