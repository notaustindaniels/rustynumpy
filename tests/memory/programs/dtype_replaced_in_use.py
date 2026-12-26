"""An array or a dtype gets another dtype, names or metadata while an operation uses the old ones."""

import gc
import warnings

import rustynumpy as np

warnings.simplefilter("ignore")


# The dtype of the array that a value is converted for.
class Value:
    def __float__(self):
        a.dtype = "<f8"
        return 1.0

    def __index__(self):
        a.dtype = "V8"
        return 1

    def __str__(self):
        a.dtype = "S4"
        return "text"


for dtype in ">f8", ">i8", "<i8", "U1", "S8", "(2,)>f4":
    for store in (
        lambda: a.fill(Value()),
        lambda: a.__setitem__(1, Value()),
        lambda: a.__setitem__(..., [Value(), 2, 3]),
        lambda: a.__setitem__([0, 2], [Value(), Value()]),
        lambda: a.flat.__setitem__(slice(None), [Value(), 2, 3]),
        lambda: np.putmask(a, [True, False, True], [Value(), 2, 3]),
        lambda: a.searchsorted(Value()),
        lambda: a.clip(Value(), Value()),
    ):
        a = np.zeros(3, dtype)
        try:
            store()
        except (TypeError, ValueError):
            pass
        assert a.nbytes == np.zeros(3, dtype).nbytes
        a.tolist()


# Titles of fields can be any objects. They are compared together with the dtypes, and they are keys
# of `dtype.fields`.
class Title:
    is_quiet = True

    def rename(self):
        if not self.is_quiet:
            self.is_quiet = True
            for dtype in dtypes:
                dtype.names = [name + "x" for name in dtype.names]

    def __eq__(self, other):
        self.rename()
        return True

    def __hash__(self):
        self.rename()
        return 5


def make():
    titles = [Title(), Title(), "a title"]
    # The titles are keys of a selection, which has not made its `fields` yet.
    return np.dtype({"names": ["a", "b", "c"], "formats": ["i4"] * 3, "titles": titles})[["a", "b", "c"]], titles


for use in (
    lambda x, y: x == y,
    lambda x, y: x != y,
    lambda x, y: hash(x),
    lambda x, y: repr(x),
    lambda x, y: x.fields,
    lambda x, y: x["a"],
    lambda x, y: np.can_cast(x, y, "equiv"),
    lambda x, y: np.can_cast(x, y),
    lambda x, y: np.promote_types(x, y),
    lambda x, y: np.zeros(3, x).astype(y),
    lambda x, y: np.zeros(3, x).view(y),
    lambda x, y: np.array(np.zeros(3, x), y),
    lambda x, y: np.zeros(3, x) == np.zeros(3, y),
    lambda x, y: np.zeros(3, x).copy()[["a", "b"]],
    lambda x, y: np.concatenate([np.zeros(3, x), np.zeros(3, y)]),
    lambda x, y: np.zeros(3, x).__setitem__(0, (1, 2, 3)),
    lambda x, y: x.__reduce__(),
):
    (first, titles), (second, others) = make(), make()
    dtypes = first, second
    for title in titles[:2] + others[:2]:
        title.is_quiet = False
    try:
        use(first, second)
    except (KeyError, TypeError, ValueError):
        pass
    for title in titles[:2] + others[:2]:
        title.is_quiet = True
    for dtype in dtypes:
        assert len(dtype.names) == 3 and dtype.itemsize == 12 and dtype[1] == np.int32, dtype.names
        assert all(name in dtype.fields for name in dtype.names), (dtype.names, dtype.fields)


# What is released first can change the dtype again.
class Finalizer:
    def __del__(self):
        dtype.__setstate__((3, "|", None, ("b",), {"b": (np.dtype("i1"), 0)}, 8, 1, 0))


dtype = np.dtype("V8", False, True)
for _ in range(3):
    dtype.__setstate__((4, "|", None, ("a",), {"a": (np.dtype("i8"), 0)}, 8, 1, 0, {"x": Finalizer()}))
(name,) = dtype.names
assert dtype.itemsize == 8 and dtype[name].itemsize == {"a": 8, "b": 1}[name]


# A title that asks for `fields` while they are being made.
class Asking:
    is_asking = False

    def __hash__(self):
        if self.is_asking:
            self.is_asking = False
            dtype.fields
        return 5


gc.collect()
before = len(gc.get_objects())
for _ in range(1000):
    title = Asking()
    dtype = np.dtype({"names": ["a"], "formats": ["i4"], "titles": [title]})[["a"]]
    title.is_asking = True
    dtype.fields
gc.collect()
added = len(gc.get_objects()) - before
assert added < 100, f"{added} objects are left"
print("ok")
