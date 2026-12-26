# Memory: the same as 12 in `dtype.__setstate__`. It releases the old metadata in the middle
# of `sync_fields` (descr/mod.rs), which holds a reference to the data of the new dtype.
# A `__del__` in the metadata can replace that once more.
import rustynumpy as np


class Value:
    def __del__(self):
        d.__setstate__((4, "<", None, None, None, 8, 8, 0, {"second": 1}))


d = np.dtype("i8", metadata={"value": Value()})
d.__setstate__((4, "<", None, None, None, 8, 8, 0, {"first": 1}))
assert dict(d.metadata) in ({"first": 1}, {"second": 1}), d.metadata
assert d == np.dtype("i8")
print("ok")
