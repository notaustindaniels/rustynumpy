# Leak: `dtype.fields` fills a cache (descr/methods.rs, `fields_dict`). The `__hash__` of a
# title can ask for `d.fields` as well. The inner call fills the cache, and the outer one
# writes over it without releasing the dict that is there: every call leaves a dict behind.
import gc
import rustynumpy as np


class Title:
    look = False

    def __hash__(self):
        if self.look:
            self.look = False
            d.fields
        return 5


gc.collect()
before = len(gc.get_objects())
for _ in range(1000):
    title = Title()
    d = np.dtype({"names": ["a"], "formats": ["i4"], "titles": [title]})[["a"]]
    title.look = True
    d.fields
gc.collect()
added = len(gc.get_objects()) - before
assert added < 100, f"{added} objects are left"
print("ok")
