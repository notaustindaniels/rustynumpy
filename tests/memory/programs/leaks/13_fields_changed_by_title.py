# Memory: the same as 12 in `dtype.fields`, which makes a dict with names and titles as keys
# (descr/methods.rs, `fields_dict`). The `__hash__` of a title can assign `d.names`.
import rustynumpy as np


class Title:
    changed = True

    def __hash__(self):
        if not self.changed:
            self.changed = True
            d.names = ["x", "y"]
        return 5


title = Title()
fields = {"names": ["a", "b"], "formats": ["i4", "i4"], "titles": [title, "t"]}
d = np.dtype(fields)[["a", "b"]]  # The titles of a selection are keys.
title.changed = False
d.fields
title.changed = True
names, keys = d.names, list(d.fields)
assert all(name in keys for name in names), (names, keys)
print("ok")
