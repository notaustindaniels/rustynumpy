# Memory: the same as 11 without arrays. Dtypes are compared through references into the
# dtype object (`DescrMethods::dtype`). Titles can be any object, whose `__eq__` can assign
# `d.names`. That frees the list of fields which `cast_info` is walking through.
import rustynumpy as np


class Title:
    def __eq__(self, other):
        d.names = ["x", "y"]
        return False


def make(title):
    return np.dtype({"names": ["a", "b"], "formats": ["i4", "i4"], "titles": [title, "t"]})


d = make(Title())
assert (d == make(5)) in (True, False)
assert d.names == ("x", "y")
print("ok")
