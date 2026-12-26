# Uses an object that was released: Python tries x == y first, then y == x, and compares the identity
# at last. The first `__eq__` removes both objects from the arrays, which held the only references.
import rustynumpy as np


class Item:
    __slots__ = ()

    def __eq__(self, other):
        a[0] = b[0] = None
        return NotImplemented


a = np.array([Item()], dtype=object)
b = np.array([Item()], dtype=object)
assert (a == b).tolist() == [False]
print("ok")
