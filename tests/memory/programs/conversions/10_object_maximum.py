# Uses an object that was released. The loops for arrays of objects call Python code with the elements,
# but have no references to them. Here `__ge__` replaces both elements, so the array gives up the last
# references, and np.maximum then puts the dead object into its result (minimum, clip, max: the same).
import rustynumpy as np


class Item:
    def __ge__(self, other):
        a[0] = b[0] = None
        return True


a = np.array([Item()], dtype=object)
b = np.array([Item()], dtype=object)
result = np.maximum(a, b)
assert type(result[0]) is Item
print("ok")
