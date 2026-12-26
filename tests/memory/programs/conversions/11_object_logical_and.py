# Uses an object that was released: np.logical_and evaluates bool(x) and then returns x or y, without
# having references to them (`Item.__bool__` removes both from the arrays).
import rustynumpy as np


class Item:
    def __bool__(self):
        a[0] = b[0] = None
        return True


a = np.array([Item()], dtype=object)
b = np.array([Item()], dtype=object)
result = np.logical_and(a, b)
assert type(result[0]) is Item
print("ok")
