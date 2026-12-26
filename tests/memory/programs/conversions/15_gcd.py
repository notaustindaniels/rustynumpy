# Uses an object that was released: np.gcd of objects tries math.gcd(x, y) first and then goes on with
# x and y itself. `__index__` removes both from the arrays, which held the only references.
import rustynumpy as np


class Item:
    __slots__ = ()

    def __index__(self):
        a[0] = b[0] = None
        raise TypeError

    def __abs__(self):
        return 1

    def __bool__(self):
        return False


a = np.array([Item()], dtype=object)
b = np.array([Item()], dtype=object)
try:
    np.gcd(a, b)
except TypeError:
    pass
print("ok")
