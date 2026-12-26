# Uses an object that was released: `__float__` removes the object from the array and returns nonsense.
# The code that looks for the best error message then inspects the dead object.
import rustynumpy as np


class Item:
    __slots__ = ()

    def __float__(self):
        a[0] = None
        return "x"


a = np.array([Item()], dtype=object)
try:
    a.astype(float)
except TypeError:
    print("ok")
