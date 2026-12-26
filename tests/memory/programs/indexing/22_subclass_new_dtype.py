# When a list is assigned to an array of a subclass, each element is stored with the current dtype of the array,
# but at an address that was worked out with the old strides. An element that changes the dtype makes this write
# far behind the end.
import warnings

import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

views = []


class Sub(np.ndarray):
    def __array_finalize__(self, obj):
        views.append(self)


class Changing:
    def __float__(self):
        for view in views:
            view.dtype = "S80"  # all ten elements in one
        return 1.0


a = np.zeros(10).view(Sub)
try:
    a[...] = [Changing()] + [1] * 9
except (ValueError, TypeError, RuntimeError):
    pass  # refusing it would be fine as well
print("ok")
