# Writes behind the end of an array. An assignment from nested lists makes a view for each row if the
# array is a subclass, and Python code learns about it through `__array_finalize__`. The distance of the
# elements is taken from the row before the elements are converted, but its dtype is read again for each
# element: `__float__` makes that 24 bytes long, so that the last element gets 24 bytes instead of 8.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # Setting the dtype is deprecated.
rows = []


class Array(np.ndarray):
    def __array_finalize__(self, obj):
        rows.append(self)


class Number:
    def __float__(self):
        rows[-1].dtype = "V24"
        return 1.0


a = np.zeros(3 * 2).reshape(2, 3).view(Array)
try:
    a[...] = [[1.0, 2.0, 3.0], [1.0, Number(), b"x" * 24]]
except (TypeError, ValueError, RuntimeError):
    pass
print("ok")
