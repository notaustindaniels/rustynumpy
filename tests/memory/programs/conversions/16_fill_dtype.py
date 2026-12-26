# Reads freed memory. `a.fill(x)` passes a reference to the dtype of the array to the conversion, which
# calls x.__int__. That exchanges the dtype of the array, so nothing keeps the old one alive.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # Setting the dtype is deprecated.
a = np.zeros(3, ">i4")


class Number:
    def __int__(self):
        a.dtype = "V4"
        return 1

    __index__ = __int__


try:
    a.fill(Number())
except (TypeError, ValueError, RuntimeError):
    pass
assert a.nbytes == 12
print("ok")
