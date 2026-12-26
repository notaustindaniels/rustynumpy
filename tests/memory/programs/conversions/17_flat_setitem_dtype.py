# Reads freed memory. The same as with `fill`: `a.flat[0] = x` uses the dtype of the array after
# x.__int__ has exchanged it.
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
    a.flat[0] = Number()
except (TypeError, ValueError, RuntimeError):
    pass
assert a.nbytes == 12
print("ok")
