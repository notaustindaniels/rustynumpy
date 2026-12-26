# Memory: `a.fill(value)` converts the value with a reference to the dtype of the array
# (array/convert.rs, `fill`: `slf.dtype()`). `__float__` can give the array another dtype.
# The old one is freed, but `setitem` still needs it to store the number.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")


class Value:
    def __float__(self):
        a.dtype = "<f8"
        return 1.0


a = np.zeros(3, ">f8")
a.fill(Value())
assert a.view(">f8").tolist() == [1, 1, 1] or a.view("<f8").tolist() == [1, 1, 1], a
print("ok")
