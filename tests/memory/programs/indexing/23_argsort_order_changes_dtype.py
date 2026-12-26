# argsort(order=...) and argpartition(kth) take the dtype of the array first, convert the next argument, which
# can run Python code that changes the dtype, and then take the strides. Old dtype and new strides do not fit.
import warnings

import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

a = np.zeros(1000, [("x", "f8")])


class Order(list):
    def __iter__(self):
        a.dtype = "u1"
        return iter(["x"])


b = np.zeros(1000)


class Kth:
    def __array__(self, dtype=None, copy=None):
        b.dtype = "u1"
        return np.array(3)


for sort in (lambda: b.argpartition(Kth()), lambda: a.argsort(order=Order(["x"]))):
    try:
        result = sort()
    except (ValueError, TypeError, RuntimeError):
        continue  # refusing it would be fine as well
    assert sorted(result.tolist()) == list(range(result.size)) and result.size in (1000, 8000)
print("ok")
