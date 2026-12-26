# Writes behind the end of an array. As in 20_row_dtype.py, but `__float__` gives the row other memory
# for one element. The assignment takes the address from the row again for each element, but still
# believes that it has three.
import rustynumpy as np

rows = []


class Array(np.ndarray):
    def __array_finalize__(self, obj):
        rows.append(self)


class Number:
    def __float__(self):
        rows[-1].__setstate__((1, (1,), np.dtype(float), False, bytes(8)))
        return 1.0


a = np.zeros(3 * 2).reshape(2, 3).view(Array)
try:
    a[...] = [[1.0, 2.0, 3.0], [1.0, Number(), 3.0]]
except (TypeError, ValueError, RuntimeError):
    pass
print("ok")
