# Memory: the same as 03 with `ndarray.__setstate__`, which gives the array other memory
# and frees the old one while a loop writes its results there.
import rustynumpy as np


class Element:
    def __float__(self):
        if a.size:
            a.__setstate__((1, (0,), np.dtype(float), False, b""))
        return 1.0


a = np.zeros(1000)
b = np.empty(1000, object)
b[:] = [Element() for _ in range(1000)]
try:
    a[:] = b
except (RuntimeError, ValueError) as error:  # the array is in use
    print(error)
print("ok")
