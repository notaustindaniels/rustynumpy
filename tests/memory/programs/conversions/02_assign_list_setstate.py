# Writes to freed memory. `a[...] = [x, x, ...]` keeps the address of the array's memory while it calls
# x.__float__ for each element, and `__setstate__` gives the array other memory in between.
import rustynumpy as np

a = np.zeros(1000)


class Number:
    def __float__(self):
        try:
            a.__setstate__((1, (1,), np.dtype(float), False, bytes(8)))
        except (ValueError, BufferError):
            pass  # The array is in use.
        return 1.0


a[...] = [Number()] * 1000
assert a.shape in ((1,), (1000,))
print("ok")
