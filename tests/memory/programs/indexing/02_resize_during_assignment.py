# An element of a list that is being assigned resizes the array (refcheck is on). The remaining elements are
# written to the memory that was freed.
import rustynumpy as np

arrays = [np.zeros(1000)]


class Resizing:
    def __float__(self):
        try:
            arrays.pop().resize(10**6)
        except ValueError:
            pass  # refusing it is right
        return 1.0


try:
    arrays[0][...] = [Resizing()] + [2.0] * 999
except ValueError:
    pass
print("ok")
