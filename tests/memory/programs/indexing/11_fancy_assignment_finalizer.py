# As 10, but here it is the finalizer of an element that is replaced which changes the indices.
import rustynumpy as np

a = np.empty((300, 1), object)
i, j = np.arange(300), np.zeros(300, int)


class Changing:
    def __del__(self):
        i[299] = 300  # one more than allowed


a[0, 0] = Changing()
try:
    a[i, j] = 5
except IndexError:
    pass  # this or the old indices are right
print("ok")
