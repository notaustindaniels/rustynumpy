# a[i, j] = values checks all indices first and reads them again when it copies. In between a value is converted,
# which runs Python code that changes them.
import rustynumpy as np

a = np.zeros((3, 3))
i = np.arange(3)


class Changing:
    def __float__(self):
        i[...] = 3  # one more than allowed
        return 1.0


try:
    a[i, i] = np.array([1.0, Changing(), 2.0], object)
except IndexError:
    pass  # this or the old indices are right
print("ok")
