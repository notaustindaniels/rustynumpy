# ufunc.at checks all indices first and reads them again when it needs them. The addition runs Python code, which
# changes them.
import rustynumpy as np

a = np.zeros(3, object)
i = np.arange(3)


class Changing:
    def __radd__(self, other):
        i[...] = 3  # one more than allowed
        return 1


try:
    np.add.at(a, i, np.array([Changing(), 1, 1], object))
except IndexError:
    pass  # this or the old indices are right
print("ok")
