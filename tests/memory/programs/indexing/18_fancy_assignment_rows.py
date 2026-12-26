# As 10 and 11 for whole rows: a[i] = values checks all indices first, and reads them again 128 at a time while it
# copies.
import rustynumpy as np

i = np.arange(300)


class Changing:
    def change(self):
        i[-1] = 300  # one more than allowed
        return 1.0

    __float__ = __del__ = change


def convert():
    a = np.zeros((300, 2))
    values = np.ones((300, 2), object)
    values[0, 0] = Changing()
    return a, values


def replace():
    a = np.zeros((300, 2), object)
    a[0, 0] = Changing()
    return a, 5


for prepare in (convert, replace):
    a, values = prepare()
    i[...] = np.arange(300)
    try:
        a[i] = values
    except IndexError:
        pass  # this or the old indices are right
print("ok")
