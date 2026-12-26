# As 16 without a thread: the addition of two objects changes the indices of the segments that follow.
import rustynumpy as np

i = np.array([0, 2, 4])


class Changing:
    def __add__(self, other):
        i[...] = 6  # one more than allowed
        return self


a = np.empty(6, object)
a[...] = [Changing() for _ in range(6)]
try:
    result = np.add.reduceat(a, i)
except IndexError:
    pass  # this or the old indices are right
else:
    assert all(type(x) is Changing for x in result), result
print("ok")
