# `reduceat` checks its indices, then reads them again from the caller's array while it
# works. `__add__` of an element has changed one in between.
import rustynumpy as np


class A:
    def __add__(self, other):
        indices[1] = 10**6
        return self


a = np.ones(10, object)
a[0] = A()
indices = np.array([0, 5, 7, 9])
try:
    r = np.add.reduceat(a, indices)
    assert r[0] is a[0] and r[1:].tolist() == [2, 2, 1], r
except IndexError:
    pass  # refusing is right as well
print("ok")
