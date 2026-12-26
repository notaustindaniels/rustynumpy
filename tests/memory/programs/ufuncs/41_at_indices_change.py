# `ufunc.at` checks its indices, then reads them again from the caller's array while it
# works. `__add__` of an element has changed one in between.
import rustynumpy as np


class A:
    def __add__(self, other):
        indices[1] = 10**6
        return "done"


a = np.array([A(), A(), A()], object)
indices = np.array([0, 1, 2])
try:
    np.add.at(a, indices, 1)
    assert a.tolist() == ["done"] * 3, a
except IndexError:
    pass  # refusing is right as well
print("ok")
