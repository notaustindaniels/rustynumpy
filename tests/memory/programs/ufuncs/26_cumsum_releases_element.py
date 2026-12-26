# `cumsum` and the other accumulations and reductions add borrowed elements, as 21.
import rustynumpy as np


class A:
    def __add__(self, other):
        a[1] = None
        return NotImplemented


class B:
    def __radd__(self, other):
        return "right"


a = np.empty(2, object)
a[0], a[1] = A(), B()
r = np.add.accumulate(a)
assert r[1] == "right", r
print("ok")
