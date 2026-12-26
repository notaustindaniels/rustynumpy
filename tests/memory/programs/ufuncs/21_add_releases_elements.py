# `a + b` with elements that release themselves: `__add__` empties both slots and returns
# NotImplemented, then Python calls `__radd__` of the released second element.
import rustynumpy as np


class A:
    def __add__(self, other):
        a[0] = b[0] = None
        return NotImplemented


class B:
    def __radd__(self, other):
        return "right"


a, b = np.empty(1, object), np.empty(1, object)
a[0], b[0] = A(), B()
r = np.add(a, b)
assert r[0] == "right", r
print("ok")
