# `dot`, `matmul`, `inner`, `correlate` and the loops behind `@` multiply borrowed
# elements: `__mul__` empties both slots and returns NotImplemented, then Python calls
# `__rmul__` of the released second element.
import rustynumpy as np


class A:
    def __mul__(self, other):
        a[0] = b[0] = None
        return NotImplemented


class B:
    def __rmul__(self, other):
        return 42


a, b = np.empty(1, object), np.empty(1, object)
a[0], b[0] = A(), B()
r = np.dot(a, b)
assert r == 42, r
print("ok")
