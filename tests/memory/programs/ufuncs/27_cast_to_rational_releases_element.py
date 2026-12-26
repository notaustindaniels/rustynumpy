# Casts from object hand a borrowed element to the dtype's `setitem`. The one of `rational`
# uses the element twice: `__index__` releases it, then it is compared with the number.
import rustynumpy as np
from rustynumpy._core._rational_tests import rational


class A:
    def __index__(self):
        a[0] = None
        return 3

    def __eq__(self, other):
        return True


a = np.empty(1, object)
a[0] = A()
r = a.astype(rational)
assert r[0] == rational(3), r
print("ok")
