# Leak: a new object array is filled with None after `__array_finalize__` has seen it
# (array/ctors.rs, `fill_none`). What that has put into the array is overwritten, but not
# released.
import sys
import rustynumpy as np


class Filled(np.ndarray):
    def __array_finalize__(self, obj):
        self.fill(value)


class Value:
    pass


value = Value()
a = np.zeros(3, object).view(Filled)
before = sys.getrefcount(value)
for _ in range(100):
    Filled(3, object)
    np.empty_like(a)
    a.copy()
grown = sys.getrefcount(value) - before
assert grown == 0, f"{grown} references are left"
print("ok")
