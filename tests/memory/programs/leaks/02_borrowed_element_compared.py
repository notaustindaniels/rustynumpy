# Memory: the same as 01, seen in Rust code instead of the interpreter. `np.maximum` asks
# `x >= y` and then returns one of the two. `__ge__` drops the only reference to `x`, so
# the loop takes a new reference to an object that was released.
import rustynumpy as np


class A:
    name = "an element"

    def __ge__(self, other):
        a[0] = None
        return True


a = np.empty(1, object)
a[0] = A()
b = np.empty(1, object)
b[0] = 5
result = np.maximum(a, b)
assert result[0].name == "an element", result
print("ok")
