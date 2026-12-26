# Memory: the loops over object arrays lend the elements to Python without a reference of
# their own (object_ops.rs, `borrow`). If the method of an element drops the reference that
# the array holds, the element is freed while its method or the interpreter still uses it.
#
# Here `__add__` empties the array and returns NotImplemented. The interpreter then calls
# `__radd__` of the other operand with an object that was released.
import rustynumpy as np


class A:
    name = "an element"

    def __add__(self, other):
        a[0] = None
        return NotImplemented


class B:
    def __radd__(self, other):
        return other.name + " is alive"


a = np.empty(1, object)
a[0] = A()
b = np.empty(1, object)
b[0] = B()
result = a + b
assert result[0] == "an element is alive", result
print("ok")
