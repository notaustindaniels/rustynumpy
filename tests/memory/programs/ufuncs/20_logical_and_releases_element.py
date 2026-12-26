# Object loops work with borrowed references. `logical_and` asks for the truth of the first
# element; its `__bool__` releases both elements; then a pointer to the released second one
# is stored in the result.
import rustynumpy as np


class A:
    def __bool__(self):
        a[0] = b[0] = None
        return True


a, b = np.empty(1, object), np.empty(1, object)
a[0], b[0] = A(), ["right"]
r = np.logical_and(a, b)
assert r[0] == ["right"], r
print("ok")
