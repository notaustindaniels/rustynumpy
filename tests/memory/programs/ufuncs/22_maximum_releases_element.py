# `maximum` compares two borrowed elements and stores the greater one. The comparison
# releases them. (`minimum`, `fmax`, `fmin`, `clip`, `gcd` and `lcm` do the same.)
import rustynumpy as np


class A:
    def __ge__(self, other):
        a[0] = b[0] = None
        return False


a, b = np.empty(1, object), np.empty(1, object)
a[0], b[0] = A(), ["right"]
r = np.maximum(a, b)
assert r[0] == ["right"], r
print("ok")
