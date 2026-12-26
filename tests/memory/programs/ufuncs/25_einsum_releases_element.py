# `einsum` multiplies borrowed elements (`element()` in einsum/kernels.rs), as 24.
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
r = np._core.multiarray.c_einsum("i,i->i", a, b)
assert r[0] == 42, r
print("ok")
