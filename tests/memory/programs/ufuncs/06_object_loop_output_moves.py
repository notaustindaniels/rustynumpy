# An object loop calls `__add__` for each element, which moves the memory of the output.
# The loop goes on writing to the old place.
import rustynumpy as np


class A:
    def __add__(self, other):
        try:
            out.resize(1000000, refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right
        return 5


a = np.empty(1000, object)
a[:] = 1
a[0] = A()
out = np.empty(1000, object)
np.add(a, 1, out=out)
assert out[0] in (None, 5) and out[999] in (None, 2), out
print("ok")
