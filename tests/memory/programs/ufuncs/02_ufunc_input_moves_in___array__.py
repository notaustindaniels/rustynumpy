# A ufunc remembers the address of its first input and converts the second one afterwards,
# which runs Python code. That code moves the memory of the first input.
import rustynumpy as np

a = np.ones(1000)


class X:
    def __array__(self, dtype=None, copy=None):
        try:
            a.resize(100000, refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right
        return np.ones(1000)


try:
    r = np.add(a, X())
    assert r.shape == (1000,) and (r == 2).all(), r
except ValueError:
    pass  # the new shape does not broadcast
print("ok")
