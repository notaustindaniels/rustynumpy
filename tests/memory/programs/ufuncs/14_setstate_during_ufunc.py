# `ndarray.__setstate__` releases the memory of an array that a ufunc is working on.
import rustynumpy as np

a = np.ones(1000)


class X:
    def __array__(self, dtype=None, copy=None):
        try:
            a.__setstate__((1, (5,), np.dtype("f8"), False, bytes(40)))
        except (ValueError, BufferError):
            pass  # refusing is right
        return np.ones(1000)


try:
    r = np.add(a, X())
    assert r.shape == (1000,) and (r == 2).all(), r
except ValueError:
    pass  # the new shape does not broadcast
print("ok")
