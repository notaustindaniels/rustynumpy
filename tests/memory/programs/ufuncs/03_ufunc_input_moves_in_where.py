# As 02, by way of the `where` argument, which is converted after the inputs.
import rustynumpy as np

a = np.ones(1000)


class Where:
    def __array__(self, dtype=None, copy=None):
        try:
            a.resize(100000, refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right
        return np.ones(1000, bool)


try:
    r = np.add(a, 1.0, where=Where(), out=np.zeros(1000))
    assert (r == 2).all(), r
except ValueError:
    pass  # the new shape does not broadcast
print("ok")
