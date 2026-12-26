# As 30, reading past the end of an operand: `b` gets another shape while the result of
# `np.dot(a, b)` is created.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # setting a shape is deprecated


class Sub(np.ndarray):
    def __array_finalize__(self, obj):
        if self.shape == (10, 1000):
            b.shape = (1, 100000)


a = np.ones((10, 100)).view(Sub)
b = np.ones((100, 1000))
try:
    r = np.dot(a, b)
    assert r.shape == (10, 1000) and (r == 100).all(), r
except ValueError:
    pass  # refusing is right as well
print("ok")
