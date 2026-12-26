# `correlate` converts its first argument to a vector (which is the caller's own array, not
# a copy), then the second one, whose `__array__` gives the first one two dimensions. The
# calculation takes the number of elements and the stride from different axes and reads far
# outside.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # setting a shape is deprecated
a = np.ones(100000)


class V:
    calls = 0

    def __array__(self, dtype=None, copy=None):
        V.calls += 1
        if V.calls == 2:  # the first call is for the dtype
            a.shape = (2, 50000)
        return np.ones(3)


try:
    r = np.correlate(a, V(), "full")
    assert r.shape == (100002,) and r[5] == 3, r
except ValueError:
    pass  # refusing is right as well
print("ok")
