# As 32, but the dtype of the first array changes. The debug assertion in the engine
# (products/correlate.rs) finds it here; a release build has no check and reads 8 bytes
# for each element of 1 byte.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # setting a dtype is deprecated
a = np.ones(100000)


class V:
    calls = 0

    def __array__(self, dtype=None, copy=None):
        V.calls += 1
        if V.calls == 2:  # the first call is for the dtype
            a.dtype = "i1"
        return np.ones(3)


try:
    r = np.correlate(a, V(), "full")
    assert r.shape == (100002,) and r[5] == 3, r
except (ValueError, TypeError):
    pass  # refusing is right as well
print("ok")
