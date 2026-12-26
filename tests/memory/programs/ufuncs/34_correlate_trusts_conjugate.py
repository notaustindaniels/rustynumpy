# `np.correlate` calls the ufunc `conjugate` for a complex second argument and takes what
# comes back for an array of the same dtype and size. A subclass with `__array_ufunc__` can
# return anything: here 3 bytes, of which 48 are read in a release build (this build stops
# at the debug assertion in products/correlate.rs).
import rustynumpy as np


class Sub(np.ndarray):
    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        return np.ones(3, "i1")


v = np.ones(1000, "c16").view(Sub)
try:
    r = np.correlate(np.ones(1000, "c16"), v, "full")
    assert r[5] in (3, 6), r
except (ValueError, TypeError):
    pass  # refusing is right
print("ok")
