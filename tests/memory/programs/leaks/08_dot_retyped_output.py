# Memory: the same as 06 with another dtype. The loop writes numbers of 8 bytes into an
# array of 1-byte numbers with the strides of the latter. The debug build notices it
# (core/src/products.rs), a release build writes over its own results.
import rustynumpy as np


class Sub(np.ndarray):
    def __array_finalize__(self, parent):
        if changes and self.shape == (4,):
            self.dtype = "i1"


changes = False
a = np.eye(4).view(Sub)
b = np.arange(4.0)
changes = True
try:
    result = np.asarray(np.dot(a, b))
    assert result.dtype == float and result.tolist() == [0, 1, 2, 3], result
except ValueError as error:
    print(error)
print("ok")
