# Memory: the same as 06 in `np.correlate` and `np.convolve`.
import rustynumpy as np


class Sub(np.ndarray):
    def __array_finalize__(self, parent):
        if changes and self.size == 1000:
            self.resize(1, refcheck=False)


changes = False
a = np.ones(1000).view(Sub)
b = np.ones(3)
changes = True
try:
    result = np.correlate(a, b, "same")
    assert result.shape == (1000,)
except ValueError as error:
    print(error)
print("ok")
