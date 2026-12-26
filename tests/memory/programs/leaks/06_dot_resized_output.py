# Memory: `np.dot`, `matmul` of vectors, `vdot` and `correlate` make their output array,
# which runs `__array_finalize__` of a subclass, and then write the number of elements that
# they computed before (products.rs, `output`, `vdot`, `correlate_with`). The method can
# have made the array smaller. All other functions check this (`changed_by_finalize`).
import rustynumpy as np


class Sub(np.ndarray):
    def __array_finalize__(self, parent):
        if changes and self.size == 1000:
            self.resize(1, refcheck=False)


changes = False
a = np.ones((1000, 1000)).view(Sub)
b = np.ones(1000)
changes = True
try:
    result = np.dot(a, b)
    assert result.shape == (1000,), result
except ValueError as error:  # as `np.add(a, b)` says
    print(error)
print("ok")
