# Memory: for complex numbers, `np.correlate` replaces its second operand by what
# `np.conjugate(v)` returns (products.rs, `correlate_with`). The `__array_ufunc__` of a
# subclass can return anything there, for example an array with other dtype. The loop then
# reads 16 bytes for each element of 1 byte.
import rustynumpy as np


class Sub(np.ndarray):
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return np.zeros(1000, "i1")


v = np.ones(1000, complex).view(Sub)
a = np.ones(1000, complex)
try:
    result = np.correlate(a, v)
    assert result.shape == (1,) and result[0] in (0, 1000), result
except (TypeError, ValueError) as error:
    print(error)
print("ok")
