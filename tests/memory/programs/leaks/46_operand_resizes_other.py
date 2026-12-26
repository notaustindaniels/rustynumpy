# Memory: `a + other` takes the address of the elements of `a` and then asks `other.__array__`
# for the second operand (ufunc/call.rs). If that releases the memory of `a`, the addition
# reads released memory. The same happens in comparisons, `np.where`, `a.max(initial=other)`
# and many more.
import rustynumpy as np


class Other:
    def __array__(self, dtype=None, copy=None):
        try:
            a.resize(0, refcheck=False)
        except ValueError as error:  # the array is in use
            print(error)
        return np.ones(1000)


a = np.ones(1000)
try:
    result = np.add(a, Other())
    assert result.shape == (1000,) and (result == 2).all(), result
except (RuntimeError, ValueError) as error:
    print(error)
print("ok")
