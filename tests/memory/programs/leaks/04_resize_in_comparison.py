# Memory: the same as 03 in the code that searches. `__lt__` frees the memory of the array
# that `np.searchsorted` reads.
import rustynumpy as np


class Element:
    def __lt__(self, other):
        if a.size:
            a.resize(0, refcheck=False)
        return False


a = np.empty(1000, object)
a[:] = [Element() for _ in range(1000)]
try:
    result = np.searchsorted(a, Element())
    assert 0 <= result <= 1000, result
except (RuntimeError, TypeError, ValueError) as error:  # the array is in use
    print(error)
print("ok")
