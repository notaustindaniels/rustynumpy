# Memory: `a.resize(..., refcheck=False)` frees the memory of an array at once, even if a
# loop of the engine is reading it. The method of an element can call it. (Without
# `refcheck=False` it is refused only because of the reference count.)
#
# Every function that calls Python for the elements of an object array is affected: ufuncs,
# products, einsum, sorting, searching, `nonzero`, `take`, `astype`, `tofile`, iterators.
import rustynumpy as np


class Element:
    def __add__(self, other):
        if a.size:
            a.resize(0, refcheck=False)
        return 1


a = np.empty(1000, object)
a[:] = [Element() for _ in range(1000)]
try:
    result = a + 1
    assert result.shape == (1000,) and all(x == 1 for x in result.tolist()), result
except (RuntimeError, TypeError, ValueError) as error:  # the array is in use
    print(error)
print("ok")
