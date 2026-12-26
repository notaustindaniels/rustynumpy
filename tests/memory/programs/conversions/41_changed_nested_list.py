# Panics: "index out of bounds: the len is 2 but the index is 2". np.array finds the shape first and
# remembers the sequences; then it fills the array with their content. Here a list changes in between,
# from [[1, 1], [2]] to [[1, 1], [1, 1]] (`__array__` of a later element does that). The code that fills
# the array compares lengths, but then descends into the new list, one level deeper than the array
# has axes.
import rustynumpy as np


class Item:
    def __array__(self, dtype=None, copy=None):
        first[0] = [1, 1]
        return np.array(1)


first = [[1, 1], [2]]
try:
    np.array([first, [Item(), 3]], dtype=object)
except (RuntimeError, ValueError):
    pass  # "Inconsistent object during array creation? Content of sequences changed"
print("ok")
