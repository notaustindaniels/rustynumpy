# Memory: `a[0] = value` first computes the address of the element and then calls
# `value.__float__` (index/mapping.rs -> array/element.rs, `setitem`). If that releases the
# memory of the array, the number is written into released memory.
import rustynumpy as np


class Value:
    def __float__(self):
        try:
            a.resize(0, refcheck=False)
        except ValueError as error:  # the array is in use
            print(error)
        return 1.0


a = np.zeros(1000)
try:
    a[0] = Value()
except (IndexError, ValueError) as error:
    print(error)
print("ok")
