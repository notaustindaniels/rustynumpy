# Writes to freed memory. `a[5] = x` finds the address of the element, calls x.__float__, and stores
# the number at that address afterwards. Here `__float__` shrinks the array. The reference count that
# `resize` looks at does not show that an assignment is using the memory (refcheck is on).
import rustynumpy as np

box = [np.zeros(1000)]


class Number:
    def __float__(self):
        if box:
            try:
                box.pop().resize(0)
            except (ValueError, BufferError):
                pass  # The array is in use.
        return 1.0


box[0][5] = Number()
print("ok")
