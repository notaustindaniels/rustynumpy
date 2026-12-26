# Reads freed memory. `nonzero` (like `any`, `all`, `count_nonzero` and `astype(bool)`) calls x.__bool__
# for each element of an array of objects while it walks over the memory.
import rustynumpy as np


class Truth:
    def __bool__(self):
        if box:
            try:
                box.pop().resize(0)
            except (ValueError, BufferError):
                pass  # The array is in use.
        return True


box = [np.array([Truth() for i in range(1000)], dtype=object)]
try:
    box[0].nonzero()
except RuntimeError:
    pass  # The number of true elements has changed.
print("ok")
