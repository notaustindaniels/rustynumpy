# Reads freed memory. `tofile` with a separator walks over the memory of the array and calls str() for
# each element, whose `__str__` shrinks the array.
import os
import rustynumpy as np


class Text:
    def __str__(self):
        if box:
            try:
                box.pop().resize(0)
            except (ValueError, BufferError):
                pass  # The array is in use.
        return "a"


box = [np.array([Text() for i in range(1000)], dtype=object)]
box[0].tofile(os.devnull, sep=" ")
print("ok")
