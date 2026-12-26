# Reads freed memory. `resize` releases the elements that do not fit any more before it changes the
# memory and the shape. `__del__` of such an element calls `resize` again, and the outer call goes on
# with the elements in the memory that the inner call has freed.
import rustynumpy as np

calls = []


class Item:
    def __del__(self):
        if len(calls) < 5:
            calls.append(1)
            try:
                a.resize(1, refcheck=False)
            except (ValueError, RuntimeError):
                pass  # The array is being resized.


a = np.array([Item() for i in range(100)], dtype=object)
a.resize(50, refcheck=False)
assert len(a) in (1, 50)
print("ok")
