# `resize` releases the elements it cuts off while the array still describes the old memory. A `__del__`
# that resizes the array again frees that memory under it (engine shape/resize.rs move_memory).
import rustynumpy as np

class Element:
    def __del__(self):
        if a.size != 5:
            a.resize(5, refcheck=False)

a = np.empty(1000, object)
a[...] = [Element() for _ in range(1000)]
try:
    a.resize(10, refcheck=False)
except (ValueError, RuntimeError, BufferError):
    pass
a.tolist()
print("ok")
