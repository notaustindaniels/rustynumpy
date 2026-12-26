# Reads freed memory, without any callback. `__setstate__` frees the memory of an array although a view
# still uses it. It does not even look at the reference count, as `resize` does.
import rustynumpy as np

a = np.zeros(1000)
view = a[:]
try:
    a.__setstate__((1, (1,), np.dtype(float), False, bytes(8)))
except (ValueError, BufferError):
    pass  # The memory is in use.
assert view.tolist() == [0.0] * 1000
print("ok")
