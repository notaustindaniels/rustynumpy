# Reads freed memory, without any callback or option. `resize` frees the memory of an array although a
# view uses it: the reference of the view and that of the call are the two that it always allows.
import rustynumpy as np

view = np.zeros(1000)[:]
try:
    view.base.resize(10)
except (ValueError, BufferError):
    pass  # The memory is in use.
assert view.tolist() == [0.0] * 1000
print("ok")
