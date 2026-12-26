# A view reads freed memory after `v.base.resize(1)`, with the default refcheck=True.
# The check for other users of the memory (array/shape.rs, check_references) counts references to the
# array and allows two. Here one of them is the view that uses the memory.
import rustynumpy as np

v = np.arange(100000.0)[5:]
try:
    v.base.resize(1)
except (ValueError, BufferError):
    pass  # to refuse is right, and so is to keep the old memory for the view
assert v[50000] == 50005.0
print("ok")
