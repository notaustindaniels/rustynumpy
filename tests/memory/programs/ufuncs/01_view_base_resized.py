# A view goes on using memory that its base has given back.
# `ndarray.resize` with its DEFAULT reference check refuses only more than two references.
# `b.base` has exactly two: the one of the view `b`, and the one on the stack. So the check
# passes, the memory is reallocated, and `b` reads (or writes) released memory.
import rustynumpy as np

b = np.arange(1000.0)[:]
try:
    b.base.resize(100000)
except (ValueError, BufferError):
    pass  # refusing is right
assert b.sum() == 499500.0, b.sum()
print("ok")
