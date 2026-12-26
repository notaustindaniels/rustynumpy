# `ndarray.__setstate__` replaces the memory of an array without asking whether a view uses
# it. The view then reads released memory.
import rustynumpy as np

a = np.ones(1000)
b = a[:]
try:
    a.__setstate__((1, (5,), np.dtype("f8"), False, bytes(40)))
except (ValueError, BufferError):
    pass  # refusing is right
assert b.sum() == 1000, b.sum()
print("ok")
