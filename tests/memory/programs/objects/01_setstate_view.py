# `__setstate__` gives an array new memory and frees the old one, no matter who uses it: here a view.
# (array/pickle.rs setstate, swap_contents). During an assignment, a value can do the same.
import rustynumpy as np

a = np.arange(100000.0)
v = a[5:]
try:
    a.__setstate__((1, (1,), np.dtype("f8"), False, bytes(8)))
except (ValueError, BufferError):
    pass
assert v[50000] == 50005.0
print("ok")
