# `__setstate__` uses the memory of the bytes object it gets, and makes the array writeable. Writing to the
# array changes the immutable bytes object of the caller (array/pickle.rs setstate).
import rustynumpy as np

content = bytes(2000)
a = np.empty(0, "u1")
a.__setstate__((1, (2000,), np.dtype("u1"), False, content))
try:
    a[0] = 65
except ValueError:
    pass
assert content == bytes(2000)
print("ok")
