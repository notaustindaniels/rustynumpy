# Reads freed memory. The `data` of an `__array_interface__` may be an object with a buffer. The array
# does not tell this object either that its memory is in use.
import rustynumpy as np


class Data:
    data = bytearray(100_000)
    __array_interface__ = {"version": 3, "shape": (100_000,), "typestr": "|u1", "data": data}


a = np.asarray(Data())
try:
    Data.data.clear()
except BufferError:
    pass
assert a.sum() == 0
print("ok")
