# Memory: the same as 26 for an object (not an address) as "data" in `__array_interface__`
# (array/interface.rs).
import rustynumpy as np


class Image:
    memory = bytearray(1000)
    __array_interface__ = {"data": memory, "shape": (1000,), "typestr": "|u1", "version": 3}


a = np.asarray(Image())
try:
    Image.memory.clear()
    assert not a.any(), a
except BufferError as error:
    print(error)
print("ok")
