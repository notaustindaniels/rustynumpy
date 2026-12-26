# The same for the object under "data" of an `__array_interface__` (array/interface.rs interface_memory).
import rustynumpy as np

class Exporter:
    def __init__(self):
        self.memory = bytearray(b"x" * 100000)
        self.__array_interface__ = {"version": 3, "typestr": "|u1", "shape": (100000,), "data": self.memory}

exporter = Exporter()
a = np.asarray(exporter)
try:
    exporter.memory.clear()
except BufferError:
    pass
assert a[50000] == ord("x")
print("ok")
