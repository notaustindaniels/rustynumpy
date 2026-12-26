# `a.strides = ...` compares the new strides with the extent of the buffer under the array, measured from
# the address that the data had before the exporter's `__buffer__` was called. `__buffer__` can give the
# array other memory (array/getset.rs set_strides); then the strides reach far outside of it.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)
memory = bytearray(100000)

class Exporter:
    armed = False
    def __buffer__(self, flags):
        if Exporter.armed:
            Exporter.armed = False
            a.__setstate__((1, (20,), np.dtype("u1"), False, bytes(20)))
        return memoryview(memory)

a = np.ndarray((20,), "u1", buffer=Exporter())
Exporter.armed = True
try:
    a.strides = (1000,)
except (ValueError, RuntimeError, BufferError):
    pass
assert a.tolist() == [0] * 20
print("ok")
