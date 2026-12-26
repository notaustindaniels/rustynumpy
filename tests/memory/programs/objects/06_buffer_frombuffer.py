# np.frombuffer uses memory that is already freed if the exporter makes a new object for each request:
# it asks for the buffer, and releases it before the array is made (support/convert.rs borrow, buffer_arg).
import rustynumpy as np

class Exporter:
    def __buffer__(self, flags):
        return memoryview(bytearray(b"x" * 100000))

try:
    a = np.frombuffer(Exporter(), "u1")
except (ValueError, BufferError):
    pass
else:
    assert a[50000] == ord("x")
print("ok")
