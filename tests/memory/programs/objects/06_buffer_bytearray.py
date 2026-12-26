# An array over a bytearray reads freed memory after `clear()`: `np.ndarray(buffer=...)` releases the buffer
# at once instead of holding it as long as the array uses the memory (support/convert.rs memory_of).
import rustynumpy as np

memory = bytearray(b"x" * 100000)
a = np.ndarray(100000, "u1", buffer=memory)
try:
    memory.clear()
except BufferError:
    pass
assert a[50000] == ord("x")
print("ok")
