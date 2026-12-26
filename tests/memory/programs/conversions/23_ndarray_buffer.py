# Reads freed memory. An array on the memory of a bytearray does not tell it that its memory is in use:
# the buffer is released as soon as its address is known. np.asarray and np.frombuffer do this right:
# bytearray.clear raises "BufferError: Existing exports of data" then.
import rustynumpy as np

data = bytearray(100_000)
a = np.ndarray(100_000, "u1", buffer=data)
try:
    data.clear()
except BufferError:
    pass
assert a.sum() == 0
print("ok")
