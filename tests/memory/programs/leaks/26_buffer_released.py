# Memory: `np.ndarray(..., buffer=obj)` asks for the buffer of an object, takes the address and
# gives the buffer back at once (support/convert.rs, `buffer_arg`). Then the object does not
# know that its memory is in use. `np.frombuffer` does it right.
import rustynumpy as np

memory = bytearray(1000)
a = np.ndarray(1000, "u1", memory)
try:
    memory.clear()
    assert not a.any(), a
except BufferError as error:
    print(error)
print("ok")
