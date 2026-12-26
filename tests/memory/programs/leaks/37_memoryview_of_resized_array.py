# Memory: the same as 36 for a memoryview. `bytearray` counts its exports and refuses to be
# resized; the array does not know that it has lent out its memory (array/buffer.rs).
import rustynumpy as np

view = memoryview(np.arange(1000.0))
try:
    view.obj.resize(0)
except (BufferError, ValueError):
    print("refused")
assert bytes(view) == np.arange(1000.0).tobytes(), view[0]
print("ok")
