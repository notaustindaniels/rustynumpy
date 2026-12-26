# As 01_resize_view_base.py, with refcheck=False: the pattern of a buffer that grows in place while
# somebody still holds a view of its first version.
import rustynumpy as np

buffer = np.arange(100000.0)
view = buffer[:50000]
try:
    buffer.resize(1000000, refcheck=False)
except (ValueError, BufferError):
    pass
assert view.sum() == 1249975000.0
print("ok")
