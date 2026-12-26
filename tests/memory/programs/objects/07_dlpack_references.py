# register_dlpack_dtype takes a dtype with references, and even the code of int64 (0, 64). Then
# from_dlpack(object array) is a writeable array of the addresses (array/dlpack.rs register_dtype).
import rustynumpy as np

a = np.array([1, 2, 3], object)
try:
    np.dtypes.register_dlpack_dtype((0, 64), np.dtype("O"))
    b = np.from_dlpack(a)
    b[0] = 0x4141414141414141
except (TypeError, ValueError, BufferError, OverflowError):
    pass
assert a.tolist() == [1, 2, 3]
print("ok")
