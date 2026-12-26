# np.dtype((('i4', 0), 64)) is an empty sub-array of i4 that has 64 bytes: NumPy takes the number for
# an item size, because the dtype ('i4', (0,)) has none. An array of it gets memory for shape x base
# (here nothing), but np.fromfile fills count x itemsize bytes: a write behind the allocation.
import rustynumpy as np

try:
    block = np.dtype((np.dtype(('i4', 0)), 64))
except (TypeError, ValueError):
    print('ok')  # refusing such a dtype would do as well
else:
    a = np.fromfile('/dev/zero', block, 3)
    assert a.dtype == np.int32 and a.size == 0
    print('ok')
