# An empty sub-array with fields and an item size of 800 bytes. The array for the result has room for
# shape x base (nothing), but its elements are written with 800 bytes each: a write behind the
# allocation. The same in np.array(x, dtype), np.fromiter, ndarray.astype(..., order='F') and others.
import rustynumpy as np

try:
    block = np.dtype((np.dtype((np.dtype(('i4', 0)), 800)), [('a', 'S800')]))
except (TypeError, ValueError):
    print('ok')  # refusing such a dtype would do as well
else:
    for make in (lambda: np.arange(3).astype(block), lambda: np.array(5, block)):
        try:
            a = make()
        except (TypeError, ValueError):
            pass
        else:
            assert a.dtype == np.int32 and a.size == 0
    print('ok')
