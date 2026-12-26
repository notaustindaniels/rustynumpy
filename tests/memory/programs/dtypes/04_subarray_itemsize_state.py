# A state made by hand: a sub-array of two S3 with an item size of 8 instead of 6. __setstate__ takes
# it. The array of the result has room for 3 x 6 bytes, but 3 x 8 are written.
import rustynumpy as np

dtype = np.dtype('f8', False, True)
try:
    dtype.__setstate__((3, '=', (np.dtype('S3'), (2,)), ('a',), {'a': (np.dtype('c8'), 0)}, 8, 1, 0))
except (TypeError, ValueError):
    print('ok')  # the right answer
else:
    a = np.arange(300.0).astype(dtype)
    assert a.dtype == 'S3' and a.shape == (300, 2)
    print('ok')
