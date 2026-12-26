# Text of code points has 4 bytes for each, but np.dtype(('U', fields)) takes the size of the
# fields, whatever it is, and so do states made by hand. The kernels for text then make slices of
# u32 from addresses that are no multiple of 4.
import rustynumpy as np

dtypes = []
try:
    dtypes.append(np.dtype(('U', [('a', 'V6')])))
except (TypeError, ValueError):
    pass  # the right answer
try:
    dtype = np.dtype('U1', False, True)
    dtype.__setstate__((3, '<', None, None, None, 6, 4, 0))
    dtypes.append(dtype)
except (TypeError, ValueError):
    pass  # the right answer
for dtype in dtypes:
    a = np.zeros(3, dtype)
    for use in np.strings.str_len, np.strings.upper, lambda a: a == a, lambda a: a + a:
        assert len(use(a)) == 3
print('ok')
