# byteswap() of a structured array panics if one of the fields is text without characters, 'U' or
# 'U0', as in dtypes written without thinking of a length. The loop over the bytes of such a field
# has a step of 0.
import rustynumpy as np

a = np.array([('', 5)], [('name', 'U'), ('x', 'i8')])
try:
    swapped = a.byteswap()
    assert swapped['x'][0] == 5 << 56 and a[0].byteswap()['x'] == 5 << 56
    print('ok')
except BaseException as error:
    print(type(error).__name__, error)
    raise SystemExit(1)
