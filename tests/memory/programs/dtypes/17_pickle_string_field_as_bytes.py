# The same for a field of a StringDType, whose elements hold the address and the length of the text:
# this one shows 100 bytes at the address 0x1000.
import rustynumpy as np, struct

dtype = np.dtype('V16', False, True)
try:
    dtype.__setstate__((3, '|', None, ('a',), {'a': (np.dtypes.StringDType(), 0)}, 16, 8, 0))
    array = np.zeros(1, 'V16')
    array.__setstate__((1, (1,), dtype, False, struct.pack('<QQ', 0x1000, 0x40 << 56 | 100)))
except (TypeError, ValueError, RuntimeError):
    print('ok')  # the right answer
else:
    print(array['a'][0])
    print('ok')
