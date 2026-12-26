# np.dtype(('S', [('a', 'O')])) is a dtype for text of 8 bytes with a field that shows them as an
# object. The bytes that Python code puts there are then used as the address of an object.
# (NumPy refuses this for a base with a size, ('S8', ...), but not for one without.)
import rustynumpy as np

for base in 'S', ('S', 0), np.bytes_, 'U':
    try:
        dtype = np.dtype((base, [('a', 'O')]))
    except (TypeError, ValueError):
        continue  # the right answer
    a = np.array([b'AAAAAAAA'], 'S8').view(dtype) if not dtype.hasobject else None
    if a is not None:
        print(a['a'][0])  # the object at 0x4141414141414141
print('ok')
