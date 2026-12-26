# The same with a state that has an object field: the bytes of an existing array become addresses of
# objects.
import rustynumpy as np

a = np.array([b'AAAAAAAA'], 'V8')
try:
    a.dtype.__setstate__((3, '|', None, ('a',), {'a': (np.dtype('O'), 0)}, 8, 1, 63))
except (TypeError, ValueError, RuntimeError):
    pass  # the right answer
else:
    print(a['a'][0])  # the object at 0x4141414141414141
print('ok')
