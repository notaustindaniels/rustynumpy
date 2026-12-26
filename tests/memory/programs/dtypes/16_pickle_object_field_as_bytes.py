# Whether the elements in a pickle are a list or raw bytes is decided by a flag (LIST_PICKLE), and the
# flags of a dtype come from its state. In a state made by hand an object field can come without the
# flag: then raw bytes become the addresses of objects, for scalars and for arrays.
import rustynumpy as np

O = np.dtype('O')
states = {'field': (3, '|', None, ('a',), {'a': (O, 0)}, 8, 1, 0),
          'sub-array': (3, '|', (O, (1,)), None, None, 8, 1, 0),
          'object itself': (3, '|', None, None, None, -1, -1, 0)}

def first(x):
    while isinstance(x, (np.ndarray, np.void)):
        x = x[0]
    return x

for name, state in states.items():
    dtype = np.dtype('O' if name == 'object itself' else 'V8', False, True)
    array = np.zeros(1, 'V8')
    for load in (lambda: np._core.multiarray.scalar(dtype, b'A' * 8),
                 lambda: array.__setstate__((1, (1,), dtype, False, b'A' * 8)) or array):
        try:
            dtype.__setstate__(state)
            loaded = load()
        except (TypeError, ValueError, RuntimeError):
            continue  # the right answer
        print(name, first(loaded))  # the object at 0x4141414141414141
print('ok')
