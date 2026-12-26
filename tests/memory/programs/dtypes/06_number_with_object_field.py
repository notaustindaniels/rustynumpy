# The state of an int64 with a field that shows its bytes as an object, made by hand (in a pickle, for
# example). __setstate__ takes it, and any integer can be used as the address of an object.
import rustynumpy as np

dtype = np.dtype('i8', False, True)
try:
    dtype.__setstate__((3, '<', None, ('a',), {'a': (np.dtype('O'), 0)}, -1, -1, 0))
except (TypeError, ValueError):
    print('ok')  # the right answer
else:
    a = np.array([0x4141414141414141], dtype)
    try:
        print(a['a'][0])
    except (TypeError, ValueError, KeyError, IndexError):
        pass
    print('ok')
