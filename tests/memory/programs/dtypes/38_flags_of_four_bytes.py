# dtype.__setstate__ hands PyArg_ParseTuple a variable of 4 bytes for the format "k", which writes an
# unsigned long of 8 bytes. The upper half of the number goes to whatever is next on the stack. In
# the optimised build that is the pointer to the byte order, so that no pickled dtype or array can
# be loaded, and the state decides where the pointer points to. The sanitizer does not see what C
# code writes, and the frame looks different here. What shows is that the upper half is lost.
import pickle
import rustynumpy as np

for obj in np.dtype('i8'), np.arange(3):
    assert repr(pickle.loads(pickle.dumps(obj))) == repr(obj)  # fails in optimised builds

dtype = np.dtype('V8', False, True)
try:
    dtype.__setstate__((3, '|', None, None, None, 8, 1, 1 << 32))
except (TypeError, ValueError, OverflowError):
    pass  # a refusal would do as well
else:
    assert dtype.flags == 1 << 32, f'{dtype.flags = }'
print('ok')
