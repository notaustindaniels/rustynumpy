# dtype.__setstate__ takes a tuple apart with PyArg_ParseTuple and keeps borrowed references to its
# items. A subclass of tuple can have a __getitem__ that makes new objects, which are released at
# once: what is read afterwards is a released object.
import rustynumpy as np

class State(tuple):
    def __getitem__(self, i):
        item = tuple.__getitem__(self, i)
        if isinstance(item, tuple):
            return tuple(list(item))
        return dict(item) if isinstance(item, dict) else item

dtype = np.dtype([('a', 'i8')])
try:
    dtype.__setstate__(State((3, '|', None, ('b',), {'b': (np.dtype('i4'), 0)}, 8, 1, 0)))
except (TypeError, ValueError):
    pass  # a refusal would do as well
else:
    assert dtype.names == ('b',) and dtype['b'] == np.int32
print('ok')
