# A dtype gets a new state and drops its old metadata, whose __del__ gives the dtype yet another
# state: sync_fields goes on with the engine dtype that the inner call has released.
import rustynumpy as np

class Evil:
    def __del__(self):
        dtype.__setstate__((3, '|', None, ('b',), {'b': (np.dtype('i1'), 0)}, 8, 1, 0))

dtype = np.dtype('V8', False, True)
for _ in range(3):
    dtype.__setstate__((4, '|', None, ('a',), {'a': (np.dtype('i8'), 0)}, 8, 1, 0, {'x': Evil()}))
name, = dtype.names
assert dtype.itemsize == 8 and dtype[name].itemsize == {'a': 8, 'b': 1}[name]
print('ok')
