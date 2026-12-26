# The same as a write: a value whose __index__ (or __bytes__) changes the size of the dtype while
# elements of it are written.
import rustynumpy as np

def grow():
    try:
        dtype.__setstate__((3, '|', None, None, None, 1_000_000, 1, 0))
    except (TypeError, ValueError, RuntimeError):
        pass  # a refusal would do as well

class Evil:
    def __index__(self):
        grow()
        return 3
    def __bytes__(self):
        grow()
        return b'abc'
    __str__ = lambda self: self.__bytes__().decode()

dtype = np.dtype('S3', False, True)
widths = np.empty(3, object)
widths[:] = [Evil(), Evil(), Evil()]
result = np._core.multiarray._vec_string(np.array([b'a', b'b', b'c']), dtype, 'ljust', (widths,))
assert result.nbytes == 9 and result.tolist() == [b'a  ', b'b  ', b'c  '], result.nbytes

dtype = np.dtype('S3', False, True)
a = np.zeros(3, dtype)
a.fill(Evil())
assert a.nbytes == 9 and a.tolist() == [b'abc'] * 3, a.nbytes
print('ok')
