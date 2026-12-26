# The value for a field of a structured scalar is an object whose __index__ resizes the array that
# the scalar belongs to. The number is then written to released memory. The same with v[0] = ...,
# v.setfield(...) and np.void.__setitem__ for several fields.
import rustynumpy as np

class Evil:
    def __index__(self):
        try:
            a.resize(10**5, refcheck=False)
        except (ValueError, BufferError):
            pass  # a refusal would do as well
        return 7

for assign in (lambda v: v.__setitem__('x', Evil()), lambda v: v.__setitem__(1, Evil()),
               lambda v: v.setfield(Evil(), 'i8', 0)):
    a = np.zeros(3, [('x', 'i8'), ('y', 'i8')])
    v = a[1]
    assign(v)
    assert 7 in v.tolist(), v
print('ok')
