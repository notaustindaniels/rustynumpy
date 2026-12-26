# The same without "refcheck=False": ndarray.__setstate__ releases the memory of the array whatever
# else is using it.
import rustynumpy as np

a = np.zeros(3, [('x', 'i8'), ('y', 'i8')])
a['x'] = 1, 2, 3
v = a[1]
view = a[1:]
state = np.zeros(100_000, 'i1').__reduce__()[2]
try:
    a.__setstate__(state)
except (ValueError, BufferError):
    pass  # a refusal would do as well
assert v.tolist() == (2, 0) and view.tolist() == [(2, 0), (3, 0)], (v, view)
print('ok')
