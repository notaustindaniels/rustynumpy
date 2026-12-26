# a[1] of a structured array shows the memory of the array and keeps the array alive, but not the
# memory: after a.resize(..., refcheck=False) it reads what has been released.
import rustynumpy as np

a = np.zeros(3, [('x', 'i8'), ('y', 'i8')])
a['x'] = 1, 2, 3
v = a[1]
try:
    a.resize(10**5, refcheck=False)
except (ValueError, BufferError):
    pass  # a refusal would do as well
assert v['x'] == 2 and v.tolist() == (2, 0), v
print('ok')
