# Memory: `ndarray.__setstate__` releases the memory of an array without looking whether
# anybody uses it (array/pickle.rs, `setstate`), like the view here.
import rustynumpy as np

a = np.arange(1000.0)
view = a[:]
try:
    a.__setstate__(np.zeros(1).__reduce__()[2])
except (BufferError, ValueError):
    print("refused")
assert view.sum() == 499500, view.sum()
print("ok")
