# State: `ndarray.__setstate__` uses the memory of a `bytes` object with more than 1000 bytes
# as the memory of the array, and lets it be changed (array/pickle.rs, `setstate`: "which
# nobody else has"). But others can have that object, like this state that is restored twice.
import rustynumpy as np

a = np.arange(500.0)
saved = a.__reduce__()[2]
a.__setstate__(saved)
a[:] = -1
a.__setstate__(saved)
assert a[1] == 1, a[:3]
print("ok")
