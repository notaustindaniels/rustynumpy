# Memory: `shuffle` exchanges rows by copying their bytes (random/sampling.rs, `shuffle_array`).
# In an object array, that moves references without counting them, which is only right if the
# rows do not share elements. Here they do: afterwards, one element is in the array several
# times but has a single reference, and it is released too often.
import rustynumpy as np


class Item:
    pass


a = np.array([Item() for _ in range(6)], object)
rows = np.ndarray((5, 2), object, a, strides=(8, 8))  # a[0:2], a[1:3], a[2:4], ...
try:
    np.random.default_rng(1).shuffle(rows)
except ValueError as error:
    print(error)
del rows
assert all(type(item) is Item for item in a.tolist())
del a
print("ok")
