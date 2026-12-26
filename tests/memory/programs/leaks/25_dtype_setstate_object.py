# Memory: the same as 24 with items of the same size. The integers in the array are now taken
# for pointers to Python objects.
import rustynumpy as np

a = np.ones(3, [("a", "i8")])
objects = np.dtype([("a", "O")]).__reduce__()[2]
try:
    a.dtype.__setstate__(objects)
except (RuntimeError, TypeError, ValueError) as error:
    print(error)
assert a.dtype["a"] == "i8" and a[1]["a"] == 1, a[1]
print("ok")
