# Memory: `dtype.__setstate__` changes a dtype in place, even if arrays use it already
# (descr/methods.rs, `setstate` -> descr/mod.rs, `replace_dtype`). The items of this array
# are suddenly 1000 bytes long, but it has just 8 bytes for each.
import rustynumpy as np

a = np.ones(3, [("a", "i8")])
large = np.dtype([("a", "S1000")]).__reduce__()[2]
try:
    a.dtype.__setstate__(large)
except (RuntimeError, TypeError, ValueError) as error:
    print(error)
assert a.itemsize == 8 and a[2]["a"] == 1, a[2]
print("ok")
