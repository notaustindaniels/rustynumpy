# Releasing deeply nested object arrays releases one inside the other: the stack overflows.
# (NumPy does the same; lists and tuples have `Py_TRASHCAN` for that.)
import rustynumpy as np

a = None
for _ in range(200000):
    b = np.empty(1, object)
    b[0] = a
    a = b
del a, b
print("ok")
