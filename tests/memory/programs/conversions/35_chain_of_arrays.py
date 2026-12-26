# Stack overflow: SIGSEGV. An array of objects releases its element, which is an array of objects that
# releases its element... Python's containers interrupt that at some depth (Py_TRASHCAN_BEGIN), and go
# on later. (NumPy crashes as well.)
import rustynumpy as np

a = None
for i in range(200_000):
    b = np.empty(1, dtype=object)
    b[0] = a
    a = b
del a, b
print("ok")
