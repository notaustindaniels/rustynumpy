# As 09_recursion_dealloc.py with arrays made by from_dlpack, where 20,000 are enough. NumPy survives that.
import rustynumpy as np

a = np.zeros(1)
for _ in range(50000):
    a = np.from_dlpack(a)
del a
print("ok")
