# Abort: the same as 29 for arrays that keep each other alive through `base`.
import rustynumpy as np

a = np.zeros(3)
for _ in range(100_000):
    a = np.asarray(memoryview(a))
assert a.tolist() == [0, 0, 0]
del a
print("ok")
