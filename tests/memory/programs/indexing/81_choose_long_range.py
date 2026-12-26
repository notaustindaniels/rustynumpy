# As 80 for ndarray.choose(), which fails with more than 64 choices anyway.
import rustynumpy as np

for count in (2**45, 2**62):
    try:
        np.array([0, 1]).choose(range(count))
    except (MemoryError, ValueError, OverflowError):
        pass
print("ok")
