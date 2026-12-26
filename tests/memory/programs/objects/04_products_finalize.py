# Products write behind the memory of their result. The result gets the class of the inputs, so its
# `__array_finalize__` runs before the numbers are computed; what it does to the array is not checked
# afterwards (products.rs output; the engine has only a debug_assert).
import sys
import rustynumpy as np

class Array(np.ndarray):
    count = 0
    def __array_finalize__(self, source):
        Array.count -= 1
        if Array.count == 0:
            self.resize((1,), refcheck=False)

def dot():
    a = np.ones((60, 60)).view(Array)
    Array.count = 1
    return a.dot(a)

def inner():
    a = np.ones((60, 60)).view(Array)
    Array.count = 2
    return np.inner(a, a)

def correlate():
    a, b = np.ones(1000).view(Array), np.ones(3).view(Array)
    Array.count = 1
    return np.correlate(a, b)

cases = [dot, inner, correlate]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    try:
        case()
    except (ValueError, RuntimeError):
        pass
print("ok")
