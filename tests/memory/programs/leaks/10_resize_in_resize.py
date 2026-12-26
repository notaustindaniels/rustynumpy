# Memory: `a.resize(n, refcheck=False)` releases the elements behind the new end before it
# moves the memory (core/src/shape/resize.rs, `move_memory`). A `__del__` that runs then
# still sees the old array, and can resize it. The memory is freed there, and once more by
# the outer call, which has its own copy of the pointer.
import rustynumpy as np


class Element:
    def __del__(self):
        if a.size == 100:
            a.resize(10, refcheck=False)


a = np.empty(100, object)
a[99] = Element()
try:
    a.resize(50, refcheck=False)
except ValueError as error:
    print(error)
a[:] = 1
assert a.size in (10, 50) and a.sum() == a.size, a
print("ok")
