# Leaks references. If numbers are assigned to an array of objects, each element is set to null, the old
# object is released, and the new one is stored. If `__del__` of the old object stores something in this
# very element, that is overwritten without releasing it.
import rustynumpy as np


class Counted:
    alive = 0

    def __init__(self):
        Counted.alive += 1

    def __del__(self):
        Counted.alive -= 1


class Old:
    def __del__(self):
        a[0] = Counted()


for i in range(100):
    a = np.empty(1, dtype=object)
    a[0] = Old()
    a[...] = np.arange(1)
del a
print(Counted.alive, "objects are still alive")
assert Counted.alive == 0
print("ok")
