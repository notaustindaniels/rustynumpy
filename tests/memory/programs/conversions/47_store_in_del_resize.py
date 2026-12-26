# Leaks references. `resize` releases the elements that do not fit any more. If `__del__` of such an
# element stores an object there, this is lost.
import rustynumpy as np


class Counted:
    alive = 0

    def __init__(self):
        Counted.alive += 1

    def __del__(self):
        Counted.alive -= 1


class Old:
    def __del__(self):
        try:
            a[9] = Counted()
        except IndexError:
            pass  # The array has its new size already.


for i in range(100):
    a = np.empty(10, dtype=object)
    a[9] = Old()
    a.resize(5, refcheck=False)
del a
print(Counted.alive, "objects are still alive")
assert Counted.alive == 0
print("ok")
