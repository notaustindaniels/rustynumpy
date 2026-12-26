# Storing an object in an array releases the old element first. If its `__del__` stores
# something in the same place, that object is overwritten and never released: a leak.
import sys
import rustynumpy as np


class Counted:
    alive = 0

    def __init__(self):
        Counted.alive += 1

    def __del__(self):
        Counted.alive -= 1


class Old:
    def __del__(self):
        out[0] = Counted()


out = np.empty(1, object)
for _ in range(1000):
    out[0] = None
    out[0] = Old()
    np.add(np.arange(1.0), 1.0, out=out)  # any cast to object
out[0] = None
sys.exit(f"{Counted.alive} objects leaked" if Counted.alive else print("ok"))
