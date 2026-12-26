# Never ends (NumPy uses the length that the list has at the start). A shape that is given as a list is
# read until its end, but the `__index__` of its items appends more. The number of dimensions is only
# checked before that. This program gives up after 100000 items.
import sys
import rustynumpy as np


class Size:
    def __index__(self):
        shape.append(self)
        if len(shape) > 100_000:
            print("endless")
            sys.exit(1)
        return 1


for action in (np.zeros, np.zeros(1).reshape, np.ndarray, np.random.default_rng().random):
    shape = [Size()]
    try:
        action(shape)
    except (ValueError, RuntimeError):
        pass
print("ok")
