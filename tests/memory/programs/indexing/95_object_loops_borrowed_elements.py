# The loops for objects hand elements to Python functions without holding a reference. A special method that
# replaces the elements of the array releases the operands it was called with, and the loop goes on with them.
import rustynumpy as np


class Clearing:
    def __init__(self, a, result):
        self.a, self.result = a, result

    def __bool__(self):
        self.a[...] = 0
        return self.result

    def __lt__(self, other):
        self.a[...] = 0
        return self.result

    __gt__ = __ge__ = __le__ = __eq__ = __lt__


uses = {
    "max": lambda a: a.max(),
    "min": lambda a: a.min(),
    "maximum": lambda a: np.maximum(a, a[::-1]),
    "minimum": lambda a: np.minimum(a, a[::-1]),
    "clip": lambda a: a.clip(0, 1),
    "logical_and": lambda a: np.logical_and(a, a[::-1]),
    "logical_or": lambda a: np.logical_or(a, a[::-1]),
    "sign": lambda a: np.sign(a),
}
for use in uses.values():
    for result in (True, False):
        a = np.empty(4, object)
        a[...] = [Clearing(a, result) for _ in range(4)]
        try:
            use(a)
        except TypeError:
            pass  # the sign of something that is not less than, greater than or equal to 0
print("ok")
