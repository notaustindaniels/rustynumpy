"""A method takes the element that it belongs to out of the array, which has the only reference."""

import rustynumpy as np


class Refusing:
    """Python goes on with the other operand, and gives it the first one."""

    name = "an element"

    def __add__(self, other):
        a[0] = None
        return NotImplemented


class Other:
    def __radd__(self, other):
        return other.name + " is alive"


a, b = np.empty(1, object), np.empty(1, object)
a[0], b[0] = Refusing(), Other()
assert (a + b)[0] == "an element is alive"


class Clearing:
    """Is a result of the operation, after nobody has it any more."""

    name = "an element"

    def __init__(self, answer):
        self.answer = answer

    def __bool__(self):
        a[...] = 0
        return self.answer

    def __lt__(self, other):
        a[...] = 0
        return self.answer

    __gt__ = __ge__ = __le__ = __eq__ = __lt__


uses = {
    "max": lambda: a.max(),
    "min": lambda: a.min(),
    "maximum": lambda: np.maximum(a, a[::-1]),
    "minimum": lambda: np.minimum(a, a[::-1]),
    "fmax": lambda: np.fmax(a, 5),
    "clip": lambda: a.clip(0, 1),
    "logical_and": lambda: np.logical_and(a, a[::-1]),
    "logical_or": lambda: np.logical_or(a, a[::-1]),
    "logical_or.reduce": lambda: np.logical_or.reduce(a),
    "sort": lambda: np.sort(a),
    "partition": lambda: np.partition(a, 2),
    "unique": lambda: np.unique(a),
    "argmax": lambda: a.argmax(),
    "searchsorted": lambda: a.searchsorted(1),
}
for name, use in uses.items():
    for answer in True, False:
        a = np.empty(4, object)
        a[...] = [Clearing(answer) for _ in range(4)]
        try:
            result = use()
        except TypeError:
            continue
        for element in np.ravel(np.array(result, object)):
            assert element in (0, 1, 2, 3, 4, 5) or element.name == "an element", (name, element)
print("ok")
