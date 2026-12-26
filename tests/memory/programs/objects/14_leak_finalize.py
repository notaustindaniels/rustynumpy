# Elements that `__array_finalize__` stores in a new object array are never released: the new array is
# filled with None afterwards, over the references (array/ctors.rs new_like, fill_none).
import sys
import rustynumpy as np

class Element:
    pass

class Array(np.ndarray):
    def __array_finalize__(self, source):
        if source is not None and self.base is None:
            self[...] = element

element = None
a = np.empty(4, object).view(Array)
cases = {
    "copy": lambda: a.copy(),
    "empty_like": lambda: np.empty_like(a),
    "zeros_like": lambda: np.zeros_like(a),
    "astype": lambda: a.astype(object),
}
for name in sys.argv[1:] or cases:
    element = Element()
    before = sys.getrefcount(element)
    for _ in range(100):
        cases[name]()
    count = sys.getrefcount(element) - before
    assert count == 0, f"{name}: {count} references lost"
print("ok")
