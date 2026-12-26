# Aborts the interpreter instead of raising MemoryError: the elements of an object array are collected with
# Vec::with_capacity(size) (array/coercion.rs object_elements, elements).
import pickle, sys
import rustynumpy as np

a = np.broadcast_to(np.zeros(1, "O"), (2**59,))
cases = {
    "pickle": lambda: pickle.dumps(a),
    "reduce": lambda: a.__reduce__(),
    "astype": lambda: a.astype("V"),
}
for name in sys.argv[1:] or cases:
    try:
        cases[name]()
    except (MemoryError, TypeError, ValueError):
        pass
print("ok")
