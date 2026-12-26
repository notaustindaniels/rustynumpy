# The same for `a.flat = values` and `a.flat[...] = values` (engine index/flat.rs set_flat), and for a single
# element `a[900] = value` (index/mapping.rs assign_subscript). NumPy converts the values for `flat` first.
import sys
import rustynumpy as np

class Value:
    def __float__(self):
        if a.size == 1000:
            a.resize(1000000, refcheck=False)
        return 1.0

def flat():
    a.flat = [Value()] * 1000

def flat_slice():
    a.flat[:] = [Value()] * 1000

def element():
    a[900] = Value()

cases = [flat, flat_slice, element]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    a = np.zeros(1000)
    try:
        case()
    except (ValueError, RuntimeError, BufferError):
        pass
    assert set(a.tolist()) <= {0.0, 1.0}
print("ok")
