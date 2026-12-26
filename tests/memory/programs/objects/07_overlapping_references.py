# np.ndarray(..., strides=...) lays references over each other, or over numbers, in new memory
# (array/object.rs). `a.strides = ...` refuses that ("not compatible with the references in memory").
import sys
import rustynumpy as np

def references():
    a = np.ndarray((3,), object, strides=(4,))
    a[0] = "x"
    return a

def numbers():
    a = np.ndarray((2,), [("a", "i8"), ("b", "O")], strides=(8,))
    a["a"] = 0x4141414141414141
    return a

cases = [references, numbers]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    try:
        case().tolist()
    except ValueError:
        pass
print("ok")
