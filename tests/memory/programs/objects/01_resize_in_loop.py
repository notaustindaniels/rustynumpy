# Loops over object arrays read freed references if a method of an element resizes the array:
# comparison (loops/object.rs), conversion (transfer/object.rs).
import sys
import rustynumpy as np

class Element:
    def __eq__(self, other):
        shrink()
        return True
    def __float__(self):
        shrink()
        return 1.0

def shrink():
    if a.size > 1:
        a.resize(1, refcheck=False)

def compare():
    a == a

def convert():
    a.astype(float)

cases = [compare, convert]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    a = np.empty(1000, object)
    a[...] = [Element() for _ in range(1000)]
    try:
        case()
    except (ValueError, RuntimeError, BufferError):
        pass
    a.tolist()
print("ok")
