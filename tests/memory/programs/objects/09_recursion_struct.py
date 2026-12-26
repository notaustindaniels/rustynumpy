# Assigning an object array that holds itself to a structured element overflows the stack
# (array/element.rs set_void -> setitem -> set_void ...), and so does the conversion with astype.
import sys
import rustynumpy as np

def element():
    np.zeros(1, [("a", "i8")])[0] = a

def astype():
    a.astype([("a", "i8")])

cases = [element, astype]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    a = np.empty(1, object)
    a[0] = a
    try:
        case()
    except (RecursionError, TypeError, ValueError):
        pass
print("ok")
