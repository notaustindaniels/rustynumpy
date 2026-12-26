# `dtype.__setstate__` changes a dtype that arrays use: elements get larger than the memory of the array,
# or numbers become references (descr/methods.rs setstate).
import sys
import rustynumpy as np

def larger():
    d = np.dtype("V8")
    a = np.zeros(3, d)
    return a, d, np.dtype("V100000")

def references():
    d = np.dtype([("a", "i8")])
    a = np.full(3, 0x4141414141414141, d)
    return a, d, np.dtype([("a", "O")])

cases = [larger, references]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    a, d, other = case()
    before = a.tobytes()
    try:
        d.__setstate__(other.__reduce__()[2])
    except (ValueError, TypeError, RuntimeError):
        pass
    a.tolist()
    assert a.tobytes() == before
print("ok")
