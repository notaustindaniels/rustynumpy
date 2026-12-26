# As 01_resize_view_base.py for others that use the memory of an array and hold just one reference to it:
# `a.flat`, a scalar of a structured array, a memoryview, an nditer. The default refcheck=True lets
# `obj.resize(1)` free the memory. (With arguments: only these cases.)
import sys
import rustynumpy as np

refused = (ValueError, BufferError)

def flat():
    it = np.arange(100000.0).flat
    try:
        it.base.resize(1)
    except refused:
        pass
    return it[50000] == 50000.0

def scalar():
    s = np.full(1000, 7, "i8,i8")[5]
    try:
        s.base.resize(1)
    except refused:
        pass
    return s.item() == (7, 7)

def buffer():
    v = np.frombuffer(memoryview(np.arange(100000.0)), "f8")
    try:
        v.base.obj.resize(1)
    except refused:
        pass
    return v[50000] == 50000.0

def nditer():
    it = np.nditer(np.arange(100000.0))
    try:
        it.operands[0].resize(1)
    except refused:
        pass
    return sum(float(x) for x in it) == 4999950000.0

cases = [flat, scalar, buffer, nditer]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    assert case(), case.__name__
print("ok")
