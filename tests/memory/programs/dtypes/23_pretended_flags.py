# The same as 22 for the comparison of array flags: the "flags" of an object that has none are read
# from foreign memory.
import rustynumpy as np

class Fake:
    __slots__ = ()
    __class__ = type(np.zeros(1).flags)

for _ in range(100):
    assert (np.zeros(1).flags == Fake()) is False
print('ok')
