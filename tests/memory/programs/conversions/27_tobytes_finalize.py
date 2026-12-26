# Reads behind the end of an array. `tobytes` of an array of objects makes a contiguous copy first,
# which is of the same subclass, and then takes as many bytes from it as the original array has: 8000.
# But `__array_finalize__` has given the copy other memory, 1000 bytes.
import rustynumpy as np


class Array(np.ndarray):
    def __array_finalize__(self, obj):
        if active:
            self.__setstate__((1, (1000,), np.dtype("S1"), False, b"x" * 1000))


active = False
a = np.zeros((10, 100), dtype=object).view(Array)
active = True
try:
    result = a.tobytes("F")
except (ValueError, RuntimeError):
    pass
else:
    assert result in (np.asarray(a).tobytes("F"), b"x" * 1000)
print("ok")
