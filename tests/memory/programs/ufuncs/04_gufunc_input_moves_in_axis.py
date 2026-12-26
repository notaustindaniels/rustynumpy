# As 02, by way of `axis` of a generalized ufunc (`axes` does the same).
import rustynumpy as np
from rustynumpy._core._umath_tests import inner1d

a = np.ones((40, 40))


class Axis:
    def __index__(self):
        try:
            a.resize((400, 400), refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right
        return 1


try:
    r = inner1d(a, np.ones((40, 40)), axis=Axis())
    assert (r == 40).all(), r
except ValueError:
    pass  # the new shape does not broadcast
print("ok")
