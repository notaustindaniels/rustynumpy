# The other direction of 04_products_finalize.py: `__array_finalize__` of the result gives an operand
# another shape with the same number of elements. The product then writes 3600 rows into a result with 60.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

class Array(np.ndarray):
    armed = False
    def __array_finalize__(self, source):
        if Array.armed:
            Array.armed = False
            a.shape = (3600, 1)

a = np.ones((60, 60), int).view(Array)
b = np.ones((60, 60), int)
Array.armed = True
try:
    result = a.dot(b)
    assert result.shape == (60, 60) and (np.asarray(result) == 60).all()
except (ValueError, RuntimeError, BufferError):
    pass
print("ok")
