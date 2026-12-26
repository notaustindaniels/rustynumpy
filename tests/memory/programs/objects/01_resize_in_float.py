# Assignment writes to freed memory if a value resizes the array while it is converted
# (coercion.rs assign_all/assign_level work on an address taken before the conversions).
import rustynumpy as np

class Value:
    def __float__(self):
        if a.size == 1000:
            a.resize(1000000, refcheck=False)
        return 1.0

a = np.zeros(1000)
try:
    a[...] = [Value()] * 1000
except (ValueError, RuntimeError, BufferError):
    pass
assert set(a.tolist()) <= {0.0, 1.0}
print("ok")
