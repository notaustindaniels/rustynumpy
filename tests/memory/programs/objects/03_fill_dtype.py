# `a.fill(value)` keeps a borrowed reference to the array's dtype while the value is converted. If the
# conversion gives the array another dtype, the old one is released and read afterwards
# (array/convert.rs fill: coercion::pack(slf.dtype(), ...)).
import warnings
import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

class Value:
    def __float__(self):
        a.dtype = "i8"
        return 1.0

a = np.zeros(3, ">f8")
try:
    a.fill(Value())
except (ValueError, RuntimeError):
    pass
a.tolist()
print("ok")
