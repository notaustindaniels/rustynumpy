# a.flat keeps the address and the strides of the array but asks the array for its dtype. After `a.dtype = ...`
# each element is as large as the whole array, so that it reads and writes far behind the end.
import warnings

import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

a = np.zeros(16, "u1")
flat = a.flat
a.dtype = "S16"
try:
    flat[15] = b"x" * 16
    values = list(flat)
    values = np.asarray(flat).tolist()
except (ValueError, TypeError, RuntimeError):
    pass  # refusing it would be fine as well
print("ok")
