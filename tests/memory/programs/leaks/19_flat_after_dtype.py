# Memory: `a.flat` remembers where the elements are, but takes the dtype from the array each
# time (iter/flatiter.rs, `scalar_at` and `assign_subscript`). After `a.dtype` has changed,
# the two do not fit together: here an element of 80 bytes is written to the last 8 bytes.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")
a = np.zeros(10, "i8")
flat = a.flat
a.dtype = "S80"
try:
    flat[9] = b"x" * 80
except (IndexError, RuntimeError, ValueError) as error:
    print(error)
print("ok")
