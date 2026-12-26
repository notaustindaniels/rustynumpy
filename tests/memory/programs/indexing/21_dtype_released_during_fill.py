# a.fill(value) and a.flat[i] = value use the dtype of the array without holding a reference. The conversion of
# the value gives the array another dtype, the old one is released, and then the element is stored with it.
import gc
import warnings

import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

for use in (lambda a, value: a.fill(value), lambda a, value: a.flat.__setitem__(0, value)):
    a = np.zeros(4, ">f8")

    class Changing:
        def __float__(self):
            a.dtype = "u8"
            gc.collect()
            return 1.0

    use(a, Changing())
    assert a[0] in (0xF03F, 1), a  # the bytes of 1.0 in the order from before, or the number in the new dtype
print("ok")
