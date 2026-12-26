# WRITES to released memory. Storing a result in an object array releases the old element,
# whose `__del__` moves the array. All loops with an object output and all casts to object
# are affected.
import rustynumpy as np


class D:
    def __del__(self):
        try:
            out.resize(1000000, refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right


out = np.empty(1000, object)
out[0] = D()
np.add(np.arange(1000.0), 1.0, out=out)
assert out[0] in (None, 1.0) and out[999] in (None, 1000.0), out
print("ok")
