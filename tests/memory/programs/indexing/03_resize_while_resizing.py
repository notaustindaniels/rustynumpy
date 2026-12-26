# An array shrinks, and the finalizer of an object that goes away resizes it once more (refcheck is on). The
# outer call then goes on with the address from before, and frees it a second time.
import rustynumpy as np

arrays = [np.empty(1000, object)]


class Resizing:
    def __del__(self):
        try:
            arrays.pop().resize(5000)
        except ValueError:
            pass  # refusing it is right


arrays[0][999] = Resizing()
try:
    arrays[0].resize(500)
except ValueError:
    pass
print("ok")
