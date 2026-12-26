# Reads freed memory. `view(dtype)` asks a function that is written in Python (_view_is_safe) whether
# the dtype is allowed. A profile function runs when it returns and exchanges the dtype and the memory
# of the array. The extension goes on with a reference to the old dtype. If this were still alive, it
# would take the 36 bytes of the new memory for references to objects, as NumPy does.
import sys
import rustynumpy as np

a = np.zeros(3, "O,i4")


def profile(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_view_is_safe":
        sys.setprofile(None)
        a.__setstate__((1, (36,), np.dtype("V1"), False, b"x" * 36))


sys.setprofile(profile)
try:
    view = a.view("O,i4")
except (TypeError, ValueError, RuntimeError):
    pass
else:
    view.tolist()
sys.setprofile(None)
print("ok")
