# Reads behind the end of an array. `getfield` checks the offset of the field with a function that is
# written in Python (_getfield_is_safe). A profile function runs when it returns and exchanges the dtype
# (and so the shape) of the array: 36 elements of 1 byte. The new array has this shape, with the offset
# and size that were checked for the old one.
import sys
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # Setting the dtype is deprecated.
a = np.zeros(3, "f8,i4")


def profile(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_getfield_is_safe":
        sys.setprofile(None)
        a.dtype = "V1"


sys.setprofile(profile)
try:
    field = a.getfield("i4", 8)
except (TypeError, ValueError, RuntimeError):
    pass
else:
    assert field.tolist() == [0, 0, 0]
sys.setprofile(None)
print("ok")
