# `a.__array_interface__` borrows the shape of the array, then calls Python code (`_array_descr`), then
# reads the shape (array/interface.rs describe). `a.__array_struct__` does the same with shape, strides and
# dtype (struct_). Here a profile function changes the shape meanwhile; see 03_threads.py for a thread.
import sys, warnings
import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

def profile(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "_array_descr":
        a.shape = (1,)

for name in sys.argv[1:] or ["__array_interface__", "__array_struct__"]:
    a = np.zeros((1,) * 60, "i4,i4")
    sys.setprofile(profile)
    result = getattr(a, name)
    sys.setprofile(None)
    if name == "__array_interface__":
        assert result["shape"] in ((1,), (1,) * 60)
print("ok")
