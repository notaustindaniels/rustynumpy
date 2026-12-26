# Unpickling a dtype (and so every array) overwrites 4 bytes of a neighbour on the stack:
# `dtype.__setstate__` passes the address of `flags` to `PyArg_ParseTuple` for the format
# `k`, which stores an `unsigned long` of 8 bytes, but `flags` is an `i32`.
#
# In a release build the neighbour is a pointer: every `pickle.loads` of an array ends with
# "PanicException: PyObject pointer is null" or signal 11. The sanitizer does not see it,
# because Python's C code does the writing. In this build only the lost half of the number
# gives it away.
import pickle
import rustynumpy as np

array = pickle.loads(pickle.dumps(np.arange(3.0)))
assert array.tolist() == [0, 1, 2]
dtype = np.dtype("V4")
dtype.__setstate__((3, "|", None, None, None, 4, 1, 2**31))
assert dtype.flags in (2**31, 0), hex(dtype.flags)
print("ok")
