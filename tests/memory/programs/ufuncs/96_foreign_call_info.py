# Two implementations can export the same capsule name. The name does not
# authorize reading this implementation's private fields on a foreign capsule.
import ctypes

import rustynumpy as np

create = ctypes.pythonapi.PyCapsule_New
create.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)
create.restype = ctypes.py_object
name = b"numpy_1.24_ufunc_call_info"
foreign = ctypes.c_byte()
capsule = create(ctypes.byref(foreign), name, None)
try:
    np.negative._get_strided_loop(capsule)
except TypeError as err:
    assert "incompatible context" in str(err)
else:
    raise AssertionError("accepted foreign capsule")

# A bad call must leave the real capsule available to the right owner.
dtypes, info = np.negative._resolve_dtypes_and_context((np.dtype("d"), None))
del dtypes
try:
    np.positive._get_strided_loop(info)
except TypeError as err:
    assert "incompatible context" in str(err)
else:
    raise AssertionError("accepted a different ufunc")
np.negative._get_strided_loop(info)
del info
print("ok")
