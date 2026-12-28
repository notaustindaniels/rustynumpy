"""PyArray_Std must not read an unboxed scalar as a PyArrayObject."""

import ctypes as c

import rustynumpy as np

pointer = c.pythonapi.PyCapsule_GetPointer
pointer.argtypes = (c.py_object, c.c_char_p)
pointer.restype = c.c_void_p
address = pointer(np._core._multiarray_umath._ARRAY_API, None)
slots = (c.c_void_p * 379).from_address(address)
std = c.PYFUNCTYPE(c.py_object, c.py_object, c.c_int, c.c_int, c.py_object, c.c_int)(
    slots[148]
)
for kind in ("i4", "f8", "c8"):
    values = np.array([1, 5], dtype=kind)
    for variance, expected in [(0, 2.0), (1, 4.0)]:
        out = np.array(0.0)
        assert std(values, -1, 25, out, variance) is out  # NPY_NOTYPE
        assert out.item() == expected
print("ok")
