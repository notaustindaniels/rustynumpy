"""Direct access to the element functions of NumPy's dtypes (`PyArray_ArrFuncs`).

`np.sort` and friends show only what comes out in the end. Calling the functions with
ctypes records what they answer for each pair of elements. Import `golden` before this.
"""

import ctypes

import numpy as np

_get = ctypes.pythonapi.PyCapsule_GetPointer
_get.restype, _get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
_API = ctypes.cast(_get(np._core._multiarray_umath._ARRAY_API, None), ctypes.POINTER(ctypes.c_void_p))
# Index of `_PyDataType_GetArrFuncs` in numpy_api.py.
_arrfuncs = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object)(_API[365])

# Positions in the struct, after 21 cast functions, getitem, setitem and the copyswaps.
_COMPARE, _ARGMAX, _NONZERO = 25, 26, 30
# fill, fillwithscalar, 3 sorts, 3 argsorts, castdict, scalarkind, cancastscalarkindto,
# cancastto and three unused ones come between nonzero and argmin.
_ARGMIN = _NONZERO + 1 + 2 + 3 + 3 + 4 + 3

_Compare = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.py_object)
_Nonzero = ctypes.PYFUNCTYPE(ctypes.c_ubyte, ctypes.c_void_p, ctypes.py_object)
_Arg = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.py_object
)


def _function(a, index, prototype):
    table = ctypes.cast(_arrfuncs(a.dtype), ctypes.POINTER(ctypes.c_void_p))
    return prototype(table[index]) if table[index] else None


def _addresses(a):
    base, step = a.__array_interface__["data"][0] if a.dtype.char != "T" else _address(a), a.strides[0]
    return [base + i * step for i in range(len(a))]


def _address(a):
    return a.ctypes.data


def native(a):
    """Aligned contiguous copy in native byte order, which most functions insist on.
    Fields of structured dtypes keep their order: the functions swap those themselves."""
    return a.copy() if a.dtype.kind in "VT" else a.astype(a.dtype.newbyteorder("="))


def compare(a, i, j):
    """Sign of the comparison of the elements `i` and `j` of a native array."""
    p = _addresses(a)
    r = _function(a, _COMPARE, _Compare)(p[i], p[j], a)
    return (r > 0) - (r < 0)


def compare_all(a):
    """Matrix of the comparisons of all elements of a 1-d array with each other."""
    a = native(a)
    f, p = _function(a, _COMPARE, _Compare), _addresses(a)
    r = [[f(x, y, a) for y in p] for x in p]
    return np.sign(np.array(r, "i4").reshape(len(a), len(a))).astype("i1")


def nonzero_all(a):
    """Truth of every element of a 1-d array of any layout."""
    f = _function(a, _NONZERO, _Nonzero)
    return np.array([f(x, a) != 0 for x in _addresses(a)], bool)


def arg(a, minimum=False):
    """argmax or argmin of a contiguous native array, without the checks around it."""
    out = ctypes.c_ssize_t(-1)
    f = _function(a, _ARGMIN if minimum else _ARGMAX, _Arg)
    f(_addresses(a)[0], len(a), ctypes.addressof(out), a)
    return out.value
