"""Calls LAPACK routines in the OpenBLAS library that NumPy's wheels bundle, which is
the LAPACK behind real `numpy.linalg`. For generators of golden files; import
`golden` first."""

import ctypes
import pathlib

import numpy as np

(_path,) = (pathlib.Path(np.__file__).parents[1] / "numpy.libs").glob("libscipy_openblas64_*.so")
_library = ctypes.CDLL(str(_path))

TYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}
REAL = {"s": np.float32, "d": np.float64, "c": np.float32, "z": np.float64}


def _argument(v):
    """Fortran passes everything by reference; integers have 64 bits here."""
    if isinstance(v, np.ndarray):
        if not v.flags.f_contiguous and not v.flags.c_contiguous:
            raise ValueError("pass contiguous arrays")
        return v.ctypes.data_as(ctypes.c_void_p)
    if isinstance(v, str):
        return ctypes.c_char_p(v.encode())
    return ctypes.byref(ctypes.c_int64(v))


def call(name, *args, result=None):
    """Call the Fortran routine `name`. Real numbers have to be arrays of one element."""
    f = getattr(_library, f"scipy_{name}_64_")
    f.restype = result
    return f(*map(_argument, args))


def function(name, *args):
    """Call a function that returns a real number of the precision its name starts with."""
    single = name[0] in "sc"
    return call(name, *args, result=ctypes.c_float if single else ctypes.c_double)


def integers(n):
    return np.zeros(n, np.int64)


def ilaenv(spec, name, n):
    """Tuning parameter `spec` of the routine `name` for problems of size `n`."""
    # Fortran passes the lengths of the strings at the end.
    f = _library.scipy_ilaenv_64_
    f.restype = ctypes.c_int64
    numbers = map(_argument, (n, n, n, n))
    lengths = ctypes.c_size_t(len(name)), ctypes.c_size_t(1)
    return int(f(_argument(spec), _argument(name), _argument(" "), *numbers, *lengths))


def core_name():
    """The kind of CPU whose kernels OpenBLAS uses, see OPENBLAS_CORETYPE."""
    f = _library.scipy_openblas_get_corename64_
    f.restype = ctypes.c_char_p
    return f().decode()
