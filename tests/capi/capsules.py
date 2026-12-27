"""Compare all exported Cython signatures and seeded calls across processes."""

import ctypes
import json

import numpy as np
import random_calls
from numpy.random import _bounded_integers, _common

get_name = ctypes.pythonapi.PyCapsule_GetName
get_name.argtypes = (ctypes.py_object,)
get_name.restype = ctypes.c_char_p
exports = {}
for mod in [_common, _bounded_integers]:
    exports[mod.__name__] = {
        name: get_name(capsule).decode() for name, capsule in mod.__pyx_capi__.items()
    }
draws = [
    random_calls.exercise(cls(129))
    for cls in (np.random.PCG64, np.random.MT19937, np.random.Philox)
]
print(json.dumps([exports, draws], sort_keys=True))
