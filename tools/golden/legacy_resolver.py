"""Calls the old style type resolver of a ufunc, a C function Python cannot reach.

`resolve(ufunc, casting, operands, signature)` is `ufunc->type_resolver(..)`. Operands are
dtypes, `None` (no output given) or `int`, `float`, `complex` for plain Python numbers.
`signature` is a tuple of dtypes and `None`, where `_make_new_typetup` passes the default
instance of each class.
"""

import ctypes

import golden  # noqa: F401  (must come before numpy)
import numpy as np

CASTING = {"no": 0, "equiv": 1, "safe": 2, "same_kind": 3, "unsafe": 4}
# Offsets in PyUFuncObject and PyArrayObject_fields (ufuncobject.h, ndarraytypes.h).
TYPE_RESOLVER = 144
DISPATCH_CACHE = 216
LOOPS = 224
ARRAY_FLAGS = 64
# NPY_ARRAY_WAS_PYTHON_INT, .._FLOAT, .._COMPLEX (arrayobject.h)
WEAK = {int: ("l", 1 << 30), float: ("d", 1 << 29), complex: ("D", 1 << 28)}

_Pointers = ctypes.c_void_p * 32
_Resolver = ctypes.PYFUNCTYPE(
    ctypes.c_int,
    ctypes.py_object,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
)
_arrays = {}


def _operand(dtype):
    if dtype is None:
        return None
    key = dtype if isinstance(dtype, type) else id(dtype)
    if key not in _arrays:
        if isinstance(dtype, type):
            char, flag = WEAK[dtype]
            a = np.empty((), char)
            flags = ctypes.c_int.from_address(id(a) + ARRAY_FLAGS)
            flags.value |= flag
        else:
            a = np.empty((), dtype)
            assert (a.dtype, a.dtype.metadata) == (dtype, dtype.metadata), dtype
        _arrays[key] = (dtype, a)
    return id(_arrays[key][1])


def resolve(ufunc, casting, operands, signature=None):
    address = ctypes.c_void_p.from_address(id(ufunc) + TYPE_RESOLVER).value
    ops = _Pointers(*map(_operand, operands))
    out = _Pointers()
    pointer = None if signature is None else id(signature)
    _Resolver(address)(ufunc, CASTING[casting], ops, pointer, out)
    return tuple(ctypes.cast(p, ctypes.py_object).value for p in out[: ufunc.nargs])


def _word(address):
    return ctypes.c_ssize_t.from_address(address)


def forget(ufunc):
    """Empty the dispatch cache, as if the ufunc had not been called yet.

    The cache does not know about signatures: with it, the answer to a call with a
    signature depends on the calls before.
    """
    loops = ctypes.cast(_word(id(ufunc) + LOOPS).value, ctypes.py_object).value
    assert type(loops) is dict
    table = _word(id(ufunc) + DISPATCH_CACHE).value
    # PyArrayIdentityHash {key_len, buckets}; buckets {prev, size, nelem, array}
    # (npy_hashtable.c)
    assert ctypes.c_int.from_address(table).value == ufunc.nargs
    buckets = _word(table + 8).value
    size, count = _word(buckets + 8).value, _word(buckets + 16)
    assert 0 <= count.value < size
    if count.value:
        ctypes.memset(buckets + 24, 0, size * (ufunc.nargs + 1) * 8)
        count.value = 0
