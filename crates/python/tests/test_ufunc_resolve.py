"""`resolve_dtypes` and the private access to loops. Every line runs with both libraries."""

import gc
import sys

import pytest

from conftest import compiled, lines, real, same_line

START = "d=np.dtype;; "


@lines(r"""
np.add.resolve_dtypes((d('i4'),d('f4'),None))
np.add.resolve_dtypes((d('i4'),int,None))
np.add.resolve_dtypes((d('i4'),float,None))
np.add.resolve_dtypes((d('i4'),complex,None))
np.add.resolve_dtypes((int,int,None))
np.add.resolve_dtypes((float,int,None))
np.add.resolve_dtypes((d('f4'),d('>f4'),None))
np.add.resolve_dtypes((d('i4'),d('f4'),d('f4')))
np.add.resolve_dtypes((d('i4'),d('f4'),d('f4')),casting='no')
np.add.resolve_dtypes((d('i4'),d('f4'),d('f4')),casting='unsafe')
np.add.resolve_dtypes((d('i4'),d('f4'),d('f4')),casting='bad')
np.add.resolve_dtypes((d('i4'),d('f4'),d('i1')))
np.add.resolve_dtypes((d('i4'),d('f4'),d('i1')),casting='unsafe')
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature='fff->f')
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature='ff->f')
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature='ff->f',casting='unsafe')
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature=(None,None,'f8'))
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature=(None,None,d('f8')))
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature=5)
np.add.resolve_dtypes((d('i4'),d('f4'),None),signature=None)
np.add.resolve_dtypes((d('i4'),d('f4')))
np.add.resolve_dtypes([d('i4'),d('f4'),None])
np.add.resolve_dtypes((d('i4'),None,None))
np.add.resolve_dtypes((None,d('i4'),None))
np.add.resolve_dtypes((d('i4'),'f4',None))
np.add.resolve_dtypes((d('i4'),bool,None))
np.add.resolve_dtypes((d('i4'),5,None))
np.add.resolve_dtypes(dtypes=(d('i4'),d('i4'),None))
np.add.resolve_dtypes()
np.add.resolve_dtypes((d('i4'),d('i4'),None),(1,))
np.add.resolve_dtypes((d('i4'),d('i4'),None),foo=1)
np.add.resolve_dtypes((d('i4'),d('i4'),None),reduction=False)
np.add.resolve_dtypes((d('i4'),d('i4'),None),reduction=True)
np.add.resolve_dtypes((None,d('i4'),None),reduction=True)
np.add.resolve_dtypes((None,d('u1'),None),reduction=True)
np.add.resolve_dtypes((None,d('u1'),d('u1')),reduction=True)
np.add.resolve_dtypes((None,None,None),reduction=True)
np.add.resolve_dtypes((d('f4'),d('u1'),None),reduction=True)
np.add.resolve_dtypes((None,d('u1'),None),reduction=True,signature=('f4',None,None))
np.add.resolve_dtypes((None,d('u1'),None),reduction=True,signature=(None,None,'f4'))
np.add.resolve_dtypes((None,d('u1'),None),reduction='a')
np.logical_and.resolve_dtypes((None,d('i4'),None),reduction=True)
np.greater.resolve_dtypes((None,d('i4'),None),reduction=True)
np.sqrt.resolve_dtypes((d('i4'),None))
np.sqrt.resolve_dtypes((int,None))
np.sqrt.resolve_dtypes((None,d('i4')))
np.sqrt.resolve_dtypes((d('i4'),None),reduction=True)
np.modf.resolve_dtypes((d('i4'),None,None))
np.modf.resolve_dtypes((d('i4'),None,None),reduction=True)
np.add.resolve_dtypes((d('S4'),d('f4'),None))
np.isnan.resolve_dtypes((d('O'),None))
np.matmul.resolve_dtypes((d('i4'),d('f8'),None))
np.equal.resolve_dtypes((d('i8'),d('u8'),None))
np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[0]
type(np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1]).__name__
repr(np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1]).split(' at ')[0]
np.add._resolve_dtypes_and_context((d('i4'),d('f4'),d('i4')))[0]
np.add._get_strided_loop(5)
np.add._get_strided_loop()
np.add._get_strided_loop(None)
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c)
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.subtract._get_strided_loop(c)
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c);; np.add._get_strided_loop(c)
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=(1,2,3))
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=(1,None,3))
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=(1,2))
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=[1,2,3])
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=(1,2,'a'))
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=(1,2,2**70))
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,fixed_strides=(1,2,True))
c=np.add._resolve_dtypes_and_context((d('i4'),d('f4'),None))[1];; np.add._get_strided_loop(c,(1,2,3))

# late: needs W-strings
np.add.resolve_dtypes((d('S4'),d('S5'),None))

# late: needs W-datetime
np.add.resolve_dtypes((d('m8[s]'),d('M8[ms]'),None))
np.add.resolve_dtypes((d('m8[s]'),d('M8[ms]'),None),casting='no')
np.add.resolve_dtypes((d('m8[s]'),int,None))
np.multiply.resolve_dtypes((d('m8[s]'),d('i4'),None))

# late: needs F-object
np.add.resolve_dtypes((d('O'),d('i4'),None))
""")
def test_resolve(line, late):
    same_line(START + line, late)


def use_loop(np, reduction=False):
    """Call an inner loop as described in `ufunc._resolve_dtypes_and_context.__doc__`."""
    import ctypes as ct

    class Info(ct.Structure):
        _fields_ = [("strided_loop", ct.c_void_p), ("context", ct.c_void_p), ("auxdata", ct.c_void_p),
                    ("requires_pyapi", ct.c_bool), ("no_floatingpoint_errors", ct.c_bool)]

    class Context(ct.Structure):
        _fields_ = [("caller", ct.py_object), ("method", ct.c_void_p), ("descriptors", ct.POINTER(ct.py_object))]

    loop_type = ct.PYFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_ssize_t),
                              ct.POINTER(ct.c_ssize_t), ct.c_void_p)
    pointer = ct.pythonapi.PyCapsule_GetPointer
    pointer.restype, pointer.argtypes = ct.c_void_p, [ct.py_object, ct.c_char_p]
    d = np.dtype("f8")
    given = (None, d, None) if reduction else (d, d, None)
    dtypes, capsule = np.add._resolve_dtypes_and_context(given, reduction=reduction)
    info = ct.cast(pointer(capsule, b"numpy_1.24_ufunc_call_info"), ct.POINTER(Info)).contents
    before = info.strided_loop
    np.add._get_strided_loop(capsule, fixed_strides=(0, 8, 0) if reduction else (8, 8, 8))
    a, b = np.arange(5.0), np.zeros(5)
    pointers = (b, a, b) if reduction else (a, a, b)
    data = (ct.c_void_p * 3)(*(x.__array_interface__["data"][0] for x in pointers))
    strides = (ct.c_ssize_t * 3)(*((0, 8, 0) if reduction else (8, 8, 8)))
    done = loop_type(info.strided_loop)(info.context, data, (ct.c_ssize_t * 1)(5), strides, info.auxdata)
    context = ct.cast(info.context, ct.POINTER(Context)).contents
    return (before, done, b.tolist(), context.caller is np.add, [context.descriptors[i] is dtypes[i] for i in range(3)],
            info.requires_pyapi, info.no_floatingpoint_errors)


@pytest.mark.parametrize("reduction", [False, True])
def test_strided_loop(reduction):
    # Real NumPy runs the same function, which needs the module as an argument.
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(use_loop))
    want = real(f"(exec({source!r}, globals()), use_loop(np, {reduction}))[1]")
    assert use_loop(compiled("numpy._core._multiarray_umath"), reduction) == want


def test_references():
    np = compiled("numpy._core._multiarray_umath")
    d = np.dtype("f8")
    gc.collect()
    before = sys.getrefcount(np.add), sys.getrefcount(d)
    for i in range(1000):
        capsule = np.add._resolve_dtypes_and_context((d, d, None))[1]
        if i % 2:
            np.add._get_strided_loop(capsule)
        del capsule
        np.add.resolve_dtypes((d, d, None))
    gc.collect()
    after = sys.getrefcount(np.add), sys.getrefcount(d)
    assert abs(after[0] - before[0]) < 5 and abs(after[1] - before[1]) < 5
