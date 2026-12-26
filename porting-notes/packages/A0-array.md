# A0-array: the ndarray object: creation, attributes, methods, flags, buffers, pickling, file input and output, coercion

58 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_multiarray.py`: 55 of 14271
* `_core/tests/test_multithreading.py`: 3 of 34

## Causes to fix

* **4×** AssertionError at test_multiarray.py:1339
    - `_core/tests/test_multiarray.py::TestCreation::test_object_initialized_to_None[<lambda>-(2,3)O]`: test_multiarray.py:1339: AssertionError: assert b'\x00\x00\x0...0\x00\x00\x00' == b'\xa0\xed2\x...0\x00\x00\x00' At index 0 diff: b'\x00' != b'\xa0' Use -v to get more diff
* **1×** numpy._core._exceptions._UFuncNoLoopError: ufunc 'greater_equal'...'numpy.dtypes.VoidDType'>, <class '...'>) -> None
    - `_core/tests/test_multiarray.py::TestDtypedescr::test_structured_non_void`: arrayprint.py:1320: numpy._core._exceptions._UFuncNoLoopError: ufunc 'greater_equal' did not contain a loop with signature matching types (<class 'numpy.dtypes.VoidDType'>, <class 'numpy.dtypes._PyLongDType'>) -> None
* **1×** AssertionError at test_multiarray.py:1856
    - `_core/tests/test_multiarray.py::TestStructured::test_structured_asarray_is_view`: test_multiarray.py:1856: AssertionError: assert False + where False = C_CONTIGUOUS : True\n F_CONTIGUOUS : True\n OWNDATA : False\n WRITEABLE : True\n ALIGNED : True\n WRITEBACKIFCOPY : False\n.owndata + where C_CONTIGUOUS : True\n F_CONTIGUOUS : True\n OWNDATA : False\n WRITEABLE : True\n ALIGNED :
* **1×** AssertionError at test_multiarray.py:2016
    - `_core/tests/test_multiarray.py::TestZeroSizeFlexible::test_pickle`: test_multiarray.py:2016: AssertionError: Items are not equal: ACTUAL: dtype('S') DESIRED: dtype('S1')
* **1×** assert False + where False = C_CONTIGUOUS  at test_multiarray.py:9731
    - `_core/tests/test_multiarray.py::test_interface_nullptr[iface0]`: test_multiarray.py:9731: assert False + where False = C_CONTIGUOUS : True\n F_CONTIGUOUS : True\n OWNDATA : False\n WRITEABLE : False\n ALIGNED : True\n WRITEBACKIFCOPY : False\n.owndata + where C_CONTIGUOUS : True\n F_CONTIGUOUS : True\n OWNDATA : False\n WRITEABLE : False\n ALIGNED : True\n WRITEB
* **1×** AssertionError at test_multiarray.py:9731
    - `_core/tests/test_multiarray.py::test_interface_nullptr[iface1]`: test_multiarray.py:9731: AssertionError: assert False + where False = C_CONTIGUOUS : True\n F_CONTIGUOUS : True\n OWNDATA : False\n WRITEABLE : False\n ALIGNED : True\n WRITEBACKIFCOPY : False\n.owndata + where C_CONTIGUOUS : True\n F_CONTIGUOUS : True\n OWNDATA : False\n WRITEABLE : False\n ALIGNED
* **1×** AssertionError at test_multithreading.py:328
    - `_core/tests/test_multithreading.py::test_structured_advanced_indexing`: test_multithreading.py:328: AssertionError: assert dtype([('f0', [('f0', [('f0', '<f8')]), ('f1', [('f0', '<f8')])]), ('f1', [('f0', [('f0', '<f8')]), ('f1', [('f0', '<f8')])])]) is dtype([('f0', [('f0', [('f0', '<f8')]), ('f1', [('f0', '<f8')])]), ('f1', [('f0', [('f0', '<f8')]), ('f1', [('f0', '<f
* **1×** AssertionError at test_multithreading.py:351
    - `_core/tests/test_multithreading.py::test_structured_threadsafety2`: test_multithreading.py:351: AssertionError: assert dtype([('f0', [('f0', [('f0', '<f8')])]), ('f1', [('f0', [('f0', '<f8')])])]) is dtype([('f0', [('f0', [('f0', '<f8')])]), ('f1', [('f0', [('f0', '<f8')])])]) + where dtype([('f0', [('f0', [('f0', '<f8')])]), ('f1', [('f0', [('f0', '<f8')])])]) = ar

## Causes that another area fixes in this round (leave them alone)

* 34× NotImplementedError: DType classes are not ported yet -> A0-lib
* 12× NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet -> A0-libio
* 1× NotImplementedError: numpy.linalg._umath_linalg.eigvalsh_lo is not ported yet -> A0-linalg
