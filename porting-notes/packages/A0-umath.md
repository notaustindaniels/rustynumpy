# A0-umath: mathematical functions, half and long double

10 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_umath.py`: 6 of 4770
* `_core/tests/test_longdouble.py`: 4 of 34

## Causes to fix

* **3×** passed, in NumPy skipped
    - `_core/tests/test_longdouble.py::test_array_repr`: passed, in NumPy skipped
    - `_core/tests/test_longdouble.py::test_format`: passed, in NumPy skipped
    - `_core/tests/test_longdouble.py::test_percent`: passed, in NumPy skipped
* **2×** skipped, in NumPy passed
    - `_core/tests/test_umath.py::test_nextafterl`: skipped, in NumPy passed
    - `_core/tests/test_umath.py::test_spacingl`: skipped, in NumPy passed
* **1×** NotImplementedError: numpy._core._umath_tests.replace_loop is not ported yet
    - `_core/tests/test_umath.py::TestReplaceLoopBySignature::test_replace_loop`: test_umath.py:5187: NotImplementedError: numpy._core._umath_tests.replace_loop is not ported yet

## Causes that another area fixes in this round (leave them alone)

* 3× NotImplementedError: DType classes are not ported yet -> A0-lib
* 1× NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet -> A0-libio
