# A0-rest: sorting, searching, selecting: sort, argsort, partition, lexsort, argmax, take, choose, putmask, nonzero; datetime64, timedelta64, busday functions; masked arrays

6 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `ma/tests/test_extras.py`: 3 of 103
* `_core/tests/test_multiarray.py`: 1 of 14271
* `_core/tests/test_datetime.py`: 1 of 494
* `ma/tests/test_core.py`: 1 of 4174

## Causes to fix

* **1×** TypeError: arange() not supported for inputs with DType <class '...'>.  (also 1 tests of other areas: lib)
    - `_core/tests/test_datetime.py::TestDateTime::test_datetime_arange`: test_datetime.py:2323: TypeError: arange() not supported for inputs with DType <class 'numpy.dtypes.DateTime64DType'>.
* **1×** AssertionError at test_core.py:5050
    - `ma/tests/test_core.py::TestMaskedArrayFunctions::test_make_mask_descr`: test_core.py:5050: AssertionError

## Causes that another area fixes in this round (leave them alone)

* 2× NotImplementedError: DType classes are not ported yet -> A0-lib
* 2× NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet -> A0-linalg
