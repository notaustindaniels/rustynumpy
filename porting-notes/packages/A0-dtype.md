# A0-dtype: dtypes, casting, promotion, limits

6 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_custom_dtypes.py`: 3 of 54
* `_core/tests/test_casting_floatingpoint_errors.py`: 1 of 211
* `_core/tests/test_dtype.py`: 1 of 1180
* `_core/tests/test_nep50_promotions.py`: 1 of 443

## Causes to fix

* **1×** missing, in NumPy passed
    - `_core/tests/test_casting_floatingpoint_errors.py::test_floatingpoint_errors_casting[longdouble-to-f8]`: missing, in NumPy passed
* **1×** numpy._core._exceptions._UFuncNoLoopError: ufunc 'conjugate'...'numpy._ScaledFloatTestDType'> -> None
    - `_core/tests/test_custom_dtypes.py::TestSFloat::test_conjugate`: test_custom_dtypes.py:491: numpy._core._exceptions._UFuncNoLoopError: ufunc 'conjugate' did not contain a loop with signature matching types <class 'numpy._ScaledFloatTestDType'> -> None
* **1×** Failed at test_custom_dtypes.py:76
    - `_core/tests/test_custom_dtypes.py::TestSFloat::test_structured_field_place_and_flat_raise`: test_custom_dtypes.py:76: Failed: DID NOT RAISE TypeError
* **1×** AssertionError at test_dtype.py:629
    - `_core/tests/test_dtype.py::TestRecord::test_nonstructured_with_object`: test_dtype.py:629: AssertionError: assert False + where False = dtype('V8').hasobject + where dtype('V8') = rec.array([],\n dtype=|V8).dtype
* **1×** passed, in NumPy skipped
    - `_core/tests/test_nep50_promotions.py::test_nep50_weak_integers_with_inexact[g]`: passed, in NumPy skipped

## Causes that another area fixes in this round (leave them alone)

* 1× NotImplementedError: DType classes are not ported yet -> A0-lib
