# A1-lib: the rest of numpy.lib

10 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `lib/tests/test_polynomial.py`: 7 of 42
* `lib/tests/test_regression.py`: 2 of 25
* `lib/tests/test_function_base.py`: 1 of 1496

## Causes to fix

* **6×** NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet  (also 11 tests of other areas: linalg, misc)
    - `lib/tests/test_polynomial.py::TestPolynomial::test_poly`: _linalg.py:1260: NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet
    - `lib/tests/test_polynomial.py::TestPolynomial::test_poly_int_overflow`: _linalg.py:1260: NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet
    - `lib/tests/test_polynomial.py::TestPolynomial::test_roots`: _linalg.py:1260: NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet
    - `lib/tests/test_polynomial.py::TestPolynomial::test_roots_dtype[float32]`: _linalg.py:1260: NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet

## Causes that another area fixes in this round (leave them alone)

* 2× NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet -> A1-linalg
* 1× TypeError: arange() not supported for inputs with DType <class '...'>. -> A1-datetime
* 1× NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet -> A1-libio
