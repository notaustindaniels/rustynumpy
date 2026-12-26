# A0-lib: the rest of numpy.lib

662 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `lib/tests/test_function_base.py`: 485 of 1496
* `lib/tests/test_nanfunctions.py`: 58 of 1279
* `lib/tests/test_histograms.py`: 57 of 69
* `lib/tests/test_arraypad.py`: 45 of 617
* `lib/tests/test_polynomial.py`: 7 of 42
* `lib/tests/test_twodim_base.py`: 5 of 37
* `lib/tests/test_regression.py`: 3 of 25
* `lib/tests/test_index_tricks.py`: 2 of 66

## Causes to fix

* **649×** NotImplementedError: DType classes are not ported yet  (also 213 tests of other areas: dtype, linear, numeric, umath, array, sort, ufunc, string, linalg, libio, ma, misc, random)
    - `lib/tests/test_arraypad.py::TestConditionalShortcuts::test_zero_padding_shortcuts[linear_ramp]`: function_base.py:141: NotImplementedError: DType classes are not ported yet
    - `lib/tests/test_arraypad.py::TestLinearRamp::test_check_2d`: function_base.py:141: NotImplementedError: DType classes are not ported yet
    - `lib/tests/test_arraypad.py::TestLinearRamp::test_check_simple`: function_base.py:141: NotImplementedError: DType classes are not ported yet
    - `lib/tests/test_arraypad.py::TestLinearRamp::test_end_values`: function_base.py:141: NotImplementedError: DType classes are not ported yet
    - ... and 127 more test functions
* **1×** xfailed, in NumPy xpassed
    - `lib/tests/test_arraypad.py::TestLinearRamp::test_object_array`: xfailed, in NumPy xpassed
* **1×** NotImplementedError: DType classes are not ported yet Failing test case: test_linear_interpolation_formula_bounded( # The test always failed when commented part
    - `lib/tests/test_function_base.py::TestLerp::test_linear_interpolation_formula_bounded`: _function_base_impl.py:4610: NotImplementedError: DType classes are not ported yet Failing test case: test_linear_interpolation_formula_bounded( # The test always failed when commented parts were varied together. self=<numpy.lib.tests.test_function_base.TestLerp object at 0x7f4efad77d90>, t=0.0, # o
* **1×** NotImplementedError: DType classes are not ported yet Failing test case: test_linear_interpolation_formula_monotonic( # The test always failed when commented pa
    - `lib/tests/test_function_base.py::TestLerp::test_linear_interpolation_formula_monotonic`: _function_base_impl.py:4610: NotImplementedError: DType classes are not ported yet Failing test case: test_linear_interpolation_formula_monotonic( # The test always failed when commented parts were varied together. self=<numpy.lib.tests.test_function_base.TestLerp object at 0x7f4efad77c50>, t0=0.0, 
* **1×** NotImplementedError: DType classes are not ported yet Failing test case: test_linear_interpolation_formula_symmetric( # The test always failed when commented pa
    - `lib/tests/test_function_base.py::TestLerp::test_linear_interpolation_formula_symmetric`: _function_base_impl.py:4610: NotImplementedError: DType classes are not ported yet Failing test case: test_linear_interpolation_formula_symmetric( # The test always failed when commented parts were varied together. self=<numpy.lib.tests.test_function_base.TestLerp object at 0x7f4efacf4c30>, t=0.0, #
* **1×** NotImplementedError: DType classes are not ported yet Failing test case: test_quantile_monotonic_hypo( self=<numpy.lib.tests.test_function_base.TestQuantile obj
    - `lib/tests/test_function_base.py::TestQuantile::test_quantile_monotonic_hypo`: _function_base_impl.py:4610: NotImplementedError: DType classes are not ported yet Failing test case: test_quantile_monotonic_hypo( self=<numpy.lib.tests.test_function_base.TestQuantile object at 0x7f4efaab2120>, arr=array([0., 0., 0.]), # or any other generated value ) You can reproduce this test c

## Causes that another area fixes in this round (leave them alone)

* 5× NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet -> A0-linalg
* 1× TypeError: arange() not supported for inputs with DType <class '...'>. -> A0-datetime
* 1× NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet -> A0-libio
* 1× NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet -> A0-linalg
