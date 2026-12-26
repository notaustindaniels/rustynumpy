# A0-random: numpy.random

23 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `random/tests/test_generator_mt19937.py`: 7 of 322
* `random/tests/test_smoke.py`: 6 of 548
* `random/tests/test_generator_mt19937_regressions.py`: 2 of 19
* `random/tests/test_random.py`: 2 of 142
* `random/tests/test_randomstate.py`: 2 of 181
* `random/tests/test_randomstate_regression.py`: 2 of 21
* `random/tests/test_regression.py`: 2 of 21

## Causes to fix

* **13×** NotImplementedError: numpy.linalg._umath_linalg.svd_f is not ported yet  (also 11 tests of other areas: linalg)
    - `random/tests/test_generator_mt19937.py::TestRandomDist::test_multivariate_normal[svd]`: _linalg.py:1840: NotImplementedError: numpy.linalg._umath_linalg.svd_f is not ported yet
    - `random/tests/test_generator_mt19937.py::TestRandomDist::test_multivariate_normal_basic_stats[svd]`: _linalg.py:1840: NotImplementedError: numpy.linalg._umath_linalg.svd_f is not ported yet
    - `random/tests/test_generator_mt19937_regressions.py::TestRegression::test_multivariate_normal_size_types`: _linalg.py:1840: NotImplementedError: numpy.linalg._umath_linalg.svd_f is not ported yet
    - `random/tests/test_random.py::TestRandomDist::test_multivariate_normal`: _linalg.py:1840: NotImplementedError: numpy.linalg._umath_linalg.svd_f is not ported yet
    - ... and 9 more test functions
* **3×** ValueError: could not broadcast input array from shape (N,) into shape ()
    - `random/tests/test_generator_mt19937.py::TestRandomDist::test_choice_return_shape`: test_generator_mt19937.py:905: ValueError: could not broadcast input array from shape (2,) into shape ()
    - `random/tests/test_random.py::TestRandomDist::test_choice_return_shape`: test_random.py:455: ValueError: could not broadcast input array from shape (2,) into shape ()
    - `random/tests/test_randomstate.py::TestRandomDist::test_choice_return_shape`: test_randomstate.py:646: ValueError: could not broadcast input array from shape (2,) into shape ()

## Causes that another area fixes in this round (leave them alone)

* 3× NotImplementedError: DType classes are not ported yet -> A0-lib
* 2× NotImplementedError: numpy.linalg._umath_linalg.cholesky_lo is not ported yet -> A0-linalg
* 2× NotImplementedError: numpy.linalg._umath_linalg.eigh_lo is not ported yet -> A0-linalg
