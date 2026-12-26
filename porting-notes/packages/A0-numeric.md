# A0-numeric: numpy._core.numeric and printing: creation, comparison, correlate, statistics, records, array printing, regressions

45 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_function_base.py`: 37 of 40
* `_core/tests/test_regression.py`: 6 of 422
* `_core/tests/test_numeric.py`: 2 of 1708

## Causes to fix


## Causes that another area fixes in this round (leave them alone)

* 44× NotImplementedError: DType classes are not ported yet -> A0-lib
* 1× RuntimeError: einsum is not ported yet -> A0-linear
