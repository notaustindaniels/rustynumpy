# A0-ufunc: the ufunc machinery: calls, reductions, overrides, error state

16 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_ufunc.py`: 13 of 867
* `_core/tests/test_overrides.py`: 3 of 155

## Causes to fix

* **1×** assert np.False_ + where np.False_ = <function all at 0x..>(array([-1, -1..., dtype=int32) == [-1, -1, -1, -200, -1] + where <function all at 0x..> = np.all Use -v to get more diff) at test_ufunc.py:2266
    - `_core/tests/test_ufunc.py::TestUfunc::test_ufunc_at_negative`: test_ufunc.py:2266: assert np.False_ + where np.False_ = <function all at 0x7ff9e83cd830>(array([-1, -1..., dtype=int32) == [-1, -1, -1, -200, -1] + where <function all at 0x7ff9e83cd830> = np.all Use -v to get more diff)
* **1×** TypeError: ufunc 'test_add'...''safe''
    - `_core/tests/test_ufunc.py::TestUfunc::test_ufunc_custom_out`: test_ufunc.py:2055: TypeError: ufunc 'test_add' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''

## Causes that another area fixes in this round (leave them alone)

* 8× RuntimeError: einsum is not ported yet -> A0-linear
* 3× NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet -> A0-libio
* 2× NotImplementedError: numpy.linalg._umath_linalg.det is not ported yet -> A0-linalg
* 1× NotImplementedError: DType classes are not ported yet -> A0-lib
