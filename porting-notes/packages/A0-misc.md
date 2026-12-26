# A0-misc: polynomials, numpy.testing, the package itself

353 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `polynomial/tests/test_classes.py`: 109 of 243
* `polynomial/tests/test_chebyshev.py`: 42 of 42
* `polynomial/tests/test_polynomial.py`: 41 of 41
* `polynomial/tests/test_legendre.py`: 39 of 39
* `polynomial/tests/test_hermite.py`: 35 of 35
* `polynomial/tests/test_hermite_e.py`: 35 of 35
* `polynomial/tests/test_laguerre.py`: 35 of 35
* `testing/tests/test_utils.py`: 10 of 150
* `tests/test_configtool.py`: 5 of 5
* `polynomial/tests/test_symbol.py`: 1 of 52
* `tests/test_public_api.py`: 1 of 15
  The whole file cannot be loaded: einsumfunc.py:1608: RuntimeError: einsum is not ported yet
  The whole file cannot be loaded: function_base.py:141: NotImplementedError: DType classes are not ported yet
  The whole file cannot be loaded: function_base.py:141: NotImplementedError: DType classes are not ported yet
  The whole file cannot be loaded: function_base.py:141: NotImplementedError: DType classes are not ported yet
  The whole file cannot be loaded: function_base.py:141: NotImplementedError: DType classes are not ported yet
  The whole file cannot be loaded: einsumfunc.py:1608: RuntimeError: einsum is not ported yet

## Causes to fix

* **227×** missing, in NumPy passed
    - `polynomial/tests/test_chebyshev.py::TestArithmetic::test_chebadd`: missing, in NumPy passed
    - `polynomial/tests/test_chebyshev.py::TestArithmetic::test_chebdiv`: missing, in NumPy passed
    - `polynomial/tests/test_chebyshev.py::TestArithmetic::test_chebmul`: missing, in NumPy passed
    - `polynomial/tests/test_chebyshev.py::TestArithmetic::test_chebmulx`: missing, in NumPy passed
    - ... and 223 more test functions
* **6×** Failed at test_classes.py:145
    - `polynomial/tests/test_classes.py::test_bad_conditioned_fit[Chebyshev]`: test_classes.py:145: Failed: DID NOT WARN. No warnings of type (<class 'numpy.exceptions.RankWarning'>,) were emitted. Emitted warnings: [].
* **3×** skipped, in NumPy passed
    - `tests/test_configtool.py::TestNumpyConfig::test_configtool_version`: skipped, in NumPy passed
    - `tests/test_configtool.py::test_pkg_config_config_exists`: skipped, in NumPy passed
    - `tests/test_configtool.py::test_pkg_config_entrypoint`: skipped, in NumPy passed
* **2×** skipped, in NumPy failed
    - `tests/test_configtool.py::TestNumpyConfig::test_configtool_cflags`: skipped, in NumPy failed
    - `tests/test_configtool.py::TestNumpyConfig::test_configtool_pkgconfigdir`: skipped, in NumPy failed
* **1×** AttributeError: module 'numpy.linalg.lapack_lite' has no attribute 'str'
    - `tests/test_public_api.py::test___qualname___and___module___attribute`: test_public_api.py:669: AttributeError: module 'numpy.linalg.lapack_lite' has no attribute 'str'

## Causes that another area fixes in this round (leave them alone)

* 113× NotImplementedError: DType classes are not ported yet -> A0-lib
* 1× NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet -> A0-linalg
