# Compatibility with NumPy

rustynumpy is tested with NumPy's own tests, in which only the names of the package
and of its shared library have been changed. This is how many of those that pass
with NumPy 2.5.3 also pass with rustynumpy 0.1.0:

**48216 of 50396 tests, 95.67 %**

NumPy ran them with Python 3.13.18 on Linux x86_64, and rustynumpy with
Python 3.13.18 on Linux x86_64. Another 659 tests do not pass with NumPy
there, most of them because they are skipped where something that they need is not
available, such as a compiler or a lot of memory. They are not counted. Neither are
the tests of f2py, which is not a part of rustynumpy.

| Test file | NumPy | passed | failed | error | crashed | skipped | missing |  |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `_core/tests/test__exceptions.py` | 11 | 11 |  |  |  |  |  | 100 % |
| `_core/tests/test_abc.py` | 5 | 5 |  |  |  |  |  | 100 % |
| `_core/tests/test_api.py` | 59 | 59 |  |  |  |  |  | 100 % |
| `_core/tests/test_argparse.py` | 7 | 7 |  |  |  |  |  | 100 % |
| `_core/tests/test_array_api_info.py` | 15 | 15 |  |  |  |  |  | 100 % |
| `_core/tests/test_array_coercion.py` | 225 | 225 |  |  |  |  |  | 100 % |
| `_core/tests/test_arraymethod.py` | 40 | 40 |  |  |  |  |  | 100 % |
| `_core/tests/test_arrayobject.py` | 50 | 50 |  |  |  |  |  | 100 % |
| `_core/tests/test_arrayprint.py` | 132 | 132 |  |  |  |  |  | 100 % |
| `_core/tests/test_casting_floatingpoint_errors.py` | 211 | 210 |  |  |  |  | 1 | 99.53 % |
| `_core/tests/test_casting_unittests.py` | 960 | 960 |  |  |  |  |  | 100 % |
| `_core/tests/test_conversion_utils.py` | 28 | 28 |  |  |  |  |  | 100 % |
| `_core/tests/test_cpu_dispatcher.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `_core/tests/test_cpu_features.py` | 9 | 8 |  |  |  | 1 |  | 88.89 % |
| `_core/tests/test_custom_dtypes.py` | 54 | 54 |  |  |  |  |  | 100 % |
| `_core/tests/test_datetime.py` | 490 | 490 |  |  |  |  |  | 100 % |
| `_core/tests/test_defchararray.py` | 100 | 100 |  |  |  |  |  | 100 % |
| `_core/tests/test_deprecations.py` | 75 | 75 |  |  |  |  |  | 100 % |
| `_core/tests/test_dlpack.py` | 95 | 95 |  |  |  |  |  | 100 % |
| `_core/tests/test_dtype.py` | 1179 | 1177 | 2 |  |  |  |  | 99.83 % |
| `_core/tests/test_einsum.py` | 78 | 78 |  |  |  |  |  | 100 % |
| `_core/tests/test_errstate.py` | 6 | 6 |  |  |  |  |  | 100 % |
| `_core/tests/test_extint128.py` | 13 | 13 |  |  |  |  |  | 100 % |
| `_core/tests/test_finfo.py` | 30 | 30 |  |  |  |  |  | 100 % |
| `_core/tests/test_function_base.py` | 40 | 40 |  |  |  |  |  | 100 % |
| `_core/tests/test_getlimits.py` | 30 | 30 |  |  |  |  |  | 100 % |
| `_core/tests/test_half.py` | 39 | 39 |  |  |  |  |  | 100 % |
| `_core/tests/test_hashtable.py` | 36 | 36 |  |  |  |  |  | 100 % |
| `_core/tests/test_indexerrors.py` | 8 | 8 |  |  |  |  |  | 100 % |
| `_core/tests/test_indexing.py` | 106 | 106 |  |  |  |  |  | 100 % |
| `_core/tests/test_item_selection.py` | 294 | 294 |  |  |  |  |  | 100 % |
| `_core/tests/test_longdouble.py` | 25 | 25 |  |  |  |  |  | 100 % |
| `_core/tests/test_mem_overlap.py` | 25 | 25 |  |  |  |  |  | 100 % |
| `_core/tests/test_memmap.py` | 24 | 24 |  |  |  |  |  | 100 % |
| `_core/tests/test_multiarray.py` | 14251 | 14251 |  |  |  |  |  | 100 % |
| `_core/tests/test_multiprocessing.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `_core/tests/test_multithreading.py` | 34 | 34 |  |  |  |  |  | 100 % |
| `_core/tests/test_nditer.py` | 931 | 931 |  |  |  |  |  | 100 % |
| `_core/tests/test_nep50_promotions.py` | 442 | 442 |  |  |  |  |  | 100 % |
| `_core/tests/test_numeric.py` | 1706 | 1706 |  |  |  |  |  | 100 % |
| `_core/tests/test_numerictypes.py` | 138 | 138 |  |  |  |  |  | 100 % |
| `_core/tests/test_overrides.py` | 155 | 155 |  |  |  |  |  | 100 % |
| `_core/tests/test_print.py` | 19 | 19 |  |  |  |  |  | 100 % |
| `_core/tests/test_protocols.py` | 2 | 2 |  |  |  |  |  | 100 % |
| `_core/tests/test_records.py` | 45 | 45 |  |  |  |  |  | 100 % |
| `_core/tests/test_regression.py` | 422 | 421 |  |  |  | 1 |  | 99.76 % |
| `_core/tests/test_scalar_ctors.py` | 197 | 197 |  |  |  |  |  | 100 % |
| `_core/tests/test_scalar_methods.py` | 243 | 242 |  |  |  | 1 |  | 99.59 % |
| `_core/tests/test_scalarbuffer.py` | 79 | 79 |  |  |  |  |  | 100 % |
| `_core/tests/test_scalarinherit.py` | 6 | 6 |  |  |  |  |  | 100 % |
| `_core/tests/test_scalarmath.py` | 1581 | 1580 |  |  |  | 1 |  | 99.94 % |
| `_core/tests/test_scalarprint.py` | 34 | 29 |  |  |  |  | 5 | 85.29 % |
| `_core/tests/test_shape_base.py` | 213 | 213 |  |  |  |  |  | 100 % |
| `_core/tests/test_simd.py` | 2112 |  |  |  |  |  | 2112 | 0.00 % |
| `_core/tests/test_simd_module.py` | 36 |  |  |  |  | 36 |  | 0.00 % |
| `_core/tests/test_stringdtype.py` | 3007 | 3002 | 5 |  |  |  |  | 99.83 % |
| `_core/tests/test_strings.py` | 2025 | 2024 |  |  |  | 1 |  | 99.95 % |
| `_core/tests/test_ufunc.py` | 860 | 859 |  |  |  | 1 |  | 99.88 % |
| `_core/tests/test_umath.py` | 4710 | 4708 |  |  |  | 2 |  | 99.96 % |
| `_core/tests/test_umath_accuracy.py` | 41 | 41 |  |  |  |  |  | 100 % |
| `_core/tests/test_umath_complex.py` | 331 | 331 |  |  |  |  |  | 100 % |
| `_core/tests/test_unicode.py` | 76 | 76 |  |  |  |  |  | 100 % |
| `fft/tests/test_helper.py` | 8 | 8 |  |  |  |  |  | 100 % |
| `fft/tests/test_pocketfft.py` | 151 | 151 |  |  |  |  |  | 100 % |
| `lib/tests/test__datasource.py` | 26 | 26 |  |  |  |  |  | 100 % |
| `lib/tests/test__iotools.py` | 24 | 24 |  |  |  |  |  | 100 % |
| `lib/tests/test__version.py` | 8 | 8 |  |  |  |  |  | 100 % |
| `lib/tests/test_array_utils.py` | 4 | 4 |  |  |  |  |  | 100 % |
| `lib/tests/test_arraypad.py` | 616 | 616 |  |  |  |  |  | 100 % |
| `lib/tests/test_arraysetops.py` | 117 | 117 |  |  |  |  |  | 100 % |
| `lib/tests/test_arrayterator.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `lib/tests/test_format.py` | 43 | 43 |  |  |  |  |  | 100 % |
| `lib/tests/test_function_base.py` | 1423 | 1423 |  |  |  |  |  | 100 % |
| `lib/tests/test_histograms.py` | 68 | 68 |  |  |  |  |  | 100 % |
| `lib/tests/test_index_tricks.py` | 66 | 66 |  |  |  |  |  | 100 % |
| `lib/tests/test_io.py` | 215 | 214 |  |  |  | 1 |  | 99.53 % |
| `lib/tests/test_loadtxt.py` | 297 | 297 |  |  |  |  |  | 100 % |
| `lib/tests/test_mixins.py` | 11 | 11 |  |  |  |  |  | 100 % |
| `lib/tests/test_nanfunctions.py` | 1193 | 1193 |  |  |  |  |  | 100 % |
| `lib/tests/test_packbits.py` | 280 | 280 |  |  |  |  |  | 100 % |
| `lib/tests/test_polynomial.py` | 42 | 42 |  |  |  |  |  | 100 % |
| `lib/tests/test_recfunctions.py` | 51 | 51 |  |  |  |  |  | 100 % |
| `lib/tests/test_regression.py` | 25 | 24 | 1 |  |  |  |  | 96.00 % |
| `lib/tests/test_shape_base.py` | 77 | 77 |  |  |  |  |  | 100 % |
| `lib/tests/test_stride_tricks.py` | 78 | 78 |  |  |  |  |  | 100 % |
| `lib/tests/test_twodim_base.py` | 37 | 37 |  |  |  |  |  | 100 % |
| `lib/tests/test_type_check.py` | 51 | 51 |  |  |  |  |  | 100 % |
| `lib/tests/test_ufunclike.py` | 8 | 8 |  |  |  |  |  | 100 % |
| `lib/tests/test_utils.py` | 6 | 6 |  |  |  |  |  | 100 % |
| `linalg/tests/test_deprecations.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `linalg/tests/test_linalg.py` | 469 | 469 |  |  |  |  |  | 100 % |
| `linalg/tests/test_regression.py` | 16 | 16 |  |  |  |  |  | 100 % |
| `ma/tests/test_arrayobject.py` | 5 | 5 |  |  |  |  |  | 100 % |
| `ma/tests/test_core.py` | 4172 | 4172 |  |  |  |  |  | 100 % |
| `ma/tests/test_deprecations.py` | 5 | 5 |  |  |  |  |  | 100 % |
| `ma/tests/test_extras.py` | 103 | 103 |  |  |  |  |  | 100 % |
| `ma/tests/test_mrecords.py` | 24 | 24 |  |  |  |  |  | 100 % |
| `ma/tests/test_old_ma.py` | 41 | 41 |  |  |  |  |  | 100 % |
| `ma/tests/test_regression.py` | 13 | 13 |  |  |  |  |  | 100 % |
| `ma/tests/test_subclassing.py` | 16 | 16 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_defmatrix.py` | 44 | 44 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_interaction.py` | 23 | 23 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_masked_matrix.py` | 14 | 14 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_matrix_linalg.py` | 120 | 120 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_multiarray.py` | 2 | 2 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_numeric.py` | 2 | 2 |  |  |  |  |  | 100 % |
| `matrixlib/tests/test_regression.py` | 4 | 4 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_chebyshev.py` | 42 | 42 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_classes.py` | 243 | 243 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_hermite.py` | 35 | 35 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_hermite_e.py` | 35 | 35 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_laguerre.py` | 35 | 35 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_legendre.py` | 39 | 39 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_polynomial.py` | 41 | 41 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_polyutils.py` | 10 | 10 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_printing.py` | 78 | 78 |  |  |  |  |  | 100 % |
| `polynomial/tests/test_symbol.py` | 52 | 52 |  |  |  |  |  | 100 % |
| `random/tests/test_direct.py` | 95 | 95 |  |  |  |  |  | 100 % |
| `random/tests/test_generator_mt19937.py` | 322 | 322 |  |  |  |  |  | 100 % |
| `random/tests/test_generator_mt19937_regressions.py` | 19 | 19 |  |  |  |  |  | 100 % |
| `random/tests/test_random.py` | 142 | 142 |  |  |  |  |  | 100 % |
| `random/tests/test_randomstate.py` | 181 | 181 |  |  |  |  |  | 100 % |
| `random/tests/test_randomstate_regression.py` | 21 | 21 |  |  |  |  |  | 100 % |
| `random/tests/test_regression.py` | 21 | 21 |  |  |  |  |  | 100 % |
| `random/tests/test_seed_sequence.py` | 3 | 3 |  |  |  |  |  | 100 % |
| `random/tests/test_smoke.py` | 545 | 545 |  |  |  |  |  | 100 % |
| `testing/tests/test_utils.py` | 150 | 150 |  |  |  |  |  | 100 % |
| `tests/test__all__.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `tests/test_configtool.py` | 5 |  |  | 5 |  |  |  | 0.00 % |
| `tests/test_ctypeslib.py` | 24 | 24 |  |  |  |  |  | 100 % |
| `tests/test_lazyloading.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `tests/test_matlib.py` | 8 | 8 |  |  |  |  |  | 100 % |
| `tests/test_numpy_config.py` | 4 | 4 |  |  |  |  |  | 100 % |
| `tests/test_numpy_version.py` | 3 | 3 |  |  |  |  |  | 100 % |
| `tests/test_public_api.py` | 15 | 13 | 2 |  |  |  |  | 86.67 % |
| `tests/test_reloading.py` | 3 | 3 |  |  |  |  |  | 100 % |
| `tests/test_scripts.py` | 1 |  | 1 |  |  |  |  | 0.00 % |
| `tests/test_warnings.py` | 1 | 1 |  |  |  |  |  | 100 % |
| `typing/tests/test_isfile.py` | 1 |  | 1 |  |  |  |  | 0.00 % |
| `typing/tests/test_runtime.py` | 23 | 23 |  |  |  |  |  | 100 % |
| `Total` | 50396 | 48216 | 12 | 5 |  | 45 | 2118 | 95.67 % |

"crashed" includes tests that were stopped after too long a time, and "missing" are
tests that do not exist here, because they depend on something that NumPy has and
rustynumpy does not. Of the 2180 tests that do not pass, 2175 cannot, since
rustynumpy leaves out what they are about:

- `_simd`, which makes NumPy's internal vector instructions callable: 2148 in `_core/tests/test_simd.py`, `_core/tests/test_simd_module.py`
- a long double that is longer than a double: 10 in `_core/tests/test_casting_floatingpoint_errors.py`, `_core/tests/test_scalar_methods.py`, `_core/tests/test_scalarmath.py`, `_core/tests/test_scalarprint.py`, `_core/tests/test_umath.py`
- the header files of the C API: 6 in `lib/tests/test_regression.py`, `tests/test_configtool.py`
- the arena that NumPy keeps long strings of a StringDType array in: 5 in `_core/tests/test_stringdtype.py`
- f2py: 4 in `tests/test_public_api.py`, `tests/test_scripts.py`, `typing/tests/test_isfile.py`
- raw bytes that claim to contain objects: 1 in `_core/tests/test_dtype.py`
- dtypes that are nested in more than 100 levels: 1 in `_core/tests/test_dtype.py`

The other 5 are:

- `_core/tests/test_cpu_features.py::TestEnvPrivation::test_impossible_feature_disable`: skipped
- `_core/tests/test_regression.py::TestRegression::test_dot_big_stride`: skipped
- `_core/tests/test_strings.py::test_large_string_addition_error[S]`: xfailed
- `_core/tests/test_ufunc.py::TestUfunc::test_identityless_reduction_huge_array`: skipped
- `lib/tests/test_io.py::TestSaveTxt::test_large_zip`: skipped

This file is generated:

    python tools/numpy_tests.py prepare
    python tools/numpy_tests.py run --fresh
    python tools/numpy_tests.py report --write
