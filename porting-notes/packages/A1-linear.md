# A1-linear: products of arrays, einsum, nditer: dot, matmul, vdot, inner, einsum, nditer, neighbourhood iterators

84 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_einsum.py`: 69 of 78
* `_core/tests/test_multiarray.py`: 14 of 14271
* `_core/tests/test_nditer.py`: 1 of 933

## Causes to fix

* **69×** RuntimeError: einsum is not ported yet  (also 9 tests of other areas: numeric, ufunc)
    - `_core/tests/test_einsum.py::TestEinsum::test_broadcasting_dot_cases`: einsumfunc.py:1608: RuntimeError: einsum is not ported yet
    - `_core/tests/test_einsum.py::TestEinsum::test_collapse`: einsumfunc.py:1608: RuntimeError: einsum is not ported yet
    - `_core/tests/test_einsum.py::TestEinsum::test_combined_views_mapping`: einsumfunc.py:1608: RuntimeError: einsum is not ported yet
    - `_core/tests/test_einsum.py::TestEinsum::test_complex`: einsumfunc.py:1608: RuntimeError: einsum is not ported yet
    - ... and 44 more test functions
* **10×** NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator is not ported yet
    - `_core/tests/test_multiarray.py::TestNeighborhoodIter::test_circular[float]`: test_multiarray.py:8579: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator is not ported yet
    - `_core/tests/test_multiarray.py::TestNeighborhoodIter::test_mirror2d[float]`: test_multiarray.py:8541: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator is not ported yet
    - `_core/tests/test_multiarray.py::TestNeighborhoodIter::test_mirror[float]`: test_multiarray.py:8569: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator is not ported yet
    - `_core/tests/test_multiarray.py::TestNeighborhoodIter::test_simple2d[float]`: test_multiarray.py:8508: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator is not ported yet
    - ... and 1 more test functions
* **4×** NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator_oob is not ported yet
    - `_core/tests/test_multiarray.py::TestStackedNeighborhoodIter::test_simple_circular`: test_multiarray.py:8670: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator_oob is not ported yet
    - `_core/tests/test_multiarray.py::TestStackedNeighborhoodIter::test_simple_const`: test_multiarray.py:8598: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator_oob is not ported yet
    - `_core/tests/test_multiarray.py::TestStackedNeighborhoodIter::test_simple_mirror`: test_multiarray.py:8622: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator_oob is not ported yet
    - `_core/tests/test_multiarray.py::TestStackedNeighborhoodIter::test_simple_strict_within`: test_multiarray.py:8715: NotImplementedError: numpy._core._multiarray_tests.test_neighborhood_iterator_oob is not ported yet
* **1×** NotImplementedError: numpy._core._multiarray_tests.test_nditer_too_large is not ported yet
    - `_core/tests/test_nditer.py::test_iter_too_large_with_multiindex`: test_nditer.py:3339: NotImplementedError: numpy._core._multiarray_tests.test_nditer_too_large is not ported yet
