# A1-index: indexing, assignment, memory overlap, memmap

5 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_mem_overlap.py`: 5 of 25

## Causes to fix

* **5×** AssertionError at test_mem_overlap.py:597
    - `_core/tests/test_mem_overlap.py::TestUFunc::test_binary_ufunc_accumulate_fuzz`: test_mem_overlap.py:597: AssertionError: Arrays are not equal Mismatched elements: 89 / 91 (97.8%) First 5 mismatches are at indices: [0, 1]: -20050 (ACTUAL), 1935 (DESIRED) [0, 2]: 24301 (ACTUAL), 8625 (DESIRED) [0, 3]: -15542 (ACTUAL), -3305 (DESIRED) [0, 4]: -21148 (ACTUAL), 12009 (DESIRED) [0, 5
    - `_core/tests/test_mem_overlap.py::TestUFunc::test_binary_ufunc_reduce_fuzz`: test_mem_overlap.py:597: AssertionError: Arrays are not equal Mismatched elements: 54 / 56 (96.4%) First 5 mismatches are at indices: [0, 1]: -8676 (ACTUAL), -7227 (DESIRED) [0, 2]: 20346 (ACTUAL), 25629 (DESIRED) [0, 3]: -20276 (ACTUAL), 10951 (DESIRED) [0, 4]: -20188 (ACTUAL), -30479 (DESIRED) [0,
    - `_core/tests/test_mem_overlap.py::TestUFunc::test_binary_ufunc_reduceat_fuzz`: test_mem_overlap.py:597: AssertionError: Arrays are not equal Mismatched elements: 675 / 728 (92.7%) First 5 mismatches are at indices: [0, 0, 1]: -22690 (ACTUAL), 20845 (DESIRED) [0, 0, 2]: -19770 (ACTUAL), -12250 (DESIRED) [0, 0, 3]: -5146 (ACTUAL), 2183 (DESIRED) [0, 0, 4]: -8275 (ACTUAL), -4636 
    - `_core/tests/test_mem_overlap.py::TestUFunc::test_unary_ufunc_call_complex_fuzz`: test_mem_overlap.py:597: AssertionError: Arrays are not equal Mismatched elements: 312 / 728 (42.9%) First 5 mismatches are at indices: [0, 0, 4]: (6.953355807835e-310+1.047858586652224e-309j) (ACTUAL), 1.047858586652224e-309j (DESIRED) [0, 0, 5]: (6.953355807835e-310+1.048091954382693e-309j) (ACTUA
    - ... and 1 more test functions
