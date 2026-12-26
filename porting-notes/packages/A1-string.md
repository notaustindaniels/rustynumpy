# A1-string: text: string ufuncs, numpy.char, StringDType

14 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_stringdtype.py`: 13 of 3013
* `_core/tests/test_strings.py`: 1 of 2072

## Causes to fix

* **2×** passed, in NumPy xfailed
    - `_core/tests/test_stringdtype.py::test_cfloat_casts[clongdouble]`: passed, in NumPy xfailed
    - `_core/tests/test_stringdtype.py::test_float_casts[longdouble]`: passed, in NumPy xfailed
* **1×** AssertionError at test_stringdtype.py:2440
    - `_core/tests/test_stringdtype.py::TestImplementation::test_arena_no_reuse_after_short`: test_stringdtype.py:2440: AssertionError: Arrays are not equal Mismatched elements: 2 / 4 (50%) Mismatch at indices: [2]: True (ACTUAL), False (DESIRED) [3]: True (ACTUAL), False (DESIRED) ACTUAL: array([False, False, True, True]) DESIRED: array(False)
* **1×** AssertionError at test_stringdtype.py:2396
    - `_core/tests/test_stringdtype.py::TestImplementation::test_arena_reuse_for_shorter`: test_stringdtype.py:2396: AssertionError: Arrays are not equal Mismatched elements: 1 / 4 (25%) Mismatch at index: [1]: True (ACTUAL), False (DESIRED) ACTUAL: array([ True, True, True, True]) DESIRED: array([ True, False, True, True])
* **1×** AssertionError at test_stringdtype.py:2419
    - `_core/tests/test_stringdtype.py::TestImplementation::test_arena_reuse_if_possible`: test_stringdtype.py:2419: AssertionError: Arrays are not equal Mismatched elements: 2 / 4 (50%) Mismatch at indices: [1]: True (ACTUAL), False (DESIRED) [2]: True (ACTUAL), False (DESIRED) ACTUAL: array([ True, True, True, True]) DESIRED: array([ True, False, False, True])
* **1×** assert np.uint64(140516507803024) == 1 at test_stringdtype.py:2351
    - `_core/tests/test_stringdtype.py::TestImplementation::test_copy`: test_stringdtype.py:2351: assert np.uint64(140516507803024) == 1
* **1×** AssertionError at test_stringdtype.py:2320
    - `_core/tests/test_stringdtype.py::TestImplementation::test_setup`: test_stringdtype.py:2320: AssertionError: Arrays are not equal Mismatched elements: 1 / 4 (25%) Mismatch at index: [1]: False (ACTUAL), True (DESIRED) ACTUAL: array([False, False, False, False]) DESIRED: array([False, True, False, False])
* **1×** AssertionError at test_stringdtype.py:974
    - `_core/tests/test_stringdtype.py::test_astype_copy_false`: test_stringdtype.py:974: AssertionError: assert StringDType() is StringDType() + where StringDType() = array(['hello', 'world'], dtype=StringDType()).dtype + where array(['hello', 'world'], dtype=StringDType()) = <built-in method astype of numpy.ndarray object at 0x7fcc9ff97d20>(StringDType(), copy=
* **1×** AssertionError at test_stringdtype.py:957
    - `_core/tests/test_stringdtype.py::test_create_with_copy_none`: test_stringdtype.py:957: AssertionError: assert array(['abc', 'def', 'ghighighighighighighighighighi',\n 'A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A¢☃€ 😊A...AbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbcAbc',\n 'DEF'], dtype=StringDType()) is None + where array
* **1×** Failed at test_stringdtype.py:172
    - `_core/tests/test_stringdtype.py::test_create_with_failing_na_comparison`: test_stringdtype.py:172: Failed: DID NOT RAISE RuntimeError
* **1×** AssertionError at test_stringdtype.py:889
    - `_core/tests/test_stringdtype.py::test_nditer_copy_and_writeback`: test_stringdtype.py:889: AssertionError: assert StringDType() is StringDType() + where StringDType() = array(['ZZZZZZZZZZZZZZZZZZZZ', 'YYYYYYYYYYYYYYYYYYYYYYYYY'],\n dtype=StringDType()).dtype
* **1×** AssertionError at test_stringdtype.py:2913
    - `_core/tests/test_stringdtype.py::test_nditer_distinct_allocators`: test_stringdtype.py:2913: AssertionError: assert StringDType() is StringDType() + where StringDType() = array('AAAAAAAAAA000000', dtype=StringDType()).dtype
* **1×** Failed at test_stringdtype.py:2581
    - `_core/tests/test_stringdtype.py::test_view_distinct_instance`: test_stringdtype.py:2581: Failed: DID NOT RAISE TypeError
* **1×** 
    - `_core/tests/test_strings.py::test_large_string_addition_error[S]`: worker 'gw0' crashed while running '_core/tests/test_strings.py::test_large_string_addition_error[S]'
