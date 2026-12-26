# A0-libio: numpy.lib files: npy, npz, loadtxt, savetxt, genfromtxt, records

354 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `lib/tests/test_loadtxt.py`: 288 of 301
* `lib/tests/test_io.py`: 66 of 215

## Causes to fix

* **330×** NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet  (also 17 tests of other areas: umath, array, ufunc, lib)
    - `lib/tests/test_io.py::TestFromTxt::test_array`: _npyio_impl.py:1035: NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet
    - `lib/tests/test_io.py::TestFromTxt::test_ndmin_keyword[0]`: _npyio_impl.py:1035: NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet
    - `lib/tests/test_io.py::TestFromTxt::test_skiprows`: _npyio_impl.py:1035: NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet
    - `lib/tests/test_io.py::TestFromTxt::test_unpack_float_data`: _npyio_impl.py:1035: NotImplementedError: numpy._core._multiarray_umath._load_from_filelike is not ported yet
    - ... and 128 more test functions
* **18×** Failed at test_loadtxt.py:648
    - `lib/tests/test_loadtxt.py::test_warn_on_no_data[None-0-# 1 2 3\\n# 4 5 6\\n]`: test_loadtxt.py:648: Failed: DID NOT WARN. No warnings of type (<class 'UserWarning'>,) were emitted. Emitted warnings: [].
* **2×** Failed at test_loadtxt.py:663
    - `lib/tests/test_loadtxt.py::test_warn_on_skipped_data[2]`: test_loadtxt.py:663: Failed: DID NOT WARN. No warnings of type (<class 'UserWarning'>,) were emitted. Emitted warnings: [].
* **1×** Failed at test_io.py:984
    - `lib/tests/test_io.py::TestLoadTxt::test_empty_file`: test_io.py:984: Failed: DID NOT WARN. No warnings of type (<class 'UserWarning'>,) were emitted. Emitted warnings: [].
* **1×** AssertionError at test_loadtxt.py:835
    - `lib/tests/test_loadtxt.py::TestCReaderUnitTests::test_filelike_read_fails`: test_loadtxt.py:835: AssertionError: Regex pattern did not match. Expected regex: 'Bad bad bad!' Actual message: 'numpy._core._multiarray_umath._load_from_filelike is not ported yet'
* **1×** AssertionError at test_loadtxt.py:810
    - `lib/tests/test_loadtxt.py::test_iterator_fails_getting_next_line`: test_loadtxt.py:810: AssertionError: Regex pattern did not match. Expected regex: 'Bad things happened!' Actual message: 'numpy._core._multiarray_umath._load_from_filelike is not ported yet'

## Causes that another area fixes in this round (leave them alone)

* 1× NotImplementedError: DType classes are not ported yet -> A0-lib
