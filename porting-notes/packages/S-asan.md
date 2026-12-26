# S-asan: NumPy's test suite under AddressSanitizer

Build the extension with `-Zsanitizer=address` (nightly toolchain, rust-src is installed: `-Zbuild-std` if the standard library should be instrumented too) and run it in the normal Python:
the runtime has to be loaded first (`LD_PRELOAD` of a shared libasan of clang or gcc 13; `-Zexternal-clangrt` keeps rustc from linking its static one), `ASAN_OPTIONS=detect_leaks=0:allocator_may_return_null=1:handle_segv=0 ...`, `PYTHONMALLOC=malloc` so that Python's objects are watched, too.
1. Make it a mode of `$S/bin/accept` (`--asan`: own profile or target directory, `ulimit` on memory, two processes, longer time limit) and commit what belongs into the repository (`tools/acceptance/README` or `docs/TESTING.md`: how to do it).
   Replace `$S/bin/accept` in one step (write a new file, then `mv`).
2. Run **all** of NumPy's suite, and all of `crates/python/tests`. Every report is a defect: find the cause, fix it (small fixes yourself wherever they are; tell exactly what you changed), add a test that shows it. Tests that need more memory than there is may be left out, by name.
3. The same with overflow checks and debug assertions switched on (`accept --debug`): every panic is a defect.
4. Reference counts: a script `tools/python/leaks.py` that runs each test function of `crates/python/tests` and a selection of NumPy's test files (test_indexing, test_multiarray, test_ufunc, test_dtype, test_casting_unittests, test_nditer, test_stringdtype, test_umath, test_datetime, test_regression, random, linalg) several times
   and compares memory (`tracemalloc`, `resource`, `len(gc.get_objects())`, `sys.getrefcount` of None, True, small ints, dtype singletons, `np.ndarray`) between rounds; find the leaks and fix them. Leaks that NumPy has as well are reported, not fixed.
