# S-python: memory safety of the Python extension

Read SOUND.md. Area: `crates/python/src` (raw C API, PyO3, type slots). Attack with Python code; each attack becomes a test in `crates/python/tests/test_safety.py` (a crash must not end the test run: start a subprocess for the dangerous ones).
Questions, among others: every callback into Python (`__array__`, `__array_ufunc__`, `__eq__`, `__index__`, `__getitem__`, `__del__`, key functions, weakref callbacks, `gc` during allocation) can delete, resize (`a.resize(..., refcheck=False)`), re-type (`a.dtype = ...`, `a.shape = ...`, `a.strides = ...`) or free the array that is being worked on;
borrowed references kept across such calls; type slots called with a wrong `self`, with NULL, with uninitialised instances (`np.ndarray.__new__` without `__init__`, `object.__new__`-like tricks, subclasses, `copy.copy`, unpickling hostile state: `__setstate__` with wrong lengths, dtypes, negative sizes); buffer protocol: exports that outlive the array, `memoryview` over a freed
or resized array, foreign exporters that lie about sizes, `__array_interface__`/`__array_struct__`/DLPack with wrong shapes, null pointers and early release; garbage collection: `tp_traverse`/`tp_clear` complete, object arrays in cycles, no Python code run from traverse; `RefCell` or `Cell` borrow panics that can be reached from Python (each is a defect, although not unsound);
panics of any kind that reach the user as `PanicException`; reference counts of all return paths, also errors; GIL released while Python objects are touched; several threads on one array (`threading`, `test_multithreading.py`), `fork`, interpreter shutdown, `importlib.reload`, subinterpreters (must refuse cleanly).

## Reported and not explained
* The review of numpy.random saw `float(np.array(1.5, 'g'))` end in a segmentation fault in a build from before its last merges (a stack overflow is not ruled out). Builds of 26 Dec, 10:00 and later do not show it.
  Try it, and the script `$S/tmp/g.py` (all conversions of all 0-d arrays), with a debug build and with AddressSanitizer; look for conversions that call each other without end (`__float__` -> `item` -> `__float__`).
