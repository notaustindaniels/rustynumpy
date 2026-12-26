# The Python extension: design rules for all Y packages

Goal: NumPy's own Python files (2.5.3) run unchanged on top of `crates/python`, which replaces every compiled module. NumPy's test suite is the judge (`tools/acceptance/run.py`).

## Shape
* One cdylib, `_rustynumpy`, exports all `PyInit_*` functions. `tools/python/assemble.py` builds a package directory (default `build/python/numpy`, git-ignored): the Python files of an installed NumPy 2.5.3 as symlinks or copies, no `.so` of
  NumPy, and for each compiled module a link with its name (`_multiarray_umath.cpython-313-x86_64-linux-gnu.so`, suffix from sysconfig) to our library. `PYTHONPATH=build/python python -c "import numpy"` then runs on Rust.
* `src/{runtime,array,dtype,scalars,coerce,ufunc,module,nditer,linalg,fft,random,testmods}/`, each a directory module. `runtime/` = everything that is not NumPy: types, arguments, errors, warnings, errstate, objects.
* All behaviour lives in the core crates; the extension converts, dispatches (`__array_ufunc__`, `__array_function__`, `__array_wrap__`, `__array_finalize__`, subclasses, sequences, buffers, scalars) and keeps object identity. If you miss something in core, add it there (small) or
  report it; never write a second implementation here.

## Types
* Types visible in Python (ndarray, dtype and its metaclass, the scalars, ufunc, flatiter, nditer, broadcast, busdaycalendar, bit generators, Generator ...) are created with the raw C API through `runtime::types::TypeBuilder` (`PyType_FromMetaclass` with slots, bases, metaclass; `Py_TPFLAGS_IMMUTABLETYPE`; right
  `__module__`, `__doc__`, basic size, `tp_new`, GC support where NumPy has it), because PyO3 classes cannot express multiple inheritance from `float`/`str`/`bytes`, metaclasses or exact layouts. Instances are `#[repr(C)]` structs that begin with `ffi::PyObject` (or `PyFloatObject`, ...).
  Rust payloads are written in `tp_new`/constructors and dropped in `tp_dealloc`.
* PyO3 is the glue: `Python<'py>`, `Bound`, `Py`, `PyErr`, `PyResult`, and simple module functions. Every `extern "C"` entry goes through one wrapper, `runtime::ffi_call(|py| -> PyResult<..>)`, that turns errors and panics into Python exceptions.
* `ndarray`: `{ob_base, NdArray, base: *mut PyObject, descr: *mut PyObject, weakrefs, buffer info}`. `arr.dtype is arr.dtype`; builtin native dtypes are singletons (`np.dtype('f8') is np.dtype('f8')`), like NumPy; a result that has the dtype of an operand returns the operand's dtype object where NumPy does. Base objects collapse as in `PyArray_SetBaseObject`.
  Memory that belongs to other Python objects is `Storage::foreign` with the object as owner.
* `np.float64` instances are `PyFloatObject`s, `np.str_`/`np.bytes_` are real `str`/`bytes` subclasses, `np.complex128` inherits from `complex`: use CPython's layouts.

## Arguments, errors, warnings
* Error messages for wrong arguments are part of the behaviour. Functions that use `npy_parse_arguments` in C use `runtime::args::Parser` (a port of `common/npy_argparse.c`: same names, order, `|`/`$` markers, same messages). Functions that use `PyArg_ParseTupleAndKeywords` call that C function with the same format string.
  Register functions as `METH_FASTCALL | METH_KEYWORDS`, `METH_VARARGS | METH_KEYWORDS`, `METH_O` ... as NumPy does (it shows in messages, `__text_signature__` and docs).
* `runtime::errors`: core `Error` -> Python exception and back. Exceptions with own classes (`AxisError`, `_UFuncNoLoopError`, `_UFuncInputCastingError`, `_ArrayMemoryError`, `DTypePromotionError`, `TooHardError` ...) are raised through their Python class with the right arguments; `Error::foreign` returns the original exception object; causes become `__cause__`.
* `runtime::warnings`: category classes from `numpy.exceptions` or builtins; stack level 1; a warning turned into an exception aborts the operation.
* `runtime::errstate`: the provider reads NumPy's context variable (`_extobj_contextvar`, `_make_extobj`, `_get_extobj_dict`, port of `umath/extobj.c`).

## Objects and threads
* `runtime::objects` implements core's `ObjectRuntime` over `PyObject*` (null = None). Every call into Python can run arbitrary code: hold owned references, never a lock or `RefCell` borrow; take the new reference before releasing the old one.
* Imports of NumPy's Python helpers go through one cache (`runtime::imports`, a port of `npy_static_data.c`: `numpy.exceptions`, `numpy._core._internal`, `_methods`, ... imported lazily on first use).
* We keep the GIL unless the package text says otherwise. `gil_used = true`. No thread-local or static Rust state holds Python objects except the interned strings, the import cache and the type objects.

## Working on it
* Build: `$S/bin/cargo build -p rustynumpy-python --profile fastrel` (or debug), then `tools/python/assemble.py --lib <path>`. Each worktree assembles its own package directory.
* Test from Python with pytest: files in `crates/python/tests/test_<topic>.py`; expected values come from real NumPy: `tests/conftest.py` offers `real(expr_or_function)`, which evaluates in a subprocess with the real NumPy (`REAL_NUMPY_PYTHON`, default the interpreter of the reference environment), or recorded values.
  From Y2 on: run the NumPy test files your package names with `tools/acceptance/run.py --only <file>` (compares each outcome with the recorded one) and drive the differences to zero; what is left goes into the report by name with its cause.
* Segfaults are the worst failure: run your tests also with `python -X dev`, and check reference counts of the paths you wrote (`sys.getrefcount`, `sys.gettotalrefcount` is not available; loops of 100k calls with `resource.getrusage` memory checks).
* Speed matters at the entry points: `np.add(a, b)` on small arrays, `arr[0]`, `arr[1:2]`, `np.float64 + np.float64`, `np.array([1,2,3])` should be within 1.5x of NumPy.
