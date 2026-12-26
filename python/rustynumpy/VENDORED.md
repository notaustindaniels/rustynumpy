# Where these files come from

NumPy consists of a core in C and a much larger part in Python. rustynumpy
replaces the core and uses the Python part as it is: this directory contains the
Python files of [NumPy 2.5.3](https://files.pythonhosted.org/packages/source/n/numpy/numpy-2.5.3.tar.gz),
in which the package has been renamed from `numpy` to `rustynumpy`.

They are generated, so do not edit them. To change something, change the list
`CHANGES` in `tools/vendor_numpy.py` and run

    python tools/vendor_numpy.py

It downloads the source distribution (SHA-256 `df2d5874ff183595a4ba404edd04f6bd9b5505c1d7708573f6a6c17489a67563`)
into `third_party/`, unless `--source` names a directory that has it. With
`--check` it only tells whether the files are up to date, and with `--diff` it
shows every change other than the renaming. NumPy's tests are created separately,
by `python tools/numpy_tests.py prepare`.

NumPy is distributed under the BSD 3-Clause licence, which is in
`LICENSES/NumPy.txt`. The other files there are the licences of the software that
NumPy includes.

## Renaming

`tools/rewrite.py` changes references to the package: module names in `import`
statements, the name `numpy` in expressions, strings that are module paths or
contain qualified names such as `numpy.ndarray`, and the examples in docstrings.
Comments, the prose of docstrings, URLs and environment variables such as
`NPY_PROMOTION_STATE` are left as they are.

## Other changes

- `__version__` is the version of NumPy that this package behaves like. Its own version is `__rustynumpy_version__`. (`version.py`, `version.pyi`, `__init__.py`, `__init__.pyi`)
- `help(rustynumpy)` says what the package is. (`__init__.py`)
- There is no C API, so `get_include` has nothing to return. (`lib/_utils_impl.py`)
- `f2py` and the PyInstaller hook are left out, see below. (`__init__.py`, `__init__.pyi`, `matlib.pyi`)
- `show_config` describes the build of the extension module. NumPy's build fills in a template instead. (`__config__.py`, `__config__.pyi`)
- NumPy gives advice about its installation when its extension modules cannot be imported. Here `_native` says what is wrong. (`_core/__init__.py`)
- `load` can read the object arrays in files written by NumPy, which refer to the package `numpy`. (`lib/_format_impl.py`, `lib/_npyio_impl.py`)
- The tests are not part of the package, and `test` says so. (`_pytesttester.py`)

## Placeholders

Where NumPy has an extension module, there is a file that puts the submodule of
that name of `rustynumpy._rust` in its place:
`_core/_multiarray_umath`, `_core/_multiarray_tests`, `_core/_umath_tests`, `_core/_rational_tests`, `_core/_struct_ufunc_tests`, `_core/_operand_flag_tests`, `_core/_simd`, `linalg/_umath_linalg`, `linalg/lapack_lite`, `fft/_pocketfft_umath`, `random/_generator`, `random/mtrand`, `random/bit_generator`, `random/_common`, `random/_bounded_integers`, `random/_mt19937`, `random/_pcg64`, `random/_philox`, `random/_sfc64`.

## Left out

- `f2py/`: generates extension modules that use NumPy's C API, which does not exist here
- `_configtool.py`: implements `numpy-config`, which locates the headers of the C API
- `_core/cversions.py`: computes the version of the C API
- `_core/include/`: the headers of the C API
- `_pyinstaller/`: a PyInstaller hook that collects NumPy's extension modules
- `_build_utils/`: part of NumPy's build
- `_core/code_generators/`: part of NumPy's build, generates C only
- `_core/src/`: the C and C++ implementation, replaced by Rust
- `linalg/lapack_lite/`: part of NumPy's build, translates LAPACK to C
- `random/_examples/`: examples that use the C API

## Files that are not from NumPy

- `_native.py` loads the extension modules, which are all in the shared library `_rust`
- `lib/_pickle_compat.py` lets `load` read object arrays that NumPy has saved
