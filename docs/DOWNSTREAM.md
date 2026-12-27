# Testing compiled consumers of NumPy

Use an empty virtual environment with CPython 3.13, a Rust toolchain, a C compiler
and Git. Run these commands at the repository root.

```sh
python -m venv build/consumer-env
. build/consumer-env/bin/activate
python -m pip install --only-binary=:all: -r tests/capi/requirements.txt
# Also install the pandas fixtures when testing pandas.
python -m pip install --only-binary=:all: -r tests/capi/pandas-requirements.txt
python tools/downstream_data.py
python tools/vendor_numpy.py --package numpy --output build/port/numpy
python tools/dev.py build --profile release --features as-numpy --package-dir build/port/numpy
python tests/capi/layout.py build/port
python tests/capi/downstream.py
PYTHONPATH="$PWD/build/port" python tests/capi/downstream.py --port
python tools/downstream_tests.py run --port build/port
```

The comparison uses the same interpreter and the same wheels on both sides.
NumPy 2.5.3 stays installed in the virtual environment. For the port only, a
fresh Python process puts the directory containing the generated `numpy`
package first on the module path. The worker verifies which implementation
loaded and checks for NumPy modules that came from the reference install.

The pandas wheel omits fixture files. Its tests use a local HTTP server and
an offscreen Qt clipboard. The matplotlib wheel omits the test fonts and images
against which plots are compared. The data tool fills in those files from
the corresponding pandas release commit and matplotlib source archive, checks
versions and existing files and refuses to replace code or conflicting data.
Use a disposable virtual environment. Some upstream tests need internet access,
optional dependencies or system tools. The runner leaves the packages' own
test selection and markers in effect.

## Building consumers

With the same environment, install a Fortran compiler and run
`python tests/capi/development.py build/port`. It builds consumers in temporary
directories and uses separate interpreters for each implementation. It checks
the two static libraries, the Cython bit generators and seed sequences,
random distribution callbacks and an f2py routine built with Meson. The
layout test above builds the same C probe against both sets of headers.

For other projects using the compatibility build, activate it in a subshell.

```sh
(
  export PYTHONPATH="$PWD/build/port"
  export PATH="$PYTHONPATH/.dev-bin:$PATH"
  python -c 'import numpy as np; print(np.__file__, np.get_include())'
  numpy-config --cflags
  f2py -v
)
```

The C include paths always start with `numpy/`. The header import functions
and Cython package names follow the build name. Link random distribution
code with `random/lib/libnpyrandom.a` and math routines with
`_core/lib/libnpymath.a` relative to the package directory on Unix. Link
the math library after the random library. MSVC builds use `npyrandom.lib`
and `npymath.lib`. Do not mix two runtimes' arrays, dtypes or capsules.

## Reading the results

Each component runs in a separate process in a temporary working directory.
The runner records pytest node IDs, outcomes and a short reason for failures
and skips under `build/downstream/{reference,port}`. The logs contain tracebacks.
On a fatal signal it records a crash at the active test and starts a fresh
worker for all remaining tests. A crash during collection or process teardown
also fails the check. A test that passed on NumPy and disappeared, failed or
was skipped on the port counts as a lost pass. The comparison lists every
change in `differences.json`, including any gains. It does not suppress rounding
differences. Inspect these individually against [DEVIATIONS.md](DEVIATIONS.md).

```sh
python tools/downstream_tests.py run --list
python tools/downstream_tests.py run scipy --group scipy.linalg --port build/port --output build/diagnosis
python tools/downstream_tests.py run pandas --which reference
python tools/downstream_tests.py run pandas --which port --port build/port
python tools/downstream_tests.py compare pandas
```

The workflow also accepts `group` for manual diagnosis, e.g. select
`scipy` and enter `scipy.optimize`. Leave the field empty for the full suite.
Use the pinned pytest to include tracebacks for unexpected changes to tests
marked xfail. A diagnostic run can use a different output directory to preserve a complete
report. For a full result, use one build on each side. The comparison checks the
Python environment, collected targets and SHA-256 of the implementation files
so that mixing results from different builds cannot give a clean check.
