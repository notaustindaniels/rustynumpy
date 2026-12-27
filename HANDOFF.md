# Handoff

State of 27 December 2026. Start here to go on with the project; everything else is linked from this file.

## The goal

**The port is unfinished.** Unmodified SciPy, pandas and matplotlib wheels from PyPI must
run with rustynumpy installed as `numpy` and pass the same tests of their own that they pass
with NumPy 2.5.3. Only rounding differences already documented in
[DEVIATIONS.md](docs/DEVIATIONS.md) may be excepted. Preserve NumPy's own test results.
Do not modify or skip tests to improve the comparison.

* The compiled part of NumPy 2.5.3 (C, C++, Cython, Fortran) is written anew in Rust. NumPy's own Python files run on
  top of it, so that `import rustynumpy as np` behaves like `import numpy as np`.
* The same code is a library for Rust programs, which do not need Python for it.
* NumPy is the judge: its own test suite, and direct comparisons with the real NumPy, down to the messages of errors.
* It uses the newest stable Rust, by the wish of the project's owner. That is 1.101.0 at this time.

## What is done

| | |
| --- | --- |
| `crates/rnp-*` | numeric kernels without arrays: mathematics, sorting, FFT, linear algebra, random numbers, numbers as text, dates, text |
| `crates/rustynumpy-core` | the array engine. It knows nothing of Python |
| `crates/rustynumpy-python`, `python/` | the extension that replaces NumPy's compiled modules, and NumPy's Python files |
| `crates/rustynumpy` | the safe library for Rust |
| `tools`, `tests` | NumPy's test suite, comparisons with the real NumPy, speed, programs that try to crash the extension |

**Python package.** In [the compiler-enabled comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52180807022)
on Linux x86-64, 49,319 of 51,475 tests that pass with NumPy also pass here (95.81 %).
This includes all 971 f2py tests that pass with NumPy. The others are about what
is left out on purpose, nearly all of them (2,148) about a private module with NumPy's vector instructions.
[COMPATIBILITY.md](docs/COMPATIBILITY.md) lists them by file, and [DEVIATIONS.md](docs/DEVIATIONS.md) says what differs
from NumPy on purpose.

| System | NumPy's tests that pass |
| --- | --- |
| Linux, x86-64 (CPython 3.13, including f2py) | 95.81 % |
| Linux, Arm | 95.66 % |
| macOS, Apple's processors | 95.62 % |
| Windows, x86-64 | 94.30 % |

**Rust library.** It has 444 of the 498 public names of NumPy's main module, and all of `fft`, `random`, `strings` and
`emath`. `tools/rust_names.py` lists what is missing. Most of that only makes sense in Python.

**Speed.** On average 0.91 times the time that NumPy takes, and 0.96 on processors with AVX-512; the
[README](README.md#speed) has the details.

**Checks.** The Linux x86-64 checks passed, including 2,751 Rust tests, 643 recorded comparisons with NumPy,
random programs in 29 areas, 241 memory tests, Miri and the address sanitizer. On Linux Arm64 with CPython 3.13
the recorded comparisons found ten differences in the 0.1.0 wheel. Five concerned rounding in products and QR.
The others involved an oversized range, complex infinity and signaling NaNs. See [Numbers](docs/DEVIATIONS.md#numbers).

**Platform checks.** On 27 December 2026 both [CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52151662188)
and [Other systems](https://github.com/notaustindaniels/rustynumpy/actions/runs/52152632759) passed on `86dfeb0`.
The second workflow ran the Rust and NumPy tests on Apple Silicon, Windows and Linux Arm with Python 3.13.
On Linux x86-64 it built and installed wheels for Python 3.12 and 3.14 and checked a matrix inverse with each.
The three architecture figures other than Linux x86-64 are from this earlier run.
They can vary slightly with the number of tests skipped.

The complex reciprocal fix in `crates/rnp-linalg/src/blas/level3.rs` has now been tested on an Apple M1.
In a release build the regression test `no_flags_without_a_reason` caught a spurious divide by zero with the old
code and passed with the fix. To repeat it, run `cargo test --release -p rnp-linalg --test umath`.

**Branches.** C interface work starts from `main` at `d63aedc` on `capi/compatibility`.
The package workflow now only builds and checks packages. Do not create releases or tags,
upload packages, force-push or delete branches. Keep one heavy job running at a time on the Mac.

## How to work on it

You need Rust 1.101 or newer, Python 3.12 or newer, and three packages for the tests:

```sh
python3 -m pip install numpy==2.5.3 pytest hypothesis
python3 tools/dev.py build                      # the extension; --profile release for speed
python3 tools/numpy_tests.py prepare && python3 tools/numpy_tests.py run && python3 tools/numpy_tests.py compare
python3 tools/dev.py python tests/differential/compare.py cases          # recorded comparisons
python3 tools/dev.py python tests/differential/compare.py fuzz ufuncs    # random programs; see `areas/`
python3 tools/dev.py python tests/memory/run.py                          # Python code that changes arrays in use
cargo test --workspace --exclude rustynumpy-python
```

`RUSTYNUMPY_PYTHON` chooses the interpreter to build for and to run, if it is not the one that runs the tool.

[ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the engine, [RUST_API.md](docs/RUST_API.md) the rules of the library,
and [EXTENSION.md](docs/EXTENSION.md) the extension. Read its section "Python code in between" before you change
anything there: these rules are easy to break, and no compiler notices.

`cargo check` does not find everything that a build of the extension does (constants in generic functions), and some
errors only show with `--profile release`. So build both before a change counts as done.

GitHub has five workflows. `CI` starts with every push to `main` or by hand, and takes about 40 minutes of machine time
in all. `Other systems` has to be started by hand, under "Actions" on the page of the repository: it builds the package
on a Mac, on Windows and on Linux with an Arm processor, and runs the tests of the Rust code and those of NumPy there.
While a repository is private, GitHub charges for the minutes, and several times as much for those of a Mac.

The third workflow, [Package checks](.github/workflows/release.yml), builds the Python
source archive, tests twelve wheels on their target systems and verifies the ten Rust libraries.
Run it by hand. `python tools/check_packages.py` checks versions and dependency pins locally.

[Downstream comparisons](.github/workflows/downstream.yml) runs each package
on a separate standard Linux x86-64 or Apple Silicon runner. It starts when its workflow file
changes or on manual dispatch. Its one-day artifacts contain test IDs, reasons
and logs for both runs. Download these before they expire to inspect failures.

[Recorded calls](.github/workflows/replay.yml) compares the pinned corpus on
Linux x86-64. Its one-day artifact includes each driver log and the new outputs.
See [the replay guide](docs/REPLAY.md).

### C interface checkpoints

* The build-only [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52161845928)
  passed on `d42818e` for the source archive, 12 wheels and 10 Rust libraries.
* The three public layouts are in place. On Apple Silicon and Python 3.13.18,
  `python tests/capi/layout.py DIR` compiled one C consumer with NumPy 2.5.3's headers
  and ran it against both packages. It checks the 2632/816/240-byte layouts, mixed
  C/Python iteration, a directly called add loop and the matmul signature. The four
  files selected by `test_multiarray test_nditer test_ufunc` had 16,062 passes with
  the port.
* The first set of C entry points is in place. The two tables now have all
  346 array entries and 44 ufunc entries. Individual functions still need wider
  testing before arbitrary extensions can be considered safe. The layout check also
  imports both APIs, creates an array from a strided view, uses get/set and calls an
  extension-defined ufunc. On Apple Silicon the same unmodified wheels with NumPy
  and with this port passed `tests/capi/downstream.py` (second run with
  `PYTHONPATH=DIR` and `--port`). This covers SciPy linalg, special, FFT, pandas
  groupby and date ranges, and four matplotlib plots saved as PNG. It checks that
  the only NumPy native code loaded on the second run is the Rust extension.
  Sparse matrix conversion had exposed a difference between the public and internal
  depth limits of CheckFromAny. Categorical index construction needed the variadic
  MultiIterNew. Both examples now pass. Rust 1.101's VaList also supports
  MultiIterFromObjects, tested from C alongside RemoveSmallest and Broadcast.
* On the Mac the port passed 39,722 tests from pandas (libs, tslibs, test_algos,
  groupby, indexes.datetimes and window), matching the reference pass count.
  For SciPy (linalg, fft, special.test_basic, sparse.test_base, ndimage.test_filters)
  22,716 passed and 27 rank-filter tests failed. They used NPY_NOTYPE, which must
  return NULL without raising. After the fix all 2,479 tests in test_filters passed.
  The C consumer tests half, single, complex, object and long double callbacks
  and replacing a loop.
* Added selection, reductions, products, einsum and converter entry points.
  The C consumer also checks a negative-stride input, an in-place Fortran-order
  sort, index selection, sum, mean, diagonal, einsum and nonzero count.
* C streams, dtype field and element-size changes, Python buffer and array
  protocols, AsCArray, pickling and resize are connected. A matplotlib run
  stopped inside contourpy's mpl2005 backend before PyArray_Resize was available.
  After implementing it all four contour algorithms ran and matplotlib's
  test_contour passed 89 tests with two upstream skips.
* After adding storage and resize, 1,571 tests from matplotlib (agg, axes, image,
  lines, contour, path and axes3d) passed with 51 upstream skips. The C consumer
  now also tests class promotion, stride validation, constants and all six datetime
  slots, including timezone-free ISO parsing and a 15-minute dtype.
  [CI at fa91e38](https://github.com/notaustindaniels/rustynumpy/actions/runs/52164818717)
  passed, including the NumPy suite and the Linux long double callback.
  Passing these examples is only a first step toward matching the packages' test suites.
* The opaque NpyIter C interface now shares the Rust engine with the Python
  iterator. The same binary compiled with the reference headers verifies cached
  pointers, multi-index positioning, copying, reset, allocated output and buffered
  external loops on both implementations. A broader SciPy run stopped inside
  test_more_barycentric_transforms. Qhull caches PyArray_DIMS across same-rank
  resizes. The port now updates that memory in place for a sole call. A C
  regression test verifies repeated same-rank resizes. The previously crashing
  test and all 189 others in scipy.spatial.tests.test_qhull passed.
  Repeating the full selection (special, integrate, interpolate, spatial) gave
  11,977 passes, 716 skips, 54 expected failures and one unexpected pass.
* The handler for new array data is local to the Python context. The Rust
  buffer retains the policy through transfer to ndarray, resize and release.
  The C consumer checks a displaced pointer, allocation sizes, context
  switching and the original allocator after reset. NumPy's test_mem_policy
  passed all 9 active tests (one upstream skip) with its fixture compiled
  against the 2.5.3 headers and imported unchanged.
* StringDType has its C descriptor layout, per-descriptor locks and all seven
  NpyString entry points. The C consumer verifies inline, long, missing and
  embedded-null values without the GIL, as well as repeated descriptors.
  test_multiarray, test_dtype and test_stringdtype had 18,451 total passes
  on the Mac and the same seven known failures (two dtype, five arena).
  [CI on f82d5a9](https://github.com/notaustindaniels/rustynumpy/actions/runs/52166315406)
  reported a difference in test_runtime_feature_selection, skipped by the
  test itself on a runner with only one dispatchable CPU feature. The large
  string MemoryError was also present on the previous green run.
* Neighborhood iterators expose their complete C layout. The C consumer
  exercises all five padding modes on a negative stride and nests a second
  neighborhood over a constant-padded first one.
* Linux x86-64 CI now uses the 10 GB budget of the documented full comparison
  with at most two files in parallel. The previous 6 GB limit left large
  stride cases untested and a large string allocation could hit the limit.
  [CI at 9a2e814](https://github.com/notaustindaniels/rustynumpy/actions/runs/52167343351)
  passed all jobs, with 48,220 NumPy passes, 241 memory checks and no new
  differences in the object comparison.
* C extensions can register fixed-size legacy dtypes, casts and cast safety.
  The C probe registers an integer wrapper with get/set, byte swap, sorting,
  argmax, truth testing, range, dot, conversions both ways and a negative
  ufunc loop. The same binary and assertions passed against both packages.
  The core's 509 library tests and 13 user dtype tests passed locally.
* Ufunc ArrayMethod registration now handles individual and bulk signatures,
  promoters and wrapping loops. The C consumer checks a custom positive
  loop, addition with a temporary auxiliary buffer, promotion of mixed
  inputs, the identity on an empty reduction and wrapping subtraction.
  NumPy and the Rust port both passed, as did the Mac downstream smoke tests.
* PyArrayInitDTypeMeta_FromSpec (slot 362) accepts native DType subclasses,
  including custom data immediately after the 88-byte public header, and
  descriptor prototypes with the 2.5 legacy slot. The C test covers both,
  including a parametric integer type, common-instance promotion, negative
  strides, converting between parameters and casting both ways to C int.
  The port and reference had the same active entries in all 379 array and
  49 ufunc positions. Matching the table does not verify every signature
  and calling pattern. Native dtypes with managed references or custom
  traversal still require work.
  [Linux CI on 0bc7f35](https://github.com/notaustindaniels/rustynumpy/actions/runs/52168356245)
  passed before the last two registration changes.
* The Mac smoke tests passed with all the slots installed. Linux x86-64
  CI now runs the same checks with ordinary wheels on the same interpreter
  against both implementations after NumPy's own tests.
* Native dtype callbacks supply per-array finalization, canonical descriptors
  for default loop resolution and finfo constants. The C consumer checks
  that a new array is finalized once, a view keeps the same descriptor,
  and element and integer constants arrive in Python. Both versions and
  the three downstream smoke tests passed on the Mac.
* [Linux x86-64 CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52169687263)
  passed on 1273f1a, now on main, including all three downstream smoke
  checks, 48,220 NumPy passes and 241 memory programs. The same unmodified
  wheels also passed the checks on Debian 12 Arm64 in Docker. These examples
  used double precision and did not check extended arrays.
* rnp-math now has the platform long double primitives, including x87 flags
  and C99 math calls using the native conventions. Cross-built with Rust
  1.101.0, its library tests passed in Debian 12 containers on both Linux
  targets (27 x86-64 emulated, 24 Arm64) and on Apple Silicon (23). Tests
  cover the next value after one, a number above 1e4000, the smallest
  subnormal, integer conversion and complex square root. Array storage,
  loops, scalar types and printing still need to adopt the new representation.
* Sorting and selection now accept the 16-byte extended real and 32-byte
  complex elements. The Rust probes on both Linux architectures distinguish
  neighbors that narrow to the same double and check complex NaN ordering.
* Dragon4 formats native long doubles without losing low digits or range.
  All 80 rnp-format unit tests pass on Linux x86-64 and Arm64, including
  round trips of the smallest subnormal and largest finite values.
* Text-to-long-double readers now use a separate C locale and the target
  strtold ABI, preserving range warnings, hex input and extended precision.
  81 rnp-format tests passed on each Linux target.
* Rust's bundled software operations for binary128 did not set the Arm
  floating point status register. On glibc Arm64 use the versioned system
  arithmetic and narrowing functions. New exception checks cover invalid,
  divide by zero, underflow and overflow. All 25 rnp-math tests passed on
  Linux Arm64 and 28 on Linux x86-64. The first full array probe on Arm64
  also exposed a double-width store for a Python number in an extended
  array operation. Fixing that and validating array storage come next.
* [The downstream runner](docs/DOWNSTREAM.md) now compares tests shipped
  with the unmodified wheels, reports missing or skipped passes and recovers
  after crashes. The data tool verified 2,366 matplotlib baselines and 488
  pandas fixtures. A Mac pilot with scipy.constants, pandas.tests.config
  and mpl_toolkits.axes_grid1.tests had 132 passes on both sides and zero
  differences. Three tests of the comparison and crash journal passed.
  This was a runner check with the previous Mac build, not the full suites.
* The engine, Python scalars, finfo, text conversion, sorting and array
  operations now use the native long double layout. Existing Rust fixtures
  that backed an extended dtype with double-sized memory now supply the
  platform element type. No NumPy or downstream test was changed.
  Removed the long-double exceptions from the NumPy and differential runners.
  The safe Rust FInfo interface still returns f64 limits.
* SciPy, pandas and matplotlib passed the Arm64 Linux smoke tests after
  widening the arrays. The first extended test selection had 104 failures.
  It exposed the boxed Python scalar store, flags and a too-small temporary
  in unary scalar operations. Recheck the fixes with tests/capi/longdouble.py,
  NumPy's tests and the C probe. The x86-64 core test under Rosetta passed
  370 cases before the emulator aborted on an allocation of 8 EiB. Reject
  unrepresentable StringDType lengths before malloc, as for oversized arrays.
  The native x86-64 runner is the primary check for those allocations.
* [CI on 71f111d](https://github.com/notaustindaniels/rustynumpy/actions/runs/52174915328)
  is the first full run with the native-width changes. Follow the corresponding
  downstream comparison as well. Check every lost pass and any worker crash.
* PyDataType_GetArrFuncs now supplies the legacy hooks on built-in dtypes.
  The Mac C probe compared the presence of each of 47 pointers on 25
  dtypes before and after user registration, plus the built-in cast keys.
  It tested conversion, text, object ownership, sorting, search and fill.
  Both packages passed and all three unmodified wheels passed the smoke test.
  Linux Arm64 retest of the scalar changes on 71f111d had 8,894 NumPy
  passes, 83 skips and 6 expected failures. The only failure in this
  selection was the existing rejection of unstructured object storage.
* The first native-width CI exposed two FFT failures and a change to the
  safe Rust nan_to_num result. All five pocketfft loops now use their actual
  element type, including extended twiddle products and constants. The Rust
  default infinity replacements use its public f64 finfo bounds. Python
  nan_to_num retains native long double extrema. The new strided real and
  complex checks passed on Mac and on NumPy for both Linux architectures.
  Linux x86-64 Clippy passed for FFT, core and extension. Verify execution on
  Linux with the following CI and tests/capi/longdouble.py.
* [Linux matplotlib comparison on 943a7d3](https://github.com/notaustindaniels/rustynumpy/actions/runs/52174946198/job/161338611427)
  matched every ID, including the toolkit tests. Both had 8,828 passes,
  1,613 skips, 28 expected failures and eight failures. Seven failures
  lacked three font fixtures and the other expected automatic backend
  selection. The runner now installs the three fonts from the same checked
  archive (2,369 files in total) and clears the backend override on both
  sides. Recheck both implementations with this setup.
* [First full pandas comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52174946198/job/161338611760)
  on Linux x86-64 had 201,171 of 201,175 passes. All four differences were
  ISO JSON of datetime64 scalars. Reproduced on the Mac. The two C scalar
  cast APIs now cast the source field directly, including its time unit,
  instead of passing a Python datetime to int. The probe checks the raw
  seconds value. Verify on the next run. Both runs also lacked 432 fixture
  setups and had one email import failure. Supply pytest-localserver and
  pytest-qt with an offscreen Qt backend before comparing again.
* Downstream comparisons now accept a standard Linux or macOS runner and a
  package selection. The pandas job installs the HTTP server and Qt plugins.
  The runner puts Qt in offscreen mode to keep the clipboard private. Use
  tests/capi/pandas-requirements.txt for these tests locally. Actionlint
  and Ruff checked the workflow and runner.
* On 45e2ce4, [CI 52176858543](https://github.com/notaustindaniels/rustynumpy/actions/runs/52176858543)
  passed on Linux x86-64, with 48,230 of the original 50,396 NumPy passes, the
  241 memory programs and 643 differential cases. On Arm Linux
  [52176935931](https://github.com/notaustindaniels/rustynumpy/actions/runs/52176935931)
  passed on c25765e with 48,218 matching passes.
* Building consumers now uses the generated NumPy headers, Cython declarations,
  `get_include()`, config tool, pkg-config, f2py and the two static libraries.
  The as-numpy development build sets them up under the requested directory.
  Put its parent of `numpy/` on PYTHONPATH and its `.dev-bin` first on PATH.
  With the wheel of NumPy 2.5.3 installed and the port out of PYTHONPATH,
  run `python tests/capi/development.py DIR` and `python tests/capi/layout.py DIR`.
  Mac standalone libnpyrandom matched the reference C draws. Recheck both
  archives, the BitGenerator and SeedSequence Cython layouts and f2py in CI.
  The other random module Cython capsules and recorded calls remain to do.
* The first full SciPy run on 943a7d3 counted 512 lost passes. Of those, 497
  traced to the SeedSequence ABI, ten to an absent distance output in ndimage,
  two to extended FFTs, two to an optimizer marked xfail by SciPy, and one to
  a logspace parameter ID differing in the last digit. The first three causes
  have fixes on the branch. Run again before claiming parity. In particular,
  sampling tests were uncollectable on that first run.
* Linux x86-64 [job 161350080960](https://github.com/notaustindaniels/rustynumpy/actions/runs/52178490950/job/161350080960)
  built the probes against both sets of headers. The two archives matched
  all 70 and 194 public symbols and seeded samples. Both Cython builds worked
  on both runtimes, and a compiled Fortran routine took a strided input and
  returned the correct array. Linux matplotlib on 995a398 matched all 8,836
  passes with 1,613 skips and 28 expected failures on both sides (52177481913).
* Added the remaining Cython signatures and implementations from
  `_common.pxd` and `_bounded_integers.pxd`. Compare the exported names,
  signatures and seeded calls with `tests/capi/development.py`; the extra
  probe compiled and ran against reference NumPy on the Mac. The replay data
  is from fb1ebaea404eac9e1474e0f8cf68f85e3011c38b on the other branch.
* Installing Cython, Meson, Ninja and the headers enabled upstream compilation
  tests. In 52178490950 the new f2py tests ran and the original pass count
  reached 48,240. The newly enabled invalid-UTF-8 Cython test failed.
  NpyString_pack now accepts arbitrary bytes, preserving them verbatim for
  C loads, copies and decoding errors. Kernels that require a valid Rust str
  use a valid view of malformed input. Check this in the next CI run.
  Request the optional reference job to compare the newly enabled tests as well.
* [Linux 52177481913](https://github.com/notaustindaniels/rustynumpy/actions/runs/52177481913)
  on 995a398 matched all pandas test IDs and outcomes (201,600 passes on both,
  705 xfails, 24,172 skips, 4 shared failures). Three shared failures need
  lxml and one assumes email.message is already imported. In the same run
  matplotlib had no differences. [Mac 52177498123](https://github.com/notaustindaniels/rustynumpy/actions/runs/52177498123)
  matched every matplotlib outcome (8,860 passes, 2 xpasses, 1,587 skips,
  28 xfails on both). The expanded Cython, Fortran and headers tests and
  the SciPy distance and sampling checks passed on d548684 in job 161353688424.
* Package checks [52179618490](https://github.com/notaustindaniels/rustynumpy/actions/runs/52179618490)
  passed on d548684, including the source archive, 12 native wheels and Rust
  packages. These are checks only.
* [Recorded calls](docs/REPLAY.md) now has a runner and a comparison by
  serialized input. Verified the 310 compressed files and 855,978 records
  locally. Use Linux x86-64 for this format. Apple's 8-byte long double
  cannot satisfy the encoder's alignment checks. The initial runner reports
  missing kernel adapters explicitly. Complete and check these before marking
  the replay done.
* Mac pandas on 995a398 in 52177498123 matched every outcome, with 202,660
  passes, 705 xfails, 24,176 skips and the same four fixture failures as Linux.
* The new invalid-UTF-8 upstream test passed in 52179615673. The newly enabled
  Fortran string case exposed an environment issue. pytest.approx queries
  sys.modules directly, so load the existing numpy alias before collection.
  For installed wheel tests, put command aliases on a private PATH and install
  the NumPy headers for the unmodified Meson projects. The optional fresh
  reference runs on the same machine to avoid CPU-dependent feature skips.
* The downstream runner also checks distribution metadata, puts the commands
  belonging to the tested build on PATH and logs tracebacks for expected
  failures. The pandas job installs its HTML and XML extras. The Linux run
  on 995a398 matched every pandas and matplotlib outcome. The remaining
  SciPy differences include two unexpected passes on the reference in the
  sparse interior point solver. Compare those traces on both systems.
* At feb12fe the compiler-enabled NumPy run passed all 971 f2py cases that
  passed on the reference. The original checked-in baseline is unchanged.
  The fresh same-machine comparison and the old baseline both report only
  known omissions. Regenerate the detailed report from the two CI artifacts
  following the commands at the end of docs/COMPATIBILITY.md.
* Mac, Linux Arm and both extra Python versions passed in 52180765397.
  Windows passed the original comparison but newly exercised Cython code
  failed to link in random/tests/test_extending.py. Preserve the MSVC
  diagnostic before truncating the command output so this can be fixed.
* On Linux at b5b1ff5 all 87,957 ordinary SciPy passes were reproduced,
  including both variants of a slerp parameter whose last bit changed with
  logspace. The unequal IDs remain visible. Two tests marked xfail were
  unexpected passes only with NumPy. pytest needs --xfail-tb in addition
  to -rx to include the trace. Use the optional workflow group for a quick
  scipy.optimize diagnosis. The default is still every installed test.
* The first replay at 25d75a5 exposed a real difference between the old
  ufunc resolver callback and public resolve_dtypes. Call the legacy resolver
  directly, distinguish UFUNC_API[39] from the operator's own resolver and
  honor the weak Python number bits. The native test now exercises both paths.
  Also retain dynamically bound object and void cast pairs. On the Mac, the
  C consumers passed against both header sets. All 192 cast descriptions
  after binding matched NumPy, compared by source and destination class.
* With the replay feature enabled the Mac build passed the C layout tests,
  SciPy/pandas/matplotlib smoke tests, static library probes (70 random
  and 194 math symbols), Cython and a compiled Fortran routine. The existing
  gfortran on this machine targets a retired SDK. Supply -isysroot with
  the path from xcrun --show-sdk-path to the compiler, including the Meson
  compiler check. No system configuration change was needed.
* The first full x86 replay on 25d75a5 generated exact matches for 700,643
  regular calls. Later versions decode lost input layouts, resolve table
  indices, run the recorded Python text and complex fallback checks and call
  private date operations via the replay feature. On the Mac all 1,218 file
  source calls matched after handling dir_fd relative paths. Remaining work
  includes the private BLAS and LAPACK drivers.
* On b8bd2b8 both versions of SciPy's test_bug_6690 passed on the Mac.
  All 3,470 regular passes and four XPASSes in scipy.optimize matched.
  The separate [Linux optimizer run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52183048465)
  also reproduced both XPASSes. This is sensitive to the runner. Continue
  to count any lost XPASS as a regression.
* For automatically named, single binary64 parameters, record the name,
  index, type and hexadecimal value during pytest collection. If only the
  last bit changes between two passing cases, show both test IDs and both
  values as a change. Do not count a lost test when both actually ran
  and passed. Never do this for failures, skipped or uncollected cases.
  Both implementations passed all 90 scipy.spatial test_slerp cases on
  Apple Silicon. The runner tests exercise the differing AVX-512 IDs.
* The ISO replay found that ARRAY_API[311] drops the UTC flag together
  with the local flag outside the system calendar range. Retain UTC as
  NumPy does. The new 1960 C check passed with both header sets. On a Mac,
  4,022 parse records and 4,514 format records matched the Linux recording.
  The nine remaining format cases use daylight saving past year 3000.
  All nine matched a direct C API call to NumPy 2.5.3 on the same Mac.
* The [second x86 replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52183647324)
  at b8bd2b8 compared 707,121 matching regular calls and 116,769 matching
  kernel records, with 72 unmatched regular inputs and 15,463 BLAS/LAPACK
  records still to run. The new feature-gated ILP64 adapter uses checked
  copies and the Rust matrix kernels. All 948 BLAS records ran on the Mac
  (385 byte-identical to Linux). A differing record can include an entire
  matrix or a changed input, so check numerical differences separately.
* [Linux bdd5126](https://github.com/notaustindaniels/rustynumpy/actions/runs/52181407989)
  reproduced all 202,015 regular pandas passes (705 xfails, 23,761 skips)
  and all 8,836 matplotlib passes. The earlier shared pandas failures went
  away with the HTML and XML test dependencies. SciPy had the same two
  optimizer XPASS differences and the slerp parameter change as before.
  The NumPy library hash of the port matched the later optimizer-only job.
  The Mac's local test_backends_interactive file on the quick build
  had 13 passes on each side, with one of two intermittent macosx signal
  tests timing out only on the port. Keep it visible in comparisons.
* The Rust replay now exercises 5,875 more records (auxiliaries,
  factorizations and rounding). On Apple Silicon, 2,999 matched the x86
  recordings exactly. Unavailable SIMD levels are identified in the output.
  Tuning queries report this implementation's block thresholds.
* Supply recorded dtype inputs to the pinned drivers. Generating subsequent
  arguments from the earlier dtype's validity had displaced thousands of
  inputs. On this Mac the reference reproduced all 23,854 records exactly.
  The port matched 23,501. The remaining differences include zero-sized
  subarrays, structured dtype errors and PEP 3118. The replay also keeps
  saved padding bytes and identifies the original mutation contracts of
  overlapping inputs and bound ufunc methods. Check those on Linux x86-64.
* Windows on 70f5b1e reported unresolved WakeByAddressSingle, closesocket
  and NtReadFile from the Rust standard library in test_extending. Embed
  rustc's six required Windows import libraries in the object defining
  each static C API. A local MSVC cross-build verified the directives in
  the actual COFF objects for both npyrandom and npymath. The Linux x86
  quick build also passed tests/capi/longdouble.py and both optimizer
  regression tests under Docker with the unmodified SciPy wheel.
* [Linux 0068cd1](https://github.com/notaustindaniels/rustynumpy/actions/runs/52185308858)
  reproduced the inputs of all 713,945 regular calls. Of these 707,162
  matched exactly. The last 8,640 private LAPACK records now have Rust
  adapters for the eigenvalue steps, symmetric and general solvers, SVD
  and multishift drivers. All ran to completion on this Mac. The replay
  reports discrepancies, including differences in the scaling and order
  of eigenvectors. A Hermitian reduction now writes its real diagonal back.
  See [REPLAY.md](docs/REPLAY.md) for how to read the counts.
* [macOS 3566bf8](https://github.com/notaustindaniels/rustynumpy/actions/runs/52184134149)
  matched all 8,860 matplotlib passes, one XPASS, 29 expected failures and
  1,587 upstream skips.
* The resolver driver resets a private dispatch table between probes. The
  replay build now also clears its own cache, with readers protected
  during reset. This changes no ordinary build. It removes the false warm
  hits seen in over two thousand records. On the Mac 27 of 27,735
  resolve_dtypes and random_resolve_dtypes rows still differ from Linux.
* A PyArray_ArrFuncs comparison must keep field offsets, padding and
  individual field byte orders. All 2,410 random element operations now
  match on this Mac. The cast resolver reports impossible record casts
  with a negative level. Inherited fields take precedence over subarrays
  for equality. An explicit size on a zero-byte subarray adds padding
  without acquiring references. The Mac matches 23,853 of 23,854 dtype
  records (one alignment difference). Run the full corpus on Linux
  because the recorder assumes x86 long double storage.
* [macOS 3566bf8](https://github.com/notaustindaniels/rustynumpy/actions/runs/52184134149)
  matched 203,075 pandas passes, 705 xfails and 23,765 upstream skips.
  SciPy matched 87,914 passes, 8,198 skips and three shared failures,
  but the two sparse test_bug_6690 cases lost their XPASS. The trace
  reports an unbounded result, status 3. Both tests passed locally on
  this Mac in quick and optimized builds. The first arithmetic divergence
  here is d_tau in the first iteration. On a9d68a2 the optimized build
  also passed the C, Cython, f2py and downstream smoke probes.
* [Linux a9d68a2](https://github.com/notaustindaniels/rustynumpy/actions/runs/52186751446)
  completed 147 drivers in an isolated venv with no reference NumPy.
  All 310 files had output, all 713,945 regular inputs matched and all
  142,033 kernel rows were generated. 707,165 regular and 133,112 kernel
  rows matched exactly. The strict check reported 6,780 regular and
  8,921 kernel differences, including the cache and dtype cases above.
  [CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52186778692)
  passed. [Linux 7b8ef1a](https://github.com/notaustindaniels/rustynumpy/actions/runs/52185096491)
  matched 202,015 pandas and 8,836 matplotlib passes with identical outcomes.
* The NumPy 2 ArrayMethod slot for indexed ufunc loops now receives its
  own method context, checked indices, the axis length in steps[3] and
  no strided auxiliary data. Both C header sets passed the native .at
  probe with negative strides and indices, repeated indices and a scalar
  second operand. The compiled _umath_tests fixture uses the kernel branch
  of the same loop representation.
* A manual scipy.optimize comparison now records the sparse optimizer's
  return frames, BLAS providers and rounding order after pytest, as does a
  failed SciPy comparison. See [DOWNSTREAM.md](docs/DOWNSTREAM.md). Both
  local runs completed the two methods with 65 events each. Dot products
  differ between Accelerate and the port's AVX2 order.
* [Linux optimizer traces](https://github.com/notaustindaniels/rustynumpy/actions/runs/52188272746)
  showed divergence at the first dual residual. The plain Rust reductions
  for contiguous double-precision dots now follow Accelerate on Apple
  Silicon and OpenBLAS Skylake-X on Linux x86-64 at the AVX-512 level.
  On this Mac all 2,688 dot probes matched the wheel, including offset
  inputs. All 65 frames for each sparse solver case matched. The new
  x86 reduction exactly reproduced all 65 Linux reference products in
  isolation. Verify both through the complete installed suites.
* [Windows CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52185971900)
  passed after the static library fix, including 47,532 NumPy passes.
* Keep the core's ordinary with_itemsize invariant. Only Python's
  unsized tuple constructor can add padding to a zero-byte subarray.
  The 510 core tests passed with this separation. Canonical subarrays
  now also retain the outer alignment of a record when its size is
  unchanged. Both C header checks and 4,006/4,006 dtype_fuzz records
  passed on this Mac.
* Replay runs write a Markdown summary for Actions as well as the
  complete JSON comparison. Six replay unit tests passed. The command
  still fails on any discrepancy. Surplus generated rows are separate
  from the original corpus.
* Use the ordinary PyPI wheels of SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2
  with the same interpreter and dependencies for both runs. These were the current
  compatible versions when work started. Supply missing test assets from the matching
  source archives. The package code and tests must stay unchanged.

## What is next

1. **Finish NumPy 2.5.3's C interface in Rust.** Test the populated capsule tables
   against native callers. Check descriptor, callback and lifetime semantics and fix
   any mismatches. Keep the original slot numbers.
2. **Run SciPy, pandas and matplotlib unmodified.** Establish imports, computations
   and plotting on Apple Silicon first, then Linux, including its 16-byte `long double` ABI.
3. Compare each package's tests by test ID on NumPy and the port, and fix the differences.
4. Keep testing the installed headers, random distribution API and f2py on all platforms.
5. Replay the recorded calls of the other branch (below).

For the binary compatibility build use the same Python for both commands and prepend DIR
to `PYTHONPATH` only for runs of the port.

```sh
python tools/vendor_numpy.py --package numpy --output DIR/numpy
python tools/dev.py build --features as-numpy --package-dir DIR/numpy
```

### The other branch

NumPy was ported twice at the same time, here and on `claude/affectionate-cannon-uylwrt`, by two sessions that did not
know of each other. Only this one goes on. That branch has its own notes in its `docs/HANDOVER.md`, and one thing that
is still worth taking: `crates/*/tests/golden/*.jsonl.gz` has 855,978 calls with the results of NumPy 2.5.3, which do
not depend on its code. Use [the replay runner](docs/REPLAY.md). Its `tools/fuzz` and its list
of NumPy's mistakes (section 11 of its `docs/ARCHITECTURE.md`) have been tried here already.

## Key decisions

* **Keep NumPy's Python files, and replace only what is compiled.** They define most of the behaviour, and NumPy's tests
  can run unchanged. They are generated by `tools/vendor_numpy.py`: change the list in there, never the files.
* **The package is called `rustynumpy`,** so that it can be installed next to NumPy and compared with it. With the Cargo
  feature `as-numpy` it is `numpy`.
* **The engine does not know Python.** So the Rust library is not a wrapper around Python, and the extension stays a
  thin layer that translates arguments, errors and objects.
* **The C ABI is part of the contract.** Match NumPy's public struct fields and reference ownership
  rules, including when compiled code accesses a field directly. Use upstream NumPy only as a
  reference, never as the implementation behind the port.
* **The same digits as NumPy where that is possible.** The mathematical functions are those of the system's C library,
  in the versions that NumPy uses. On processors with AVX-512, NumPy has other ones, whose last digits differ; the port
  gives the same result on all processors instead.
* **BLAS, LAPACK and FFT are written in Rust,** so that no other compiler or library is needed. Linear algebra agrees
  with NumPy up to rounding.
* **Platform ABI matters.** Store C long double at its native width and alignment, including
  the full precision of the x87 or binary128 significand on Linux.
* **Behave like NumPy, odd results and messages included, unless that is unsafe or undefined.** Where NumPy crashes, the
  port raises an error or returns something sensible.
* **What an array has stays valid until the running call from Python returns,** whatever Python code does in between.
  `resize` and the like set old memory aside instead of releasing it.
* **Compare with the real NumPy instead of writing down what one expects.** Random programs found hundreds of mistakes
  that NumPy's own tests do not notice. Those that made a difference once are in `tests/differential/cases`.
* **NumPy's tests run on Ubuntu 24.04 on GitHub.** Ubuntu 26.04 has a second C library for newer processors, whose
  `cbrt` can be wrong by 3 units in the last place where `test_validate_transcendentals` allows 2. NumPy itself fails
  that test there on processors without AVX-512. So the system was changed, and not the test.

## What did not work

* **Protecting each function by itself against Python code that changes arrays in use.** For every place that was
  corrected, the next review found others. The rule above about valid memory replaced that, together with
  `support/calls.rs` and `Pinned`.
* **Correcting a wrong warning where it appears.** On Apple's processors, `det` reported a division by zero that never
  happened. A detour in `det` hid it, but `solve` had the same mistake. The cause was elsewhere: the compiler divides
  there before it is known whether the result is needed. `opaque` in `crates/rnp-math/src/libm.rs` prevents that, and
  the reciprocal of a complex number in `crates/rnp-linalg/src/blas/level3.rs` uses it now.
* **Wine's own C library.** It makes 12 tests fail that pass on Windows. An emulator is only of use with Microsoft's
  `ucrtbase.dll` and a program that is linked to it.
* **QEMU for everything.** It is good for Arm (`aarch64-unknown-linux-gnu`), and with `RUSTFLAGS="-C
  target-cpu=apple-m1"` the compiler does what it does on a Mac. But tests that start programs themselves fail there,
  and QEMU 8.2 crashes in NumPy's own code when it imitates processors from AMD. Neither is a mistake of the port.
* **NumPy's tests with as much memory as they ask for.** Several at once are too much for a small machine, and the
  system ends them. `tools/numpy_tests.py run` therefore stays below half of the memory and 6 GB, and leaves out 7
  tests. `--memory 10` runs these, too; the 48,220 above include them.
* **`PySlice::new` of PyO3 0.30.1** never releases its three numbers. The extension has a function of its own.
* **Working side by side without merging.** Two ports at once cost far more than one. And a change of 31 files, with
  which classes of arrays saw every copy that a function makes for itself, was in conflict with 17 files on the day it
  was written. Others had solved most of it in another way by then, so only its tests were taken over; what is left of
  the difference is in [DEVIATIONS.md](docs/DEVIATIONS.md#python). Merge small changes early.
