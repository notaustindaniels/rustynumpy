# Handoff

State of 28 December 2026. Start here to go on with the project; everything else is linked from this file.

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

**Branches.** C interface work started from `main` at `d63aedc` on `capi/compatibility`.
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

When starting [CI](.github/workflows/ci.yml) by hand, set `reference` to compare
against a fresh NumPy 2.5.3 wheel and `previous_port` to rebuild the state before
the C interface (`d63aedc`). The latter runs both ports and the wheel on the same host.
Keep both comparisons. The two-way command
`python tools/numpy_tests.py compare --preserve-passes --baseline OLD --outcomes NEW`
strictly reports lost passes. The [Linux comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52196596534)
found 1,098 new passes and nine old ones that no longer pass. The earlier
8-byte long double made upstream collect three extra safe casts in matmul,
run four tests that NumPy skips and pass two tests that NumPy marks as
strict expected failures. Both the port and NumPy now use 16 bytes there.
Do not fake the earlier ABI or edit those tests.

The three-way check `python tools/compare_ports.py compare OLD NEW WHEEL`
prints all changes. It requires every previous PASS or XPASS to pass again
or to match the same host's NumPy collection and skip or xfail reason exactly.
Failures, crashes and timeouts always count against the new build. The old
code fails C extension tests with compilers installed. Its own test command's
exit status and outcome counts are recorded and incomplete reports fail the job.
The `reference` option also tests the `as-numpy` build in the native
consumer job. It records a second baseline, removes NumPy from that
job's environment, then runs the suite without an alias. Compare the
two files from `native-suite` with the same tools.

For the side-by-side build the previous and current files are both named `numpy-tests.json`, in
`previous-outcomes` and `numpy-outcomes`, respectively.
[Other systems](.github/workflows/other-systems.yml) also accepts `previous_port`
for a same-runner comparison on Apple Silicon, Windows and Linux Arm. Both
versions of the wheel run with the same Python and test dependencies. Look in
`outcomes-SYSTEM` for `previous/build/numpy-tests.json`, `numpy-tests.json` and `reference.json.xz`.

The third workflow, [Package checks](.github/workflows/release.yml), builds the Python
source archive, tests twelve wheels on their target systems and verifies the ten Rust libraries.
Run it by hand. `python tools/check_packages.py` checks versions and dependency pins locally.

[Downstream comparisons](.github/workflows/downstream.yml) runs each package
on a separate standard Linux x86-64, Linux Arm64 or Apple Silicon runner. It starts
when its workflow file changes on main or on manual dispatch. Its one-day artifacts contain test IDs, reasons
and logs for both runs. Download these before they expire to inspect failures.

[Recorded calls](.github/workflows/replay.yml) compares the pinned corpus on
Linux x86-64. Its one-day artifact includes each driver log and the new outputs.
See [the replay guide](docs/REPLAY.md).

### C interface checkpoints

The [earlier log](https://github.com/notaustindaniels/rustynumpy/blob/8e1ae9e/HANDOFF.md#c-interface-checkpoints)
has the sequence of fixes and intermediate measurements. Use the latest run for comparisons.

* The implementation lives in `crates/rustynumpy-python/src/capi.rs` and
  `src/capi/` in that crate. The NumPy 2.5.3 capsule layouts include all 346
  populated array entries and all 44 populated ufunc entries, preserving
  holes. On LP64, `flatiter`, `broadcast` and `ufunc` occupy 2,632, 816 and
  240 bytes. Check positions before and after DType registration. Direct
  struct writes, ownership and error conventions matter as much as type sizes.
* The probe in `tests/capi/layout.c` builds against each set of headers. It
  checks native iteration, memory handlers, descriptor and string operations,
  casting, legacy registration, ArrayMethods, indexed loops and ufunc callbacks.
  The native probes exercise a subset of possible callers. Private structures
  and third-party DTypes that own references need special care.
* Linux long double storage uses 16 bytes with x87 extended precision on x86-64
  and IEEE binary128 on Arm64. Apple Silicon and Windows use binary64. The
  native path includes scalars, casts, sorting, FFT and text I/O. Linux Arm
  needs the platform's arithmetic helpers to report floating-point exceptions.
* `np.get_include()`, Cython declarations, the C random and math archives,
  f2py and the configuration commands come from the build. The random module
  exposes the Cython capsules. The consumer check compiles and runs C, Cython
  and Fortran programs. Details are in [DOWNSTREAM.md](docs/DOWNSTREAM.md).
* [Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52185096491)
  and [Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52184134149)
  reproduced every ordinary pass in all three suites. Two SciPy sparse
  optimizer cases marked xfail passed unexpectedly only on NumPy.
  [Tracing them](https://github.com/notaustindaniels/rustynumpy/actions/runs/52188272746)
  found a difference in dot-product rounding that eventually changed solver
  status. `c9d876f` follows Accelerate and OpenBLAS Skylake-X for contiguous
  binary64 vectors. This Mac matched all 2,688 probes and both 65-event
  solver traces. Count XPASS as a pass and recheck in the complete suites.
* [Windows](https://github.com/notaustindaniels/rustynumpy/actions/runs/52185971900)
  passed after the static libraries acquired their MSVC dependencies. The
  [last full CI run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52186778692)
  before the dot-product changes passed. Check NumPy with and without the
  compiler-enabled baseline, which includes f2py.
* [Replay](docs/REPLAY.md) covers all 855,978 rows in 310 files. The first
  complete run on `a9d68a2` finished all 147 drivers. It found differences,
  including the Rust iterator's actual internal sizes, dispatch caching,
  structured records and floating-point results. Subsequent fixes restored
  cold-cache probes, preserved record offsets and alignment, and kept
  Python tuple sizing separate from the core dtype size invariant.
* C DType zero-initializers now see the native descriptor, alignment and
  strides through NPY_DT_get_fill_zero_loop. The C probe checks raw bytes,
  both memory orders, resize, scalar and empty cases, a null loop, errors
  and release of auxiliary data. It passed with both header sets on this
  Mac. Native DTypes that own references are still rejected at registration.
* [macOS optimizer](https://github.com/notaustindaniels/rustynumpy/actions/runs/52189362636)
  matched every outcome on c9d876f. Both Linux and macOS matched both
  sparse solver traces exactly. The [Linux optimizer](https://github.com/notaustindaniels/rustynumpy/actions/runs/52189358797)
  then found a COBYLA callback discrepancy. The diagnostic now records
  PRIMA operations with their strides. This Mac passed both versions of
  the COBYLA case, with different matrix-vector reduction orders.
* The C and Python text readers keep the one-element stride on an
  implicit empty result. File separators use platform C char comparison.
  Void comparisons obtain their output layout from the shared iterator.
  Tested with both header sets, 30 file/string cases, 79 formatting
  tests, consumer smoke checks and 512 core tests (the last before
  these reader changes). The Mac cannot encode the pinned 16-byte
  long-double fixtures for these replay drivers. Use x86 Linux.
* Apple Silicon now uses four lanes for strided double dots and two
  for small matrix-vector products, with the wheel's separate trailing
  products on contiguous rows. This Mac matched 1,554 strided dots,
  1,200 padded/offset matrix-vector products, all small-products
  diagnostics, and both sparse traces. COBYLA passed on both implementations.
* [Linux on a6aa0c1](https://github.com/notaustindaniels/rustynumpy/actions/runs/52190152625)
  first diverged in COBYLA at a strided vector times a two-column matrix.
  The Skylake-X path now uses fused sums for non-unit strides and narrow
  column-major products as well. The Rust loops reproduced all 1,896
  applicable scalar results from the Linux probe and that first matrix
  product in isolation. In the
  [optimizer comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52191033929)
  on Skylake-X, the 3,480 ordinary passes and four unexpected passes
  matched, as did all 65 frames of each sparse solve.
* [Memory testing](https://github.com/notaustindaniels/rustynumpy/actions/runs/52190155885)
  caught an unsafe interaction between tuple dtype sizing and subarray
  expansion on this branch. The element count can be zero even though
  the descriptor has a nonzero size. The core and Python constructors
  now reject inconsistent storage. Binary file reads consume the padding
  separately and honor short reads. Both header builds, all three consumer
  smoke tests and padded blocks on seven base dtypes passed locally.
  Restart full comparisons on the fixed build. The old native Mac run
  was stopped before testing.
* The downstream runner now validates the installed test code, modules and
  native libraries against each distribution's RECORD before the first
  test and after each side. This Mac verified 426 NumPy, 1,097 SciPy,
  1,485 pandas and 298 matplotlib files. The comparison and replay unit
  tests passed, as did the 515 core tests including the padding fix.
* A zero-width text field gains one character when copied, unlike a
  view. Copies of memory maps now accept that change and reshape
  recomputes strides on the new allocation. The Mac matched all 512
  copy/reshape probes and 12 memory-map cases, including both Unicode
  byte orders. Existing memory programs are unmodified. The new padded
  block program binds its argument explicitly.
* Non-finite long doubles and complex long doubles now give the scalar
  conversion errors of the 2.5.3 wheel when converted to integers. The
  Mac matched 24 scalar and string formatting probes. The compiler,
  layout and downstream smoke checks passed. A small end-to-end comparison
  with code verification matched all 16 SciPy constants tests.
* The replay found that the mask used to find nonzero indices treated x87
  padding and the sign of negative zero as values. Extended precision now
  uses the same typed check as count_nonzero. Tests include swapped and
  reversed data and dirty x87 padding. The 516 core tests and both native
  probes passed locally. Verify on extended-precision Linux as well.
* The [full SciPy suite on macOS](https://github.com/notaustindaniels/rustynumpy/actions/runs/52190159230)
  matched every outcome on a6aa0c1, including 87,914 ordinary and
  21 unexpected passes. Both failed the same three singular-matrix cases.
  [CI on c15eda2](https://github.com/notaustindaniels/rustynumpy/actions/runs/52192071830)
  passed all seven jobs, including 242 memory programs, 2,760 Rust tests,
  48,240 passes against the older baseline and 49,322 on a fresh one.
* Axis conversion now treats only NPY_MIN_INT as NPY_RAVEL_AXIS. C
  repetition and concatenation reject axis 64. Both native header
  probes and the Mac comparison of 22 operations across six axes passed.
* PyArray_FromBuffer and np.frombuffer now validate offset and length,
  expanded rank and then allocation overflow in that order. The check
  still rejects ranges that would overflow in C. All 210 combinations
  of input lengths, counts, offsets and extreme subarray ranks matched
  NumPy locally.
* Validate this snapshot with the full Mac and Linux wheel comparisons,
  CI with a same-host reference, Other systems, Package checks and recorded
  calls. Replay now reports the host CPU levels and runs the original wheel
  separately after the port. An x86-64-v4 CPU is needed for all 147 drivers.
  Keep strict differences visible even when the wheel differs too.
* The snapshot at 31c6fa2 passed all 517 core tests locally. The
  [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193518615)
  and [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193513987)
  jobs and this Mac are checking the same code. Use ubuntu-24.04-arm
  to test the binary128 ABI as well. Both sides of the Arm Linux
  comparison use PyQt6 to supply the clipboard fixture. All other
  hosts still use PyQt5. The platform markers and workflow lint passed.
* The comparison with the earlier port uses exact IDs. Its six unit
  cases passed and a self-comparison of the fresh Linux results found
  all 49,325 passes (including extra successes beyond the reference).
* The first Arm64 Linux pandas run failed during pytest startup on both
  sides. PyQt6 could not load libEGL.so.1. Install the offscreen Qt runtime
  on that runner and check the clipboard before building. A collection
  error on both implementations still fails the comparison.
* [CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193509053)
  on 31c6fa2 passed 2,762 Rust tests, 243 memory programs, 643 differential
  cases, the native consumers and 49,319 of 51,475 wheel passes. All
  [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193525984)
  passed. The [recorded calls](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193510289)
  all ran. Of 713,945 calls, 6,227 differed from the recordings. Of 142,033
  private kernel results, 6,365 differed. The strict comparison reports failure.
* The index-fuzz replay exposed an unnecessary allocation. A single int8
  index broadcast to (2**31, 2**30) overflowed during conversion to intp
  before the selection shape could be checked. Convert and validate repeated
  indices once and keep their zero strides when visiting the selection.
  The original wheel diagnosed the prefix overflow on this Mac too. Added
  core and memory tests for overflow, repeated assignments and empty targets.
* The wheel run on the same Linux host completed all 147 drivers. Its
  only 243 differences were warnings. Every one was identical to an entry
  in the port's differences file. Keep these visible in both sets of totals.
* In the mixed concatenation replay, an explicit unsized dtype was using
  intp for every Python integer. This could silently truncate integers
  beyond uint64 when converting to strings. Use each array's descriptor
  to determine the output width or reject the cast. Keep weak scalar types
  for normal promotion and casting rules. Four small differential cases
  now cover these inputs and repeated index arrays.
* In the random resolver replay, 23 rows and the dictionary of outcomes
  differed because a record with several fields gained an extra exception.
  NumPy's structured cast resolver rejects it without setting one. Preserve
  this distinction for nested records while passing through a real single
  field exception. The wheel on this Mac showed the same behavior for
  string and datetime casts. Added checks for all four parametric targets.
* The new overflow test also constructs a raw index. Its safety block
  must cover Index::new as well as the assignment. Both use the same
  live scalar storage. This only changes how the new test is built.
* In linspace with a swapped float array and a Python scalar, the latter
  contributes a class but no descriptor. The converter preserves the
  single descriptor's byte order and metadata. With two numeric
  descriptors it still returns a native dtype. Checked the original
  behavior on this Mac and added both forms to the comparison.
* Legacy scalar formatting was connected to the Python print context,
  but array casts had no host hook. A float16 value written as 0.0999756
  in legacy mode was becoming 0.1 in the port. Read the same context
  during transfer setup and validate its ContextVar before use. Added
  comparisons inside and outside the scope for five numeric types and
  three string types. Test both implicit and attached calls.
* The view replay exposed a permissions difference. Calling setflags
  with write=True and uic=False together must fail for a read-only view,
  even when its owner is writable. Check the same flags as NumPy and
  retain the owner so the view stays valid. Preserve the requested
  alignment on this error path. Added a lifetime regression for both
  kinds of owners and broadcast views.
* Extend the consumer check to a fresh virtual environment without a
  reference NumPy installation. The full test runner still keeps the
  wheel available for comparison. All three matplotlib comparisons on
  the 31c6fa2 runtime were exact, including the two unexpected passes on
  Apple Silicon and 8,836 ordinary passes on each Linux system.
* For stacked dot products of object arrays, the results matched but
  Python methods ran in a different order. Check all 16 multiplications
  of a 2 by 2 matrix with two right matrices. Finish a row before
  starting the next for both object and registered dtype callbacks.
* Promotion of renamed empty fields reconstructs a list. Assign generated
  names and check collisions before testing the original offsets and
  preserving identity. NumPy can raise KeyError for a missing original
  key only when reusing the same descriptor. Verified the distinction
  with separate and identical descriptors on this Mac.
* The Arm64 [compiler and test run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52196035887)
  passed on 3a85493. In [the earlier x86-64 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52194870143)
  the wheel and port both skipped test_runtime_feature_selection on a
  machine with one non-baseline dispatch level. The saved baseline has
  a pass there. Keep the comparison strict and verify on a host with
  all relevant CPU features too.
* Run AddressSanitizer across the C interface too. The CI memory job
  builds both the extension and the two C layout probes with the same
  Clang runtime and then exercises the PyPI wheels. Also collect the
  previous port's outcomes if a comparison with the saved baseline
  fails, so a CPU difference cannot hide the same-machine comparison.
* The next complete replay on 0d1b535 matched every row in both dtype
  resolution tables and the mixed creation cases. Two index-fuzz records
  still differ in padding of intermediate structured arrays. The bytes
  of the fields agree. An identical wheel replay differs on 243 warnings.
* [Arm64 Linux SciPy](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193733167)
  matched all 87,945 passes and 22 XPASS outcomes on the 31c6fa2 runtime.
  The full comparison workflow now separates the NumPy wheel from the
  consumer environment. With `--reference DIR`, both workers reject even
  a shadowed second NumPy on their import path. Eight runner tests and
  an isolated comparison of all scipy.odr tests passed locally.
* [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193518615)
  on 31c6fa2 matched 87,957 regular passes and 22 XPASS in SciPy. Both
  implementations also passed the test with the one-ULP parameter label.
  The three-way comparison found all 48,226 old NumPy passes shared with the
  live wheel, including XPASS. The strict two-way results remain available.
* Replay of core/npy_headers record 225 found the wrong error for a pair of
  maximum-size fields. All three forms of the input reproduced it locally.
  Convert a dictionary's explicit itemsize before rejecting its checked
  total extent. Never construct a dtype with an overflowing size. Use the new
  core regression and the layout probe to check the order and the error text.
* Optional coverage is separate from the normal wheels run. The `extended`
  input to Downstream comparisons adds PyArrow, NumExpr, PyTables and file
  formats for pandas, sparse interoperability for SciPy and more backends
  for matplotlib. All three extra sets resolved on CPython 3.13. Install
  extras before separating the reference wheel. Do not combine results
  across different environments.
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
know of each other. Only this one goes on. That branch has its own notes in its `docs/HANDOVER.md`, and a corpus under
`crates/*/tests/golden/*.jsonl.gz` with 855,978 records of NumPy 2.5.3 results. The port replays these
without importing the other branch's implementation. Use [the replay runner](docs/REPLAY.md). Its `tools/fuzz` and its list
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
  in the versions that NumPy uses. NumPy's AVX-512 vector math library can give different last digits.
  Follow the platform's reduction order for double dot products when it affects convergence.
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
  tests. The full Linux comparison uses `--memory 10 -j 2` and runs them too.
* **`PySlice::new` of PyO3 0.30.1** never releases its three numbers. The extension has a function of its own.
* **Working side by side without merging.** Two ports at once cost far more than one. And a change of 31 files, with
  which classes of arrays saw every copy that a function makes for itself, was in conflict with 17 files on the day it
  was written. Others had solved most of it in another way by then, so only its tests were taken over; what is left of
  the difference is in [DEVIATIONS.md](docs/DEVIATIONS.md#python). Merge small changes early.
