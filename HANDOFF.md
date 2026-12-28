# Handoff

State of 28 December 2026. Start here for the current results and the commands to repeat them.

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

**Compiled wheels.** The first [full comparisons](docs/DOWNSTREAM.md#measured-compatibility)
matched all test outcomes of SciPy, pandas and matplotlib, including XPASS,
on macOS Arm64, Linux x86-64 and Linux Arm64. The comparison tool also
supports an isolated run in which each worker sees only its own NumPy.
Keep checking these results on the latest changes. The C interface has
limits for other callers listed in [DEVIATIONS.md](docs/DEVIATIONS.md).

**Python package.** In [the compiler-enabled comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227940657)
on Linux x86-64, 49,323 of 51,478 tests that pass with NumPy also pass here (95.81 %).
This includes all 971 f2py tests that pass with NumPy. The others are about what
is left out on purpose, nearly all of them (2,148) about a private module with NumPy's vector instructions.
[COMPATIBILITY.md](docs/COMPATIBILITY.md) lists them by file, and [DEVIATIONS.md](docs/DEVIATIONS.md) says what differs
from NumPy on purpose.

| System | NumPy's tests that pass |
| --- | --- |
| Linux, x86-64 (CPython 3.13, including f2py) | 95.81 % |
| Linux, Arm | 98.45 % |
| macOS, Apple's processors | 98.46 % |
| Windows, x86-64 | 97.08 % |

**Rust library.** It has 444 of the 498 public names of NumPy's main module, and all of `fft`, `random`, `strings` and
`emath`. `tools/rust_names.py` lists what is missing. Most of that only makes sense in Python.

**Speed.** On average 0.91 times the time that NumPy takes, and 0.96 on processors with AVX-512; the
[README](README.md#speed) has the details.

**Platform checks.** [CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227940657)
passed on `fb274c2`. The Linux run included 2,769 Rust tests, 670 differential
cases, 248 memory tests, Miri and AddressSanitizer. The native build in a
separate environment without the NumPy wheel passed 49,323 of 51,478
same-host checks including 971 f2py tests. [Other systems](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227974814)
passed on `fb274c2`. Compared with the pre-C-API port, macOS gained 207
passes and Windows gained 121 with none lost. Arm Linux gained 1,098, with
the nine collection changes described below.
The [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52218854993)
passed for the source distribution, all twelve native wheels and ten crates
on `fb274c2`.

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

GitHub has five workflows. CI starts with every push to `main` or by hand.
Use the standard public runners. Other systems is manual.

When starting [CI](.github/workflows/ci.yml) by hand, set `reference` to compare
against a fresh NumPy 2.5.3 wheel and `previous_port` to rebuild the state before
the C interface (`d63aedc`). The latter runs both ports and the wheel on the same host.
Keep both comparisons. The two-way command
`python tools/numpy_tests.py compare --preserve-passes --baseline OLD --outcomes NEW`
strictly reports lost passes. The [Linux comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52219048904)
found 1,099 new passes and nine old ones that no longer pass. The earlier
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

The [earlier log](https://github.com/notaustindaniels/rustynumpy/blob/4f83877/HANDOFF.md#c-interface-checkpoints)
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
* For the sparse optimizer and COBYLA regressions, the order of double
  dot products and narrow matrix-vector products affects convergence.
  See the [traces](docs/DOWNSTREAM.md#sparse-optimizer-diagnostics),
  `crates/rustynumpy-core/src/loops/dot/` and the small GEMV kernels.
  Apple Silicon and OpenBLAS Skylake-X need different orders.
* Replaying the other branch uncovered issues in large broadcast indexing,
  descriptor promotion, recursive casts, text formatting, read-only views,
  object dot order and the error for an oversized dictionary itemsize.
  Keep the safety checks against invalid field layouts. The byte comparisons
  include private kernel results and still differ. The original NumPy wheel
  itself differs on some warnings. Always retain both reports.
* The Mac itself completed the full comparison on `31c6fa2`. SciPy had
  87,917 passes and 21 XPASS, pandas 203,075 passes, and matplotlib 9,460
  passes and 2 XPASS. No shared failures and no differences. Repeat with
  `--reference` and no NumPy wheel in site-packages for the latest build.
  The `extended` workflow input runs extra dependencies such as Arrow,
  NumExpr and vector graphics converters. Keep those results separate.
* Keep both the before and after checks of sys.path in isolated mode.
  One pandas fixture can remove the first non-package path. Warm SciPy's
  dataset cache in each environment and fail on any fixture error. A
  failed download in both runs does not count as a pass.
* Keep the actual stack pointer check under AddressSanitizer. Its fake
  stack otherwise gives spurious RecursionErrors. Check recursive dtypes
  on both the main thread and a Python worker with use-after-return enabled.
* Keep the independent C calls. In particular, NumPy's C functions can
  return a zero-dimensional array where Python would convert to a scalar.
  They also distinguish type-number cast safety from sized descriptors.
  Exercise the strided callbacks, custom identities, unaligned object
  fields, legacy registrations and writeback against both header sets.
* Check the pre- and post-registration capsule masks, scalar identities
  and dtype hooks. A separate audit of all 259 array and 43 ufunc functions
  found matching ABI widths and parameter counts. This cannot establish
  ownership or the behavior of untested callers.
* Direct consumers now check the argument converters with real PyArg_ParseTuple
  calls. Preserve subclasses in PyArray_Converter, ensure writable C storage
  for other objects, accept scalar dimensions and return the full length of
  a truncated sequence. NPY_SWAP is lowercase, and the public casting
  converter rejects same_value. The M1 quick build matched the wheel in
  216 option cases, 23 shape and conversion cases and 15,872 operation and
  dtype comparisons. Clippy, both native header builds and the three
  downstream smoke tests passed.
* `tests/capi/array_calls.h` and `array_calls.py` cover the remaining
  constructors, protocol conversions, views, sorting, selection, dumps and
  debug entry points. Both normal header builds passed on the Mac. A
  separate build counting table accesses in the compiled consumer reached
  all 259 array and 43 ufunc functions on both sides. A read proves coverage
  of a slot, not coverage of every argument or error path.
* PyArray_DebugPrint now lists each owning array, the named flags and
  shape, strides and dtype in NumPy's order. The compiled consumer and
  Clippy passed locally. NpyIter_DebugPrint reports the real Rust state
  size, so this number still differs from NumPy's allocator in the replay.
* The first additional pandas run with Arrow and NumExpr found 65 lost
  passes on Linux. In particular, a C extension can finish a fresh
  datetime descriptor by setting its unit before or just after allocation.
  The port saw a generic unit in both cases. Reproduced with a small C
  caller on the Mac. Also investigate the expression timeout.
* `python tests/capi/slot_reads.py` repeats the native consumer with
  counters inserted in its preprocessed C source. The counts matched
  between the wheel and the port across all 302 functions on Apple
  Silicon. Retain the normal uninstrumented check as well.
* Arrow 27 writes a fresh time descriptor's C metadata before or just
  after allocating an ndarray. Both paths now initialize a private,
  immutable engine dtype while preserving earlier borrows and keeping
  the global defaults generic. The Mac check covered both scalar kinds,
  two multipliers, and 96 PyArrow conversions across four resolutions,
  including nulls, empty arrays, views and copies. Native checks passed
  and six affected pandas modules gave 155 passes and 47 upstream skips.
  The separate NumExpr issue reproduces at a 1,024-element buffer boundary.
* A buffered NpyIter must publish a final inner length of zero when
  iternext returns false. NumExpr reads this after each full block while
  the GIL is released. Before the fix a 1,024-element evaluation hung.
  After the fix NumExpr matched across block boundaries and all 255 tests
  in pandas.tests.test_expressions passed locally. The C fixture checks
  the final length after each reset and several different range sizes.
* Added Jinja2 and odfpy for the extended pandas fixtures. Missing
  spreadsheet writers had failed on both sides. PyPI has no wheel for
  the pure-Python odfpy 1.4.1 package. Only that fixture may be built
  from its source archive. Verified pip installation and imports in a
  fresh environment. The Mac comparisons for the affected Arrow,
  expression and parser modules matched at 2,087 passes on each side.
* At `835b216` the M1 release build passed both header probes with 926
  recorded slot reads per implementation, the Cython and Fortran checks,
  15,872 direct comparisons and the three wheel smoke tests with NumPy
  absent. All 15 [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52207492779)
  passed. A focused Linux run of pandas.tests had 2,683 passes with both
  builds, including all the expression cases.
* The [strict replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52207399344)
  covered all 855,978 records at `835b216`. All 147 drivers finished.
  6,148 calls and 6,333 kernels differed at byte level. Even the control
  wheel differed on 243 calls and 16 kernels. Keep the differences visible.
  Some cases exposed x87 casts to narrow integers, signed zero selection
  in extended extrema and signalling NaNs in indexed operations. Use the
  x87 conversion width and the host's scalar reduction order.
* The ufunc's C header flags and those of an already registered method
  have different lifetimes. Set the header flags after binding the initial
  methods. The wheel and port agree on the headers of all 130 built-in
  ufuncs and on runtime flags across 1,184 signatures. The Apple Silicon
  probe also matched 720 sets of reductions, indexed operations and
  elementwise extrema. At extension startup select the host's Arm FMAX
  and FMIN indexed exception behavior. Standalone Rust retains its
  documented x86 comparison behavior. Use the Linux jobs to check x87
  and binary128, which the local Mac does not have.
  All 523 rustynumpy-core unit tests passed locally with the original
  expectations. The stricter saved CPU comparison on 835b216 flagged
  test_runtime_feature_selection on an AVX2-only host. The previous port,
  new port and NumPy all skip it there. Keep the saved AVX-512 check.
* A native consumer of `_resolve_dtypes_and_context` now sees an actual
  PyArrayMethod_Context with its caller, an opaque method object and the
  exact operand descriptors. Each bound loop has its own NpyAuxData,
  which keeps the Rust state independent of the address of the context.
  Check capsule ownership before accessing private fields. Both native
  builds on the M1 compared 130 ufunc headers and 1,184 distinct signatures,
  reusing method handles and running a negative-stride loop without the GIL.
  All 1,249 advertised signatures (counting repeats) also matched for
  presence of the auxiliary allocation, destructor and clone hook.
* The new Linux edge probes found two more differences. Arm converts to
  small unsigned types with an unsigned intermediate and reverses the
  operands of indexed fminl and fmaxl. On x86-64 check the first stage
  of the eight-way extrema reduction. The x86 dataset job also saw HTTP
  503 responses in SciPy's upstream fixture on both sides.
* Applied the Arm narrow unsigned and indexed binary128 fixes. The x87
  reduction now reverses arguments within the eight accumulators only,
  preserving the merge and tail order. Reconstructing this tree matched
  all 4,403 zero-valued extended reductions in the recorded cases. Check
  the wider set of casts on both Linux hosts, including signed fractions,
  NaNs and values around the limits of both 32-bit integer types.
* [Arm Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211318206)
  passed the expanded native probes on `bc23de2`. To prevent transient 503
  responses from dropping SciPy's four network-backed tests, try the
  contents API for the same three files after retrying the raw URLs.
  Pooch uses the installed SciPy SHA-256 registry in either case. Verified
  all three hashes after simulating HTTP failure with an empty local
  cache. The unchanged five tests in scipy.datasets passed on both sides
  and all ten comparison runner tests passed. Fixture failures remain fatal.
* [x86-64 Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211314602)
  also passed the expanded probes on `bc23de2`. The dataset check passed
  [in isolation](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211723278).
  On this Mac the NumPy and rustynumpy ufunc implementations both rejected
  the other's real loop capsule and could then bind their own exactly once.
* Require the comparison command to fail for gains or any other change in
  outcome, as well as lost passes, identical builds or an empty run. All
  18 runner checks passed. Rechecking the full saved reports still agreed
  on the test outcomes, including the one-ULP SciPy ID and shared failures.
  [Extended pandas](https://github.com/notaustindaniels/rustynumpy/actions/runs/52207391975)
  at `835b216` finished with 248,647 passes on each side and no differences.
  Both failed the same NumExpr test on a warning about bitwise inversion
  of a Python bool. The Arrow and NumExpr fixes eliminated the earlier
  port-only failures and the hang.
* A third-party ArrayMethod could see an adapter in its strided loop
  capsule. Expose the actual callback, the exact NpyAuxData from get_loop
  (including NULL) and the runtime flag bits. NumPy writes 2 to the byte
  that carries NO_FLOATINGPOINT_ERRORS. The new C probe first reproduced
  the difference, then passed with both header sets on this Mac, including
  GIL-free invocation and exactly one destruction per allocation.
* The [package matrix](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211850234)
  passed at `1002540`. A full local run of the Linux memory programs
  found two missing Linux device or sysfs paths and three enormous
  allocation tests killed by macOS without Linux's virtual memory limit.
  Use the bounded Linux job for the full set. The concurrent sort
  program also found a panic on Arm. The scalar integer path now sorts
  a private copy of the ranks. All seven reproductions on this Mac
  failed before the fix and passed afterwards (625–645 iterations each).
  The original stress test, the new integer and datetime cases and the
  foreign loop capsule test all passed, as did the 116 rnp-sort tests.
* Legacy half sort and argsort now put NaNs last, while the separate
  compare callback still orders them first. Both header sets passed the
  direct probes. In 1,728 extra calls per operation on this Mac, all
  index orders agreed. The 90 byte differences left in quicksort are
  floating-point NaN bits or the sign of equal zeros. Stable and heap
  sort matched byte for byte.
* Linux replay on `bc23de2` showed quiet-bit and invalid-flag differences
  in ceil, floor, trunc and rint on signalling NaNs. The x86 kernels now
  quiet these values with arithmetic. All 44 rnp-math tests and 56
  direct checks of flags and payloads passed on the Mac. Repeat the
  probes on both Linux targets and check the new replay counts.
* Both [x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52214895066)
  and [Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52214898385)
  Linux passed the rounding checks on `74bb94e`. The earlier full run
  at `1002540` had one [macOS backend signal test](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211833810)
  marked xfail by matplotlib which passed unexpectedly on the port.
  The same wheel had produced both outcomes in different runs. Retain
  both outcomes and require equal results for the latest build. The
  [extra Linux dependencies](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211855239)
  gave the same outcomes for all three packages.
* The `74bb94e` replay matched all 1,022 core math vectors and 161
  half vectors, correcting the 26 rounding differences. That host
  lacked AVX-512 and could not run two v4 drivers. Repeat the entire
  workload on a host with v4.
* The legacy quicksort hooks now use the native numeric sort and the
  x86 vector argsort accepts the caller's permutation. On Arm the
  short sorting networks order signed zeros and quicksort normalizes
  NaNs. The two header probes, smoke tests and 690 Rust tests passed
  here. Of 1,800 extra sorts all 1,128 short results matched byte for
  byte. Large unstable sorts differed only in zero signs. Running NumPy
  twice changed 214 of those outputs, including 158 sign counts.
* The [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52216592575)
  and [Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52216595742)
  probes passed on `bc5deee`. On the local M1 all 302 function declarations
  and the C, Cython and Fortran consumers passed. A further 15,872 direct
  comparisons matched. In the [replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52216598992)
  the sort kernels matched. Six results for unsorted complex unique on
  x87 had the right values in a different order. Hash the four native
  fields per component, excluding the padding as in NumPy. Recomputing
  bucket order reproduced all six recordings. Check the Rust build with
  deliberately different padding on duplicates and repeat the replay.
* On `91e71c5` the probes passed on [x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52218266647)
  and [Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52218270101)
  Linux. All 6,592 unique records now match. The [full replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52218273622)
  ran all 147 drivers twice. The Rust build differed in 6,095 regular
  calls and 6,305 kernels. The wheel differed in 243 regular calls.
* On an [AVX2 host](https://github.com/notaustindaniels/rustynumpy/actions/runs/52216603575)
  the saved AVX-512 check again flagged one feature-selection test. The
  wheel and both ports had the same skip reason. No shared passes were lost.
  The new CI job has AVX-512. In the extra Linux Arm environment, install
  the ASV test helper from its pinned source archive. PyPI has no wheel for
  this platform. Run solver diagnostics only after the suites actually run.
* [Linux CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52219048904)
  passed on `91e71c5`. The same-host checks with and without the wheel
  both matched 49,320 of the 51,475 NumPy passes. Of the earlier port's
  passes, all 48,223 that also passed on the wheel still pass. See
  [the strict replay counts](docs/REPLAY.md#measured-replay). The extra
  Linux Arm run on `648752a` built ASV successfully. The isolated local
  M1 SciPy run on `bc5deee` matched 87,917 passes and 21 XPASS, all
  skips and all expected failures. The same Mac matched 9,460 passes
  and one XPASS for matplotlib. It also matched all 203,075 pandas
  passes. No test changed outcome in those three local runs.
* All three standard hosted comparisons on `91e71c5` and the two
  extended Linux runs matched. The [extended Mac comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52219575385)
  lost an XPASS in SciPy's `test_sepfir2d_strided_3[numpy-float]`.
  Two focused runs of scipy.signal
  ([first](https://github.com/notaustindaniels/rustynumpy/actions/runs/52224242197),
  [second](https://github.com/notaustindaniels/rustynumpy/actions/runs/52224246106))
  reproduced it. SciPy marks the case as flaky. Keep its marker, both
  outcomes and the failed comparison. All 840 direct checks of the
  input conversions agreed on the Mac, including strides and aliasing.
* A separate direct check found that the old PyDataMem slots were
  invisible to tracemalloc. Match NumPy's raw CPython allocation,
  tracing and separate caches for data and dimensions. Remember the
  size of each block even when the public layout changes. Keep external
  malloc blocks and custom policies separate. With regular CPython and
  `PYTHONMALLOC=debug`, the new checks of tracing, resizing, zeroing,
  strided conversions and the three compiled packages passed on this
  Mac. Both header sets passed and the instrumented probes read the
  same 302 function slots. Repeat the full comparisons, including the
  extended Mac environment, before merging.
* With `fb274c2`, the regular Mac signal comparison and the extended
  one on the local M1 both had 15,893 ordinary passes and four XPASS
  on both implementations. The [focused hosted comparison with extra dependencies](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227934452)
  still lost the same XPASS. The allocation change fixes a real tracing
  difference but did not correct this SciPy result. Leave the tests,
  the marker and the strict comparison intact.
* Use `--single-session` as an additional check for state shared between
  components of a package. It sends exactly the existing targets to one
  pytest session. The original component runs remain the default. All
  21 runner tests passed and the two modes listed identical paths on
  this Mac. Retain both results even when they disagree.
* The local release build at `fb274c2` passed both header sets with and
  without Python's debug allocator. The 302 instrumented functions had
  the same 942 reads on each side. The 15,872 other native comparisons
  matched. Cython, both static libraries (70 and 194 symbols) and a
  compiled Fortran call worked. A three-thread check of raw C blocks
  and resizes at ranks 1–64 left no NumPy traces after 3,360 cycles per
  build for each of pymalloc, debug and malloc.
* In a clean CPython 3.13.18 virtual environment on this Mac,
  [building directly as numpy](docs/DOWNSTREAM.md#try-the-three-packages-without-a-numpy-wheel)
  let pip install all three PyPI wheels without fetching a NumPy wheel.
  Pip checked the dependencies. The original wheel hashes matched 1,097
  SciPy files, 1,485 pandas files and 298 matplotlib files, including
  the compiled code. Isolated Python imported the consumers first and
  passed the numerical and drawing checks without PYTHONPATH. Both
  numpy-config and f2py resolved to this environment.
* [CI on the allocation change](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227940657)
  passed all seven jobs. The same Linux host gained 1,099 passes since
  `d63aedc` and retained all 48,226 shared with the old port and the
  wheel, including XPASS. The three additional ordinary NumPy passes
  since the previous report were all CPU feature tests on this runner.
  [Both strict replays](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227943504)
  ran all 147 drivers. The port differed in 12,398 of 855,978 records
  and the NumPy control differed in 259. Keep both nonzero statuses.
* The extended Mac runner also saw the other direction of the earlier
  matplotlib GUI difference. The native macOS backend's
  `test_other_signal_before_sigint` with `show` timed out in a child
  process here after passing with NumPy. Both implementations have
  produced XPASS and XFAIL on this test. Keep all observed outcomes.
* [Other systems](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227974814)
  passed at `fb274c2`. The [extended hosted Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227946996)
  still lost the XPASS on SciPy's seven-tap filter over five columns
  and the matplotlib macOS signal case. Both upstream xfail markers
  remain intact. The [ordinary hosted Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227950826)
  also lost the signal XPASS. Use `--repeat-pairs 4` with `--group`
  for diagnosis on one machine. Alternate which implementation runs
  first and retain all four comparisons and the within-build variation.
  No vote or later success can override a discrepancy. The 28 checks
  of the comparison tool, Ruff and actionlint passed locally.
* Use the ordinary PyPI wheels of SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2
  with the same interpreter and dependencies for both runs. These were the current
  compatible versions when work started. Supply missing test assets from the matching
  source archives. The package code and tests must stay unchanged.

## What is next

1. **Keep the Rust C interface compatible with NumPy 2.5.3.** Exercise the
   filled slots from compiled callers. Check array ownership and lifetimes
   across callbacks and native long double layouts on each host.
2. **Check SciPy, pandas and matplotlib unmodified.** Compare their full
   suites on the latest build by test ID against the same host's wheel.
   Investigate any lost pass, including XPASS. Keep all upstream markers.
3. Check headers, Cython, random, f2py, NumPy's own tests and the memory
   probes after each change. Inspect the [strict replay](docs/REPLAY.md)
   together with the same-host wheel control.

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
