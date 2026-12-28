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

**Python package.** In [the compiler-enabled comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193509053)
on Linux x86-64, 49,319 of 51,475 tests that pass with NumPy also pass here (95.81 %).
This includes all 971 f2py tests that pass with NumPy. The others are about what
is left out on purpose, nearly all of them (2,148) about a private module with NumPy's vector instructions.
[COMPATIBILITY.md](docs/COMPATIBILITY.md) lists them by file, and [DEVIATIONS.md](docs/DEVIATIONS.md) says what differs
from NumPy on purpose.

| System | NumPy's tests that pass |
| --- | --- |
| Linux, x86-64 (CPython 3.13, including f2py) | 95.81 % |
| Linux, Arm | 95.70 % |
| macOS, Apple's processors | 95.64 % |
| Windows, x86-64 | 94.32 % |

**Rust library.** It has 444 of the 498 public names of NumPy's main module, and all of `fft`, `random`, `strings` and
`emath`. `tools/rust_names.py` lists what is missing. Most of that only makes sense in Python.

**Speed.** On average 0.91 times the time that NumPy takes, and 0.96 on processors with AVX-512; the
[README](README.md#speed) has the details.

**Platform checks.** [CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193509053)
and [Other systems](https://github.com/notaustindaniels/rustynumpy/actions/runs/52193522188)
passed on `31c6fa2`. The Linux run included 2,762 Rust tests, 643 differential
checks, 243 memory tests, Miri and AddressSanitizer. The other systems use
the saved Linux baseline. The [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52197031818)
passed for the source distribution, all twelve native wheels and ten crates
on `52361c7`.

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

The [earlier log](https://github.com/notaustindaniels/rustynumpy/blob/9944a5f/HANDOFF.md#c-interface-checkpoints)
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
* The latest runtime is `b46c4fd`. Check the comparison reports for this
  revision as well as the earlier matched runs. The `extended` input runs
  additional dependencies including Arrow, NumExpr and vector graphics
  converters. Keep its results separate from the ordinary wheels run.
* The Apple M1 itself matched all 87,917 SciPy passes and 21 XPASS
  outcomes on `31c6fa2`, with no shared failures. On Linux the
  [binary probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52199121387)
  passed both header builds and an isolated scipy.odr comparison on
  `b46c4fd`, including the oversized dictionary header.
* `python tools/vendor_numpy.py --check` passed on the checkout. CI now runs
  it before testing the Python package. Regenerate from the tool if this
  fails. The isolated Linux runs also matched 8,836 matplotlib passes on
  [x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52198200975)
  and [Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52198017970).
* The [first native NumPy comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52198857333/job/161415733000)
  recorded all 179 wheel test files. After pip uninstalled the wheel,
  `find_spec("numpy")` still saw a package. Retain the strict check and
  use a fresh virtual environment with the same pinned test tools. Rebuild
  the development entry points with that interpreter before the port run.
* Isolated pandas ran all 202,015 Arm64 Linux passes with both
  implementations, then the path check failed in pandas.tests.io.
  During collection, pandas' legacy storage helper pops the script
  directory from sys.path. Keep that directory in position zero as in
  a normal Python invocation. The real helper now preserves the chosen
  NumPy on both sides locally. Do not relax either isolation check.
  The `as-numpy` build without a wheel also passed 68 local tests of the
  NumPy API and configuration commands.
* [The extension ASan run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52198857333/job/161415732918)
  raised RecursionError on dtype("bool"). AddressSanitizer can keep a
  local variable off the native stack. Read the real stack pointer on
  x86-64 and AArch64. A small standalone build read the correct bounds
  on four Apple thread stacks and the cross-compiled Linux code reads
  RSP and SP. Both NumPy and the port rejected recursive descriptors and
  recovered in main and worker threads on the Mac. Keep use-after-return
  detection enabled when rerunning the full sanitizer check.
* The layout probe now checks which Python type each exposed type slot
  denotes, including private scalar DTypes, and checks singleton addresses,
  user-type count and the default casting rule. Slot contents and dtype
  hooks matched the NumPy wheel locally. A separate declaration audit covered
  259 array and 43 ufunc functions for parameter count and ABI widths.
  This cannot establish pointer ownership or the behavior of untested callers.
* The [instrumented Rust extension and C probes](https://github.com/notaustindaniels/rustynumpy/actions/runs/52200816750/job/161421950168)
  passed under AddressSanitizer with use-after-return detection. All
  [15 package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52199955154)
  passed again. The local M1 matched all 9,460 matplotlib passes, two XPASS,
  1,019 skips and 28 expected failures on `31c6fa2`.
* Report the compiler's SSE and SSE2 baseline on generic x86-64 targets.
  These instructions can occur outside any dispatched loop. The existing
  feature mask code rejects attempts to disable them. The Arm64 baseline
  includes NEON. Checked the constants in rustc output for x86-64,
  x86-64-v2 and both Arm64 targets. Removed the old exception for NumPy's
  test of disabling a baseline feature. Verify that test on Linux x86-64.
* The [as-numpy check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52200816750/job/161421949453)
  completed with no wheel installed. It matched 49,322 of 51,478 passes
  including all 971 f2py passes. On Linux Arm64 all 48,212 tests passed
  by both the previous port and wheel were preserved.
* Direct calls through the capsule found a problem the three wheels'
  tests did not expose. The Python `choose` method treats extra positional
  arguments as more choices. Call the underlying operation with the actual
  destination and clip mode. Keep zero-dimensional results intact for
  PyArray_TakeFrom, PyArray_Choose, PyArray_LexSort and PyArray_Round.
  The new C consumer checks output identity, object references, and byte
  order. It passed on the reference wheel locally. Verify both header
  sets on the next native builds.
* Vector inner and matrix products at the C boundary now preserve the
  zero-dimensional array for integer, object and half inputs. NumPy's
  BLAS path returns a scalar instead. The Python wrappers keep converting
  both to scalars. Checked types and output identity in a new native
  consumer against NumPy 2.5.3 for seven dtypes on Apple Silicon.
* An isolated Arm64 run returned HTTP 503 for SciPy's ascent data on both
  sides. The comparison now fails on any fixture error, even a shared one.
  Each SciPy dataset worker fills its own cache via SciPy's download_all
  with network retries before running the untouched tests. All five passed
  locally under isolation with each implementation. The old report with
  four fixture errors now correctly fails comparison. Nine runner tests
  passed. Repeat the entire Arm64 suite for the final numbers.
* The [selection probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52202504499)
  passed with both header sets on Linux x86-64. The latest three-way
  comparison preserved all 48,223 passes shared by the old build and
  NumPy. The job still failed its saved AVX-512 baseline because both
  current runtimes on the host with only AVX2 skipped the runtime feature
  selection test. Keep the saved check and test on a v4 host as well.
* A direct survey of 3,160 native calls on the Mac found that the Python
  reduction methods and the legacy C reductions differ for scalar axes,
  object outputs, and variance. Use ufunc reductions and the C order of
  operations. The native checks cover twelve reductions and output
  identity, and pass on the wheel locally. A separate memory test covers
  PyArray_Std writing to a scalar output. On the reference wheel that call
  caused a bus error. Use the memory program on the port alone.
* Compare type-number casts with the safety registered for a pair of
  classes. A destination such as S, U or V can be too narrow, even if
  a particular descriptor permits a safe cast. Keep promotion and
  instance casting separate. Exercise the scalar-kind callbacks and
  per-kind casts of a third-party dtype. The reference probe on Apple
  Silicon now records 9,032 cast decisions before and after registration.
  Linux CI on `5484069` has passed the earlier native products and
  reductions checks. Verify this expanded matrix on the next port build.
* The C iterator probe now covers ranges, resetting an operand base,
  compatible strides, access flags, removing an axis and the multi-index,
  delayed buffer allocation, fixed strides and first visits in a reduction.
  Compiled the consumer once on the M1 with NumPy's headers. The same
  binary handled all four sequences with both the wheel and the port.
* The C consumer now exercises the remaining ufunc entry points directly.
  It passes strided real, complex, half and object callbacks, handles the
  floating-point status under `errstate`, validates casts and creates a
  generalized loop, a reduction with identity 7 and a structured loop.
  The new callbacks passed with the wheel and the Apple Silicon build.
* A second native fixture now checks the six array field-access slots
  and four time-scalar slots against the 2.5.3 headers. It exercises raw
  allocation, the lifetime of a reversed view, writeback and reference
  counts inside strided, unaligned structured records. The additional
  fixture passed on the Mac with the wheel and the port.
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
