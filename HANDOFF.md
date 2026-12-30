# Handoff

State of 30 December 2026. Start here for the current results and the commands to repeat them.

## The goal

**The port is unfinished.** Unmodified SciPy, pandas and matplotlib wheels from PyPI must
run with rustynumpy installed as `numpy` and pass the same tests of their own that they pass
with NumPy 2.5.3. Only rounding differences already documented in
[DEVIATIONS.md](docs/DEVIATIONS.md) may be excepted. Preserve NumPy's own test results.
Do not modify or skip tests to improve the comparison.

* Rust replaces the compiled parts of NumPy 2.5.3. Both the side-by-side
  `rustynumpy` package and the build named `numpy` use NumPy's Python files.
* The same code is a library for Rust programs, which do not need Python for it.
* Compare with NumPy's own tests and with the wheel directly, including error messages.
* Use stable Rust. The minimum version for this workspace is 1.101.

**Status.** The Rust C interface runs the three unmodified PyPI
packages. In the [clean installations](docs/DOWNSTREAM.md#measured-compatibility)
on Python 3.12 through 3.14, all 3,732,310 ordinary passes matched.
Of 4,103,357 outcomes, 4,103,354 agreed. The counts include
separate runs per interpreter, host and dependency profile.
On Apple Silicon the port lost two unexpected passes and gained
one. See the [results by Python version](docs/DOWNSTREAM.md#other-cpython-versions).
These differences and the [strict replay](docs/REPLAY.md#current-replay)
remain unresolved. The Rust C interface is now on `main`.
The [merged source](https://github.com/notaustindaniels/rustynumpy/tree/6546bf9896e09870e37c541dca8fb6bea8ada77d)
retains the comparisons and their original outcomes. Keep the
independent checks on `capi/verification` separate.

## NumPy 2.5.3 parity work

On `compat/numpy-2.5.3`, starting from `22966067`. The
[initial run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52712859564)
found six failures and an unhandled thread exception in the two dtype files.
Use `-W error::pytest.PytestUnhandledThreadExceptionWarning` when checking
these files so an exception on the small stack fails the test.

* **Fieldless object records.** The Python constructor inherits the size
  and object flags, including the restrictions on views. Only actual object
  fields participate in reference counting. The [GitHub check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52713590373)
  passed all 29 TestRecord cases, 53 engine dtype tests, the new nonempty
  record probe and Clippy. The test now counts against the pass requirement.
* **Nested subarray descriptors.** The [GitHub check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52714422598)
  passed 1,179 tests in test_dtype.py with one upstream expected failure,
  including the 200,000-deep teardown on a 1 MiB stack. Another probe
  checks hashing, comparison, changed byte order and a shared middle node.
  All 533 engine unit tests and Clippy passed. Keep the storage limit
  separate from descriptor construction.
* **StringDType.** An allocation now keeps its binding to a descriptor's
  arena during view creation, resize, and transfer to Python. Short strings
  live inline. Longer ones reuse an arena slot or move to the heap. The
  [same-runner comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52715791672)
  passed all seven previously missing non-SIMD cases. Both sides had
  4,186 passes, four skips and three expected failures across the two files.
  A separate comparison matched all 120 results including offsets and
  resize. Both core and text unit suites, the C layout probe and Clippy passed.
* **Packed values in C.** The allocator handle keeps its descriptor arena
  alive even when the caller uses a separate buffer. The [C API check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52717801786)
  loaded a byte copy, repacked a value several times and set it to missing
  using the public table. The two dtype files, 120 additional comparisons,
  652 Rust unit tests and Clippy also passed.
* **SIMD vectors and memory operations.** The [first x86-64 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52718982829)
  matched the NumPy wheel's three target modules and vector layouts. All
  36 module tests and the 600 selected memory, construction, lookup and
  permutation tests passed. Clippy passed. The implementation uses native
  SSE2, AVX2, AVX-512 and NEON addition and subtraction. The [Apple Silicon run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52719464786)
  passed 35 module tests and 200 selected tests. The wheel only has one
  target on that host, so the upstream cross-target test skips on both.
* **Full SIMD interface.** Each enabled module exports the 807 NumPy 2.5.3
  intrinsics. The [Linux check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52722133100)
  and the [Apple Silicon check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52721348635)
  ran both upstream files without selection. All 2,148 Linux cases passed
  on both builds. On Apple Silicon both passed 739 and skipped the same
  one. The Linux check also matched 15,246 direct calls including return
  values, vector bits, stored lanes and floating-point status flags.
  The first Apple Silicon run found eight direct-call differences in
  fused arithmetic and conversion. Keep the NEON operations for distinct
  widths and signs separate. Executing an unused arithmetic operation can
  still set an exception flag. The [repeat on Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52723184037)
  matched 5,082 calls, all 740 upstream outcomes, NaN signs and reduction
  order after the fixes. Clippy also passed.
  Repeat the direct comparisons with
  [tests/differential/simd.py](tests/differential/simd.py). The script records
  all 807 operations in each of six input sets per target. It checks lane
  bits and flags, including signed zeros, NaNs and infinities. NumPy leaves
  some unused NEON divisor parameters uninitialized. Compare only the
  defined parameters and the full division results.
* **Pass requirements.** The [136 comparison tool tests](https://github.com/notaustindaniels/rustynumpy/actions/runs/52721045417)
  passed, including ten new checks for missing, skipped and failed SIMD
  cases. New reports include the target widths. No test group is exempt
  from the comparison. CI also runs the intrinsic comparison against
  the installed wheel. The optional full run of the build named `numpy`
  now checks both the live and the stored pass lists.
* The [Windows trial](https://github.com/notaustindaniels/rustynumpy/actions/runs/52723626371)
  matched 1,444 upstream passes and 10,164 direct calls with the two
  targets provided by the wheel. Separate tests found two NaN sign
  differences and two warnings in C integer parsing. In the [Linux
  benchmark job](https://github.com/notaustindaniels/rustynumpy/actions/runs/52724298247)
  all timings completed. A later step with additional inputs found two
  NaN sign differences in the optimized build.
* **NaN signs and payloads.** The [optimized Linux comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52726421343)
  passed all 2,148 upstream tests on x86-64 and matched all 15,741
  direct comparisons, then ten further input sets of the same size.
  The check now compares the bits of scalar returns too. Different NaN
  payloads reveal the actual order of the operands in a reduction or
  multiply-add. The [Apple Silicon memory check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52725336307)
  also exercised conversion and write-back callbacks that clear a
  sequence. The recording command can use `--package rustynumpy`
  for the side-by-side build.
* **Independent checks.** CI reruns `test_deep_subarray_dtype_dealloc`
  with unhandled thread exceptions treated as errors. Other systems
  compares the installed wheels' intrinsics and, with `previous_port`,
  requires all passes from the live NumPy wheel. The [workflow check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52728632060)
  passed 136 tool tests, ran the reference thread test and captured
  15,945 reference calls including signaling NaNs.
* The [optimized Windows trial](https://github.com/notaustindaniels/rustynumpy/actions/runs/52727038264)
  matched all upstream tests and 11 sets of 10,409 direct comparisons.
  The earlier Clippy warnings and sign differences were gone. A separate
  signaling NaN probe found eight differences in the 64-bit result of
  `reduce_minp` and `reduce_maxp` when every lane was a signaling NaN.
  The [Linux Arm trial](https://github.com/notaustindaniels/rustynumpy/actions/runs/52728264417)
  matched all 740 upstream outcomes, 11 sets of 5,191 calls and all
  1,752 signaling NaN checks. Clippy flagged three conversions of
  `c_char` to `u8` because the two types are identical on Linux Arm.
* **C type portability.** Interpret ufunc type codes and byte order
  as bytes on both signed and unsigned `char` platforms. The integer
  parsers share a checked conversion for 32-bit and 64-bit C `long`.
  The [Linux Arm check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52729394118)
  passed Clippy, the layout probes with both allocators and comparisons
  of all 259 array and 43 ufunc function slots. Both dtype runs passed
  4,186, skipped four and had three expected failures. The temporary
  JUnit checker failed because the external wheel lacked file names
  in class IDs. Give each package its own pytest root and compare again.
  See [the storage notes](docs/ARCHITECTURE.md#elements-that-own-something)
  before moving packed strings between arrays.
* **Signaling NaNs.** The [Windows rerun](https://github.com/notaustindaniels/rustynumpy/actions/runs/52730020093)
  matched all 4,193 dtype outcomes, 1,444 SIMD passes, 115,995 direct
  calls and 3,504 signaling NaN checks. Preserve the raw first lane
  in x86 number-preferring reductions when all lanes are NaNs.
  The [Apple Silicon run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52728717385)
  matched all 740 SIMD outcomes, 57,849 direct calls and 1,752 signaling
  NaN checks. A [Linux x86-64 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52731033114)
  found 32 differences on four rounding operations. Some scalar
  implementations return signaling NaNs unchanged. Vector rounding
  quiets them and sets the invalid flag. The [repeat with AVX-512](https://github.com/notaustindaniels/rustynumpy/actions/runs/52731908172)
  matched 4,193 dtype outcomes, 2,148 SIMD passes, 175,659 direct
  calls and 5,256 signaling NaN checks. Clippy, both layout probes
  and all 302 C function slots passed.
* The [Linux Arm rerun](https://github.com/notaustindaniels/rustynumpy/actions/runs/52732518711)
  matched all 4,193 dtype outcomes by ID, 740 SIMD outcomes, 57,937
  direct calls and 1,752 signaling NaN checks. Clippy, both C layout
  probes and all 302 function slots passed.
* **Reading a comparison.** The per-file Markdown report gives the SIMD
  width for each build. A missing target, a disabled target and a report
  predating this measurement are distinct. [All 138 comparison tool tests](https://github.com/notaustindaniels/rustynumpy/actions/runs/52732711004)
  passed. Regenerate the report with the current tool.
* Next, finish the Apple Silicon rerun and regenerate the full-suite
  results. The full-suite and downstream numbers below describe earlier
  code.

## What is done

| | |
| --- | --- |
| `crates/rnp-*` | numeric kernels without arrays: mathematics, sorting, FFT, linear algebra, random numbers, numbers as text, dates, text |
| `crates/rustynumpy-core` | the array engine. It knows nothing of Python |
| `crates/rustynumpy-python`, `python/` | the extension that replaces NumPy's compiled modules, and NumPy's Python files |
| `crates/rustynumpy` | the safe library for Rust |
| `tools`, `tests` | NumPy's test suite, comparisons with the real NumPy, speed, programs that try to crash the extension |

**Clean installations.** At [`bdbbbbee`](https://github.com/notaustindaniels/rustynumpy/tree/bdbbbbee)
the port installed as `numpy` ran the original PyPI wheels of
SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2. The [standard](https://github.com/notaustindaniels/rustynumpy/actions/runs/52515322415)
and [extended](https://github.com/notaustindaniels/rustynumpy/actions/runs/52523428945)
comparisons matched **all 2,100,727 outcomes** on Apple Silicon,
Linux x86-64 and Linux Arm64 with CPython 3.13.18. The [check of
the original reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52532736525)
found 1,937,338 ordinary passes and 217 unexpected passes on each
build. The three standard and 39 extended failures also happened
on NumPy 2.5.3. A SciPy test ID differed by one binary64 step on
x86-64. Both builds passed it in both profiles. See [the tables](docs/DOWNSTREAM.md#measured-compatibility).

**Earlier variability.** The only change in these installations
from `ec40a8e` was the native macOS matplotlib `show` signal test.
It now matched NumPy's XPASS. The [plain pytest runs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52513249043)
on that earlier build saw this outcome change between two NumPy
copies. In a [separate diagnostic](https://github.com/notaustindaniels/rustynumpy/actions/runs/52498142780)
all ten timeout samples showed the main thread in matplotlib and
AppKit. Keep the original failures and test markers. Do not infer
that any change to the port fixed that timing issue.

**Separate tests on Apple Silicon.** Two [comparisons by collection
mode](docs/DOWNSTREAM.md#component-and-whole-package-checks) failed.
The native macOS matplotlib `show` test timed out with NumPy and
passed with the port. With optional dependencies the port lost a
SciPy XPASS on a seven-tap filter applied to five columns. [The
original traces](https://github.com/notaustindaniels/rustynumpy/actions/runs/52558788501)
show the same boundary issue as before. No ordinary pass was lost.
Do not change signal timing, supply values outside an array or
discard either result.

The [audit of all thirteen workflows](https://github.com/notaustindaniels/rustynumpy/actions/runs/52594494467)
verified the same code at `bdbbbbee` and `dff30919`. All outcomes
matched in both Linux collections. Of the 2,100,718 component
and whole-package outcomes across the three hosts, 2,100,716
matched. The two Apple Silicon comparisons and the strict replay
remain failures in their original reports.

**SciPy without the recorder.** On one [hosted Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52594453323)
the full `pytest --pyargs scipy` run agreed on all 96,456 outcomes
with two independent NumPy installations. With importlib collection
the port lost two unexpected passes, the integer and floating-point
cases of the same oversized filter. The [check of the original XML](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608518123)
recovered three incomplete console labels. All six sessions matched
on ordinary passes. See [the full comparison](docs/DOWNSTREAM.md#full-scipy-sessions-without-the-recorder).

**Python 3.12.** The [audit of nine clean installations](https://github.com/notaustindaniels/rustynumpy/actions/runs/52685620590)
found 1,001,314 matching outcomes out of 1,001,315. All 897,456
ordinary passes and all 666,834 Linux outcomes matched. The native
macOS `show` signal check timed out on the port, losing one XPASS.

**Python 3.14.** In [nine clean installations](docs/DOWNSTREAM.md#other-cpython-versions)
the port retained all 897,516 ordinary passes. The [original reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52646003757)
show two changes on Apple Silicon. SciPy lost the oversized filter
XPASS. Matplotlib gained the native signal XPASS. All 666,834 Linux
outcomes matched.

**Linux graphics.** The [X11 comparisons](docs/DOWNSTREAM.md#linux-graphics-with-an-x-display)
matched all 20,970 matplotlib outcomes on x86-64 and Arm64. Both
builds passed the four PyQt6 signal checks per host. Both also had
22 failures per host involving WebAgg and missing test fixtures.

**Native headers.** On Windows the C runtime uses a four-byte
`off_t`. The public header used to advertise eight. The [generator](tools/vendor_numpy.py)
now selects the correct width and writes identical API headers
and Cython declarations across hosts. The [C and C++ comparisons](docs/DOWNSTREAM.md#the-public-headers-on-different-targets)
matched all 17 sizes, 68 offsets and configuration values on four
platforms. NumPy's Windows wheel uses different line endings in
one Cython file. Keep the original file comparison. The separate
Cython clients agreed on the declarations and on 190 results.
The package job builds a C and a C++ caller against each wheel.

**C constructors and resize.** The [new C caller](tests/capi/constructors.c)
found 245 differences from NumPy in 528 cases, mostly in
`PyArray_New`. Type numbers and letters now use the same lookup.
The adapter handles unsized dtypes, descriptor ownership and
missing inputs like the wheel in all [528 checks on Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52505519290).
Both header sets and both Python allocators passed. CI runs
[the constructor and resize probes](docs/DOWNSTREAM.md#checking-c-array-constructors)
alongside the original layout and function-table checks.

The C adapter for `PyArray_Resize` now borrows the input while
counting references. The [controlled comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52505549621)
agreed on all 24 cases in five Python and platform combinations.
The [Python 3.14 layout probe](docs/DOWNSTREAM.md#checking-the-number-of-array-owners)
still stops on the NumPy wheel at `grow.resize(5)`. Both runtimes
raise the same error there. The [earlier consumer check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52506098272)
covered all nine environments, including all six import orders,
but could not finish the layout or read counts on 3.14.
The [independent constructor check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52506686143)
verified the exact compiled source and 942 table reads per build.

**Apple Silicon.** The [previous platform check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466251660/job/162326740406)
at `e762be9` passed the NumPy comparison but failed the standalone
Rust test `ma_fuzz::case_58`. The [installed wheel](https://github.com/notaustindaniels/rustynumpy/actions/runs/52480050560)
keeps the infinity where the portable BLAS calculation gives a NaN.
The Python module now selects the wheel's complex reduction order at
startup. The standalone library keeps its original order. The [same-host
check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52480354656)
covered both paths, all 54,000 nonfinite product configurations and
SciPy's unmodified ARPACK file. No tests or reference values changed.

The [native check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482872008)
verified the exact source files. All 690 original ARPACK tests passed
in three environments. Across 65,536 explicit seeds the same eight
residual checks missed their tolerance on both builds. The C random
comparison verified 940,848 output and generator state records.

**CI and NumPy's own tests.** [CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52512918132)
passed at `bdbbbbee`. On Linux x86-64 the build named `numpy`
passed 49,323 of 51,478 ordinary NumPy passes and both unexpected
passes. Its [per-file report](docs/COMPATIBILITY.md) includes all
971 f2py passes. On a different CPU the side-by-side build passed
49,320 of 51,475 ordinary passes, plus both unexpected passes.
NumPy, the earlier port and this port all skipped the same three
CPU feature tests on that runner because it had no unavailable
features. No test was removed.

The [initial documentation check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52485141972)
caught the three-count difference. A [test-by-test comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52485458171)
and [regeneration of both reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52485666150)
confirmed the cause. The side-by-side build retained all 48,223
passes shared by the earlier port and the wheel on that runner.
It gained 1,099 passes. See [the Linux comparison](#how-to-work-on-it)
for the nine changes where using 16-byte long doubles restored
NumPy's own collection, skips and expected failures.

The [independent CI check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52515480064)
verified 2,778 Rust passes, two existing ignored cases, 126 tool
tests, 670 differential cases and 248 memory programs. The 4,384
object checks retained 217 known differences and found no new ones.
Both builds recorded 942 function table reads covering all 259
array and 43 ufunc functions. Miri, AddressSanitizer and the C,
Cython and Fortran consumers passed. The [source review](https://github.com/notaustindaniels/rustynumpy/actions/runs/52515530036)
regenerated both reports and verified the test and package workflows.
The classifications for both Linux builds were unchanged from `ec40a8e`.

The [other systems job](https://github.com/notaustindaniels/rustynumpy/actions/runs/52532698286)
passed on Apple Silicon, Windows and Arm64 Linux.
The [cross-platform check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52539165975)
kept every pass shared by the previous port and the wheel on all
three runners. The [Windows comparison across hosts](https://github.com/notaustindaniels/rustynumpy/actions/runs/52539664871)
found four CPU selection tests that changed outcome from the
AVX-512 host to the AVX2 host. Three skips became passes and one
pass became a skip. The pre-C-interface build made exactly the
same four changes. NumPy skipped these four tests on both hosts.

**Built packages.** The [package job](https://github.com/notaustindaniels/rustynumpy/actions/runs/52539131923)
built and checked twelve wheels, the Python source archive and ten
Rust packages from `dff30919`. Every wheel loaded both API capsules
from C and C++. The [standalone consumers](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540447627)
also ran C and Cython code on all four platforms and f2py on the
three Unix platforms with CPython 3.13. An [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540842642)
verified the package hashes, installed files and native results.

**Recorded calls.** At `dff30919` all 147 drivers finished for
both implementations on an [AMD EPYC 9V45](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540427678)
with AVX-512. All 855,978 records had outputs. The [strict replay](docs/REPLAY.md#current-replay)
failed on 5,976 ordinary calls and 6,305 kernel rows for the port.
The NumPy 2.5.3 wheel differed on 243 calls and 16 kernel rows.
The [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52542848297)
recomputed both reports. [Comparing all outputs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52542788504)
against the previous Intel run showed no change in the port.
The wheel's 16 changed kernel records were all in LAPACK.

**Rust library.** It has 444 of the 498 public names of NumPy's main module, and all of `fft`, `random`, `strings` and
`emath`. `tools/rust_names.py` lists what is missing. Most of that only makes sense in Python.

**Speed.** At `f7a0e4a` the [545 statements](README.md#speed) of
`tools/benchmark.py` took about the same time overall with both
packages on a Linux AMD EPYC 9V45. The port took 1.4% longer on a
virtual Apple M1. Sorting, searching and random generation were faster
on both. Each host ran three rounds on CPython 3.13 with one BLAS
thread and `--profile release`. The [independent calculation](https://github.com/notaustindaniels/rustynumpy/actions/runs/52726558814)
uses the six raw timing files. The [older Xeon measurements](https://github.com/notaustindaniels/rustynumpy/blob/22966067/README.md#speed)
used different hardware. Keep these timings separate from the tests of
the private SIMD interface, which ordinary array operations do not call.

**Branches.** The C interface was merged from `capi/compatibility`
into `main`. Use `d63aedc` as the pre-C-API baseline. Keep
`capi/verification` separate.
The package workflow now only builds and checks packages. Do not create releases or tags,
upload packages, force-push or delete branches. Keep builds, tests and result processing on
standard GitHub-hosted runners. Do not run workloads on the owner's Mac.

## How to work on it

The examples below are for remote workers. Use Rust 1.101 or newer
and Python 3.12 or newer. For full downstream comparisons start with
[the consumer guide](docs/DOWNSTREAM.md) and CPython 3.13.18.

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
anything there. The compiler cannot check how Python callbacks use shared storage.

`cargo check` does not find everything that a build of the extension does (constants in generic functions), and some
errors only show with `--profile release`. So build both before a change counts as done.

The repository has six workflows on this branch. CI starts with every push to `main` or by hand.
Use the standard public runners. Other systems is manual.

[CI](.github/workflows/ci.yml) runs NumPy's tests with the installed
NumPy 2.5.3 wheel and the side-by-side build on the same x86-64 runner.
The command `python tools/compare_ports.py references build/numpy-tests.json build/reference.json.xz`
checks the union of passes and XPASSes from this wheel and the stored reference.
Every live pass counts, including SIMD. A stored pass that both live
builds skip requires CPU features absent on this host, identical test
lists for the file and the same nonempty reason. When a target is unavailable
NumPy omits its width from the test class name. In this case check the
corresponding skipped ID in both live collections. Only archived reports
from before the target metadata was recorded can still show the old
empty `test_simd.py` collection as an omission.
The [original check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433479784)
reported a missing AVX-512 pass on an AVX2 machine. The wheel and both
ports skipped it there. Check [the original reports on both CPU types](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443512000).
Crashes, timeouts and errors in either live report fail the comparison.

For a manual run, set `reference` to check the build named `numpy` as well.
Set `previous_port` to rebuild the state before the C interface (`d63aedc`).
The latter runs both ports and the wheel on the same host.
Keep both comparisons. The two-way command
`python tools/numpy_tests.py compare --preserve-passes --baseline OLD --outcomes NEW`
strictly reports lost passes. The [Linux comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52512918132)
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
With `reference` selected, the native consumer job records a second
baseline for the `as-numpy` build. It removes NumPy from that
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
Run it by hand. `python tools/check_packages.py` checks versions and dependency pins.

[Downstream comparisons](.github/workflows/downstream.yml) runs each package
on a separate standard Linux x86-64, Linux Arm64 or Apple Silicon runner. It starts
when its workflow file changes on main or on manual dispatch. Its one-day artifacts contain test IDs, reasons
and logs for both runs. Download these before they expire to inspect failures.

[Isolated site-packages comparison](.github/workflows/installed.yml)
installs each runtime in a fresh virtual environment. It uses the
`--installed` mode of the [same tool](tools/downstream_tests.py)
with Python's isolated mode and pytest's package discovery. This
checks the entire installation without a path override or a copy of
the NumPy wheel on the port side. Both downstream workflows accept
`extended` to include extra engines such as PyArrow, Numba and NumExpr.
Keep their outcomes separate from the base installation.

[Recorded calls](.github/workflows/replay.yml) compares the pinned corpus on
Linux x86-64. Its one-day artifact includes each driver log and the new outputs.
See [the replay guide](docs/REPLAY.md).

### C interface checkpoints

The [initial port](https://github.com/notaustindaniels/rustynumpy/blob/a5fc6a7/HANDOFF.md#c-interface-checkpoints)
and [previous checkpoints](https://github.com/notaustindaniels/rustynumpy/blob/e762be9/HANDOFF.md#c-interface-checkpoints)
retain intermediate measurements, failed comparisons and command lines.
The [consumer guide](docs/DOWNSTREAM.md) and [replay guide](docs/REPLAY.md)
explain the results. The notes below cover the implementation details
most likely to affect another change.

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
* The 302 function slots comprise 259 array functions and 43 ufunc
  functions. The [instrumented C probe](tests/capi/slot_reads.py) on the
  owner's M1 read all of them. The 942 reads per build, 15,872 native comparisons
  and the counts of C symbols in the two static libraries (70 and 194)
  agreed. A table read alone cannot prove correct behavior or ownership.
  The consumer CI job also compares both instrumented CSVs on Linux
  and keeps the full counts as `slot-reads`.
* CPython's raw allocator backs PyDataMem and the default data and
  dimension caches. Do not mix the release paths for the public slots,
  custom handlers and external C allocations. Verify with tracemalloc,
  PYTHONMALLOC=debug and both sets of headers. Three threads completed
  3,360 allocation cycles per implementation on each of the default,
  debug and system allocators. No NumPy traces remained.
* At the C interface, a fresh Arrow datetime or timedelta descriptor can
  acquire a unit before or just after allocation. Keep old borrows alive
  and leave the shared defaults generic. At the end of a buffered NpyIter,
  publish a zero inner length even for an exact multiple of the buffer
  size. Otherwise NumExpr can hang after 1,024 elements.
* A ufunc loop capsule carries a PyArrayMethod_Context. Keep its descriptor
  identities and auxiliary data alive. Use the registered flags and
  destructor. Check negative strides with the GIL released. On x87, hash
  the four native fields of a complex long double without its padding.
* For changing integer sort keys keep private ranks on the scalar path.
  Run the full memory suite under the Linux CI limits. Two programs need
  Linux device or sysfs paths and three huge allocations were killed on
  the M1 without the Linux address-space limit. The separate thread
  probes passed there after the private-rank fix. Under AddressSanitizer
  use the actual stack pointer to test recursion.
* On the owner's M1 the grouped run at `fb274c2` matched 300,475
  passes. Work on that machine stopped during the extended run at
  the owner's request. Use the GitHub-hosted Apple Silicon runner
  with managed CPython 3.13.18. The OS and hardware can differ.
* Check both the [clean installations](docs/DOWNSTREAM.md#checking-two-clean-installations)
  and the component runs. Compare wheel hashes and each test ID.
  Keep the original markers and the original test files. pandas
  [collects three extra parameter cases](docs/DOWNSTREAM.md#why-the-pandas-counts-differ)
  when all its modules load together. Package-name discovery changes
  twelve expected failures to XPASS on both builds.
* The [joint check](docs/DOWNSTREAM.md#using-the-packages-together)
  covers all six import orders per build, including a byte comparison
  of a rendered figure, an interpolated Series and 18 valid convolutions.
* Keep [the Mac tests](docs/DOWNSTREAM.md#additional-hosted-mac-comparisons)
  intact. With optional dependencies an isolated `scipy.signal` test
  applies a seven-tap filter to five columns. Its kernel can access a
  column outside the image. Never rely on padding before an array.
  A matplotlib macOS `show` test sends two signals to the same child.
  Fresh installations of the NumPy wheel can disagree with one another.
  Leave signal handling with matplotlib.
* For [SciPy's complex Hermitian case](docs/DOWNSTREAM.md#scipy-hermitian-eigenvectors-on-apple-silicon)
  the first hosted Mac failure was unseeded. For complex inputs SciPy
  drops the generator when calling `eigs` from `eigsh`. Match the small
  Apple complex products by accumulating four real sums. Scale the
  right vector in GEMV by complex one, including for infinities.
  In the [controlled test](https://github.com/notaustindaniels/rustynumpy/actions/runs/52465153194)
  eigenvalues and eigenvectors matched with 2,048 explicit starts.
  In a separate 65,536-seed experiment the same eight residuals missed
  the tolerance on both builds. Never seed the package test to pass it.
* Inspect [the function types](docs/DOWNSTREAM.md#checking-the-function-tables)
  as well as slot counts. On x86-64, LLVM IR differed in an attribute
  on 16 byte returns. GCC and Clang consumers matched all 7,434 calls
  per configuration. The [Apple Silicon check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445237369)
  and Linux Arm check matched all 302 function signatures.
* The [C random archive](docs/DOWNSTREAM.md#building-consumers) uses
  the Apple compiler's expression order on that target. A compiler
  control explained all 738 earlier differences. After the change
  the two C libraries [agreed](https://github.com/notaustindaniels/rustynumpy/actions/runs/52464566354)
  on each of the 313,616 rows per host across two streams, including
  callback state. Preserve the portable Rust generator's uniform stream.
* Use a Linux x86-64 CPU with AVX-512 for the whole replay. Two drivers
  require it. Keep the [partial AMD result](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440184634)
  separate from complete runs. [Replay diagnostics](docs/REPLAY.md#investigating-the-byte-differences)
  cover the private zero-column least squares, strided magnitudes,
  complex products, power and NaN handling. Retain the strict reports
  even for documented differences.

## What is next

1. **Keep the Rust C interface compatible with NumPy 2.5.3.** Repeat
   the compiled consumer tests after changes to object layouts, data
   ownership, long doubles or callbacks. Read [the rules for Python
   callbacks](docs/EXTENSION.md#python-code-in-between) before modifying
   the extension.
2. **Compare SciPy, pandas and matplotlib unmodified.** Start with
   [separate clean installations](docs/DOWNSTREAM.md#checking-two-clean-installations)
   using the same PyPI wheels. Keep both [the component results and
   the whole-package runs](docs/DOWNSTREAM.md#component-and-whole-package-checks).
   Investigate any lost pass, including XPASS. Do not force a particular
   signal timing or depend on bytes outside an array. Retain every
   upstream marker and the reports of unsuccessful comparisons.
3. Check the headers, Cython, C random and math libraries, f2py, NumPy's
   own tests and the memory probes after each change. Keep the
   [strict replay](docs/REPLAY.md#current-replay) and its same-host
   wheel control separate from the package tests.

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
  Follow the platform's reduction order for double dot products and small
  complex matrix products when it affects convergence.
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
