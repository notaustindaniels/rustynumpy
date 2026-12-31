# Handoff

State of 31 December 2026. Start here for the current results and the commands to repeat them.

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
packages. On `compat/numpy-2.5.3`, all seven dtype cases and the
2,148 SIMD cases now pass on Linux x86-64. The [36 clean installation comparisons](docs/DOWNSTREAM.md#measured-compatibility)
on CPython 3.12–3.14 retained all **3,732,310 ordinary passes** and
416 of 421 unexpected passes from NumPy 2.5.3. Of 4,103,357 outcomes,
4,103,350 matched, including all 2,732,734 on Linux and every pandas
outcome. The counts include separate runs for each package, host,
interpreter and dependency profile.

All seven changes were on Apple Silicon. The port lost four
unexpected passes in matplotlib’s native `show` signal test and one
in SciPy’s floating-point filter test. It gained two in SciPy’s
integer filter test. [Repeated runs](docs/DOWNSTREAM.md#repeating-the-two-macos-cases)
also found variability with NumPy alone. Keep all seven changes
in the results. The strict package comparisons and the
[strict replay](docs/REPLAY.md#current-replay) still fail, so this
branch remains separate from `main`.

**Previous results.** Before the dtype and SIMD changes, the
[clean installations](docs/DOWNSTREAM.md#clean-installations-before-the-dtype-and-simd-changes)
on Python 3.12 through 3.14 matched all 3,732,310 ordinary passes.
Of 4,103,357 outcomes, 4,103,354 agreed. The counts include
separate runs per interpreter, host and dependency profile.
On Apple Silicon the port lost two unexpected passes and gained
one. See the [earlier results by version](docs/DOWNSTREAM.md#before-the-dtype-and-simd-changes).
The [C interface on `main`](https://github.com/notaustindaniels/rustynumpy/tree/6546bf9896e09870e37c541dca8fb6bea8ada77d)
retains the comparisons and their original outcomes.

## NumPy 2.5.3 parity work

The changes on `compat/numpy-2.5.3` started from `22966067`.
All seven dtype cases and 2,148 SIMD cases pass. The [Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756696478)
and [other platform](https://github.com/notaustindaniels/rustynumpy/actions/runs/52761777342)
comparisons found zero lost NumPy passes. Read [the current results](#what-is-done)
for the remaining differences. The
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
* **Platform conversions.** Interpret ufunc type codes and byte order
  as bytes on both signed and unsigned `char` platforms. The integer
  parsers share a checked conversion for 32-bit and 64-bit C `long`.
  See [the storage notes](docs/ARCHITECTURE.md#elements-that-own-something)
  before moving packed strings between arrays.

### Optimized SIMD comparisons

Each enabled target in `numpy._core._simd` has its own vector type and
807 intrinsic functions. Both upstream test files ran in full on each
wheel and port pair. All outcomes agreed. The single Arm skip is NumPy’s
cross-target test on a host with just one target.

| GitHub runner | Targets | Passes | Skips | Direct calls | Signaling NaN checks |
| --- | --- | ---: | ---: | ---: | ---: |
| [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52731908172) | baseline + x86-64-v3 + x86-64-v4 | 2,148 | 0 | 175,659 | 5,256 |
| [Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52732518711) | baseline | 739 | 1 | 57,937 | 1,752 |
| [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52733065861) | baseline | 739 | 1 | 57,937 | 1,752 |
| [Windows x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52733908755) | baseline + x86-64-v3 | 1,444 | 0 | 116,171 | 3,504 |

The [direct checks](tests/differential/simd.py) compare lane bits, scalar
bits, stores and floating-point exception flags. Each runner used the
standard inputs and ten additional sets. None of the comparisons differed.
The 64-bit divisor on Arm uses only some of the parameter fields. The
wheel leaves the others uninitialized. Check all defined fields and the
entire quotient. See [the SIMD notes](docs/EXTENSION.md#checking-simd-changes)
and [private input limits](docs/DEVIATIONS.md#private-simd-module).

Preserve reduction order and the order of multiply-add operands. Two
NaNs can have different payloads. Executing an unused floating-point
operation can set an exception flag. The Linux and Apple Arm wheels
negate different multiplicands in a fused subtraction. On x86, a
number-preferring reduction of all NaNs returns the first lane.

All 4,193 outcomes in `test_dtype.py` and `test_stringdtype.py` agreed
on each runner, including the strict worker check. On both Linux
hosts there were 4,186 passes, four skips and three expected failures.
On Windows and Apple Silicon there were 4,188 passes, four skips and
one expected failure. Give each package
its own pytest root when comparing JUnit reports. The [first comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52729394118)
used a common root and pytest omitted the external wheel’s module names.
CI reruns the worker check separately. The [memory probe](tests/memory/programs/simd_sequences.py)
exercises callbacks that empty a sequence during conversion or write-back.

CI requires all live and stored NumPy passes, including SIMD. See
[the comparison rules](#how-to-work-on-it). Other systems checks the
installed intrinsics, the worker thread and all live passes by default.
Set `previous_port` for the additional three-way comparison on each host.

The [earlier trials](https://github.com/notaustindaniels/rustynumpy/blob/b41a491/HANDOFF.md#numpy-253-parity-work)
explain the issues found with NaNs and integer conversions. Clippy
passed on all four runners. Both Linux runners and Apple Silicon also
matched all 259 array and 43 ufunc function slots and passed the C
layout checks with both memory allocators. The [138 tool tests](https://github.com/notaustindaniels/rustynumpy/actions/runs/52732711004)
cover the comparison code, including the new SIMD target table.

Both Linux x86-64 builds [retain every NumPy 2.5.3 pass](#what-is-done).
The [strict replay](docs/REPLAY.md#current-replay) still differs from
the recordings.

### Additional checks after the Linux comparison

* At `3b7838a`, the [three-host comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52745201682)
  found six missing CPU tests on Linux Arm64 and nine on Apple Silicon.
  The port's list of dispatchable groups was empty on both systems.
  The [wheel probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52742615963)
  shows that both Arm wheels accept masks for half precision, dot product
  and FHM. Linux also accepts SVE. Both expose just a baseline NEON
  vector module and use baseline loops for all 477 reported signatures.
* In [128,040 additional comparisons](https://github.com/notaustindaniels/rustynumpy/actions/runs/52741764494),
  1,426 flags differed. `any` and `all` must raise invalid for a
  signaling NaN even after a decisive lane. Of [10,140 mask checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52742291127),
  2,370 differed for partial masks in conditional arithmetic. Use the
  same selection as `select` for the divisor and the result.
* The [argument check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52742047128)
  found different parser names for permutations and strided stores.
  Preserve the port's bounds checks and stop on a conversion error.
  [All 2,880 string cases](https://github.com/notaustindaniels/rustynumpy/actions/runs/52741913832)
  agreed, including buffered iteration, mixed lengths and resize.

The [x86-64 candidate](https://github.com/notaustindaniels/rustynumpy/actions/runs/52745728448)
matched all 128,040 arithmetic results and flags, all 10,140 masks and
the argument errors. On [Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52745175700)
the same changes restored the missing CPU tests. A separate warning
count exposed one more difference. NumPy reads the environment when
each of the three compiled modules is first imported. Setting a mask
after importing NumPy can still change `_simd` or `_umath_tests`.
The [wheel checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52746179047)
also show that disabling X86_V3 disables the X86_V4 module.

The [second Arm build](https://github.com/notaustindaniels/rustynumpy/actions/runs/52746322348)
matched all 17 environment probes, including warnings, but changed
15 NaN signs in conditional addition. Use [distinct payloads](https://github.com/notaustindaniels/rustynumpy/actions/runs/52746930104)
to check the precedence of quiet and signaling inputs. The compiler
can exchange the operands of an addition in one build and keep them
in their original order in another.

The [Arm64 Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52747113533),
[Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52747634030)
and [x86-64 Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52748460316)
rechecks compare CPU masks between imports, argument errors, NaN
payloads and flags, partial masks, indexing and the two dtype files.
The NumPy CPU tests now agree on both Arm platforms. All 17 Arm
Linux, 15 macOS and 19 x86-64 Linux environment probes matched,
including the warning counts. The arithmetic, mask, NaN precedence
and vector protocol probes found no differences. Keep the hardware
flags and resolve NaN ties in the instruction's operand order.

### CPU dispatch reporting

`np.lib.introspect.opt_func_info()` now reports the selected Rust loops.
For example, use `np.lib.introspect.opt_func_info("^add$", "^float64$")`.
The [Linux x86-64 check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52749489623)
verified 641 signatures in 67 operations, including the regular
expression filters. The NumPy 2.5.3 wheel reported 477 in 70.
This runner had AVX2. Disabling X86_V3 changed the selected loop
for double addition to the baseline while leaving the compiled
variants in the report. The two Rust selector tests passed.
The [installation check](tools/check_install.py) exercises the public
query, a vector addition and a StringDType copy without importing NumPy.

Both [Arm64 Linux](https://github.com/notaustindaniels/rustynumpy/actions/runs/52750580690)
and [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52751194587)
use baseline NEON. The Rust builds reported 641 and 650 signatures
respectively. Both checks matched all 4,193 dtype outcomes, the 740
SIMD outcomes, 68,915 direct calls per host and all 1,752 signaling
NaN probes per host. In NEON fused operations, use the same order of
multiplicands for the computation and for breaking NaN ties. A fused
subtraction can change a single NaN's sign when the compiler swaps
the inputs.

The [Windows comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52752173024)
verified 650 signatures. It retained all 1,444 SIMD passes and matched
all 4,193 dtype outcomes. All 138,127 direct SIMD calls agreed. The
array engine selected X86_V4 for double-precision `exp` until a
CPU mask disabled that target. The private module in both packages
exposed only X86_V3 and the baseline. The [source audit](https://github.com/notaustindaniels/rustynumpy/actions/runs/52752311525)
found no edits to the generated Python tree or existing test files.

The installed wheels report the same 67 functions. Comparing Linux
(641 signatures) with macOS (650) isolates the changes to `g` and
`G` (long double and its complex counterpart). The 16-byte builds
have six extra matrix and vector signatures. The 8-byte builds have
fifteen other signatures, including `exp` and `sqrt`. On Windows
three `ldexp` signatures use `q` for the 64-bit exponent where macOS
uses `l`. Both platforms report 650 signatures.

[Full NumPy checks](#what-is-done) at `95a7f35` retained all passes
on four platforms. The built packages passed their checks. The
[strict replay](docs/REPLAY.md#current-replay) retained the known
differences. The [Python 3.12 comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799926267)
retained all 897,456 ordinary passes. The [Python 3.14 comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838208874)
retained all 897,516 ordinary passes. After saving the consumer
reports, each matplotlib job ran six original NumPy files in both
installations. The [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52871648323)
matched all 32,522 outcomes across both Python versions.

## What is done

| | |
| --- | --- |
| `crates/rnp-*` | numeric kernels without arrays: mathematics, sorting, FFT, linear algebra, random numbers, numbers as text, dates, text |
| `crates/rustynumpy-core` | the array engine. It knows nothing of Python |
| `crates/rustynumpy-python`, `python/` | the extension that replaces NumPy's compiled modules, and NumPy's Python files |
| `crates/rustynumpy` | the safe library for Rust |
| `tools`, `tests` | NumPy's test suite, comparisons with the real NumPy, speed, programs that try to crash the extension |

**Clean installations.** The [standard CPython 3.13 comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52767927330)
at `4634240` agreed on all 666,834 Linux outcomes. On Apple Silicon
the [audit of the nine jobs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52776494784)
found the same number of unexpected passes, but two test IDs changed
status. The `numpy-int` variant of SciPy’s oversized filter passed only
with the port. Matplotlib’s native `show` case timed out on the port.
All other outcomes matched, including three failures in SciPy.

The [extended CPython 3.13 comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52776475994)
at `851ce34` matched all 732,232 Linux outcomes. Both macOS jobs
with a lost XPASS failed. The [nine reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52787732230)
identified the floating-point variant of the oversized filter and
the same signal timeout. The 39 ordinary failures were shared.
A [rounded parameter](docs/DOWNSTREAM.md#rounding-in-a-test-name)
in one Linux SciPy test name affected neither result.

**Repeatability on one Mac.** The [48 sessions](docs/DOWNSTREAM.md#repeating-the-two-macos-cases)
used two NumPy installations plus `22966067` and `95a7f35`. Each
had three unexpected passes and one 20-second timeout on the native
`show` test. The two NumPy copies disagreed twice on the standard
floating-point SciPy filter. Both Rust revisions passed it four times.
The strict comparison failed. An [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52796245556)
confirmed every outcome. Keep the component and installation results
separate and preserve timeouts and changes in both directions.

**Earlier clean installations.** At [`bdbbbbee`](https://github.com/notaustindaniels/rustynumpy/tree/bdbbbbee)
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

**Python 3.12.** With the SIMD implementation the [nine reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838218179)
matched on 1,001,313 of 1,001,315 outcomes. The two changes on Apple
Silicon were the same as in the standard Python 3.13 comparison.
The port kept all 897,456 ordinary passes. The six original dtype,
SIMD and CPU files agreed on all 16,261 outcomes in three pairs of
isolated environments. See the [per-host results](docs/DOWNSTREAM.md#other-cpython-versions).

**Python 3.14.** The [nine reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52871639705)
agreed on 1,001,314 of 1,001,315 outcomes. The only change was
the [native matplotlib signal case](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838208874/job/163564822507)
on Apple Silicon. The port lost the `show` unexpected pass and kept
the `pause` pass. All SciPy and pandas outcomes matched. The six
NumPy files agreed on all 16,261 outcomes.

**Earlier Python 3.12 runs.** The [audit of nine clean installations](https://github.com/notaustindaniels/rustynumpy/actions/runs/52685620590)
found 1,001,314 matching outcomes out of 1,001,315. All 897,456
ordinary passes and all 666,834 Linux outcomes matched. The native
macOS `show` signal check timed out on the port, losing one XPASS.

**Earlier Python 3.14 runs.** In [nine clean installations](docs/DOWNSTREAM.md#before-the-dtype-and-simd-changes)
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

**CI and NumPy's own tests.** [All seven jobs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52754011772)
passed at `95a7f35`. An [independent comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756696478)
checked 52,034 test IDs in 179 files for each build. Both Linux
x86-64 builds retained every pass from their NumPy 2.5.3 wheel,
including all 971 f2py passes and both unexpected passes.

| Package | CPU targets | Ordinary passes retained | XPASS retained |
| --- | --- | ---: | ---: |
| [`rustynumpy`](docs/COMPATIBILITY.md) | baseline, x86-64-v3, x86-64-v4 | 51,475 of 51,475 | 2 of 2 |
| [`numpy`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52754011772/job/163277825694) | baseline, x86-64-v3, x86-64-v4 | 51,475 of 51,475 | 2 of 2 |

The [comparison with `22966067` and `3b7838a`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756850792)
confirmed 2,155 gains over the [pre-SIMD run](https://github.com/notaustindaniels/rustynumpy/blob/22966067/docs/COMPATIBILITY.md).
Two were in `test_dtype.py`, five in `test_stringdtype.py`, 2,112 in
`test_simd.py` and 36 in `test_simd_module.py`. The [earlier runner](https://github.com/notaustindaniels/rustynumpy/actions/runs/52738200708)
had 51,478 ordinary wheel passes. Both new runners also support
AVX512_SPR. NumPy and the port now skip three tests that require
at least one unavailable feature. The IDs and reasons agree.

On both machines, the only change from the wheel's outcome was
`linalg/tests/test_linalg.py::test_xerbla_override`. NumPy reported
`Numpy xerbla not linked in.` and skipped. The port raised the
expected `ValueError` for an invalid DORGQR parameter and passed.
Keep the upstream test unchanged.

There were 2,784 Rust passes, two existing ignored cases, 138 tool
tests, 670 differential cases and 251 memory programs. The 4,384
object checks retained 217 known differences and found no new ones.
Miri, AddressSanitizer and the C, Cython and Fortran consumers passed.
All 48,223 cases that passed on both `d63aedc` and the wheel also
passed here. See [the three-way check](#how-to-work-on-it) for the nine
older passes that changed to match NumPy.

**Other systems.** The [five jobs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756681853)
passed at the same revision. The [independent comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52761777342)
checked every test ID across all 179 files on each host. It also
confirmed that both SIMD and both dtype files matched exactly,
including skips and expected failures. The other two jobs built and
imported the package on CPython 3.12 and 3.14.

| CPython 3.13 host | Ordinary passes retained | XPASS retained | Other outcomes that passed here |
| --- | ---: | ---: | --- |
| Linux Arm64 | 48,526 of 48,526 | 1,536 of 1,536 | 1 skip |
| Apple Silicon | 49,172 of 49,172 | 2 of 2 | 2 skips, 12 XFAIL |
| Windows x86-64 | 49,752 of 49,752 | 2 of 2 | 4 skips, 1 failure |

NumPy skipped `test_xerbla_override` on both Arm hosts. Its macOS
BLAS also skipped `test_dot_errstate[float64]`. Twelve `divmod`,
`fmod` and remainder cases marked as expected failures for the
invalid warning passed here. On Windows the Rust engine has more
optional CPU targets. Four more CPU selection tests ran and passed.
NumPy failed `test_exp2` because the expected `FloatingPointError`
was absent. The port raised it. Keep these differences visible.

**Built packages.** All [15 package jobs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52761762569)
passed at `31d0a43`, with the same code as `95a7f35`. GitHub built
twelve wheels, the Python source archive and ten Rust crates.
Every wheel loaded both API capsules from C and C++. The [installed
checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52763741140)
verified all 23 checksums and compared 132,150 direct SIMD calls
and their floating-point flags. All agreed.

On Python 3.12, 3.13 and 3.14, six upstream files per wheel exercised
dtypes, SIMD, CPU features and dispatch. The port retained all 65,580
passes out of 65,748 cases, including all 15,210 SIMD passes. Ten
Windows CPU checks skipped by NumPy passed on the port. All other
outcomes matched. See the [comparison
of the original logs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764664454)
and the [setup for side-by-side tests](#how-to-work-on-it).

The [earlier consumers](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540447627)
at `dff30919` ran C and Cython on all four platforms and f2py on the
three Unix platforms with CPython 3.13. An [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540842642)
verified the package hashes, installed files and native results.

**Recorded calls.** All 147 drivers ran on the port and on the
NumPy 2.5.3 wheel [on one Intel Xeon 6975P-C](https://github.com/notaustindaniels/rustynumpy/actions/runs/52796226312).
The [strict replay](docs/REPLAY.md#current-replay) found differences
in 5,976 ordinary calls and 6,305 kernel results on the port. On this
CPU NumPy differed from the recordings in 243 ordinary calls. Keep
the byte-level checks separate from the NumPy pass counts.
The [comparison of all 310 files](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799317405)
found 12,038 differences against the live wheel and 12,281 against
the 855,978 recordings. All paired port results at `7099575` matched
the earlier SIMD build at `3b7838a`. Relative to the port before the
dtype changes, the only difference was the [size of buffered iterator
state](https://github.com/notaustindaniels/rustynumpy/actions/runs/52741380627)
in 615 debug transcripts. It grew from 528 to 560 bytes. Keep the actual
sizes in the comparison.

**Rust library.** It has 444 of the 498 public names of NumPy's main module, and all of `fft`, `random`, `strings` and
`emath`. `tools/rust_names.py` lists what is missing. Most of that only makes sense in Python.

**Speed.** The [installed wheels](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764568964)
ran [545 statements](README.md#speed) three times on each host.
The [independent calculation](https://github.com/notaustindaniels/rustynumpy/actions/runs/52767944871)
verified all 6,540 timing pairs. Overall speed relative to NumPy 2.5.3
was 1.004× on a Linux Xeon 8573C, 0.960× on Linux Arm Neoverse N2,
0.991× on a virtual Apple M1 and 1.115× on a Windows AMD EPYC 9V74.
Each used CPython 3.13 and one BLAS thread. The port won 242, 166,
216 and 264 of 545 statements, respectively. For the stable sort
and tangent examples, both builds used byte-identical inputs.
The stable sorts matched on all four hosts. Only the Xeon gave
different tangent results, up to two units in the last place.

An [earlier source build](https://github.com/notaustindaniels/rustynumpy/actions/runs/52726558814)
at `f7a0e4a` ran at 1.002× on a Linux AMD EPYC 9V45 and took 1.4%
longer on a virtual Apple M1. Keep these results separate from the
[older Xeon measurements](https://github.com/notaustindaniels/rustynumpy/blob/22966067/README.md#speed).
The private SIMD interface and the array kernels have different
purposes. The timing results do not measure the cost of calling
the private intrinsics from Python.

**Branches.** The C interface was merged from `capi/compatibility`
into `main`. Use `d63aedc` as the pre-C-API baseline. Continue the
dtype and SIMD work on `compat/numpy-2.5.3`, based on `22966067`.
Keep `capi/verification` separate for diagnostics.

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
strictly reports lost passes. The [Linux comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52754011772/job/163277825797)
found 3,254 gains over the pre-C-API port and nine old passes that
changed to match the NumPy wheel. The earlier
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

For side-by-side tests, [the test worker](tools/test_worker.py)
uses [numpy_alias](tools/numpy_alias.py) before importing pytest.
This lets Hypothesis create dtypes with the package under test.
A [plain pytest run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52762902952)
on all twelve wheels mixed NumPy dtypes into `rustynumpy.result_type`
in both Hypothesis cases of `TestDTypeMakeCanonical`. Each raised
`TypeError`. The [separate check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52763741140)
reproduced this in both directions with boolean and structured
dtypes. Use separate environments for the build named `numpy` and
the NumPy wheel when testing installed consumers.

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
