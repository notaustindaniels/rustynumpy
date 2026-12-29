# Handoff

State of 29 December 2026. Start here for the current results and the commands to repeat them.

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

**Apple Silicon verification.** The [complete product checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52465153194)
cover small complex matrix and vector products, including nonfinite
inputs and warnings. The earlier [failed check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52463766841)
showed that GEMV scales the vector by complex one even when one
component is infinite. Keep the floating-point status from before
the product. See [the ARPACK results](docs/DOWNSTREAM.md#scipy-hermitian-eigenvectors-on-apple-silicon)
for the experimental starts. The original package tests remain
unchanged. Verify this revision with both downstream workflows,
the native builds, CI, the package checks and the recorded calls.
Use standard hosted runners only.
The solver matched both NumPy installations on all 690 ARPACK
tests and all 2,048 explicit starts. Of 65,536 seeded `eigs` calls,
the same eight missed the residual bound on both builds. In 2,048
extra unseeded calls per installation, the original test failed once
on one NumPy installation, once on the port and never on the other
NumPy installation.

**C random archive.** The [native checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52464566354)
now match all 70 functions including the 738 earlier differences on
Apple Silicon. The 34,952 original and 278,664 additional rows per
platform include caller-owned state. They use the [same C caller
on both libraries](docs/DOWNSTREAM.md#building-consumers). Preserve
the Rust generator's portable uniform stream and the platform
rounding of the separate archive. The earlier measurements below
use the code before both Apple Silicon changes.

**Previous build.** [`83823cb`](https://github.com/notaustindaniels/rustynumpy/tree/83823cb)
includes the complex product, magnitude and private least-squares fixes,
the power replay adapter and the macOS quiet NaN correction.
Track its [direct installations](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440188185),
[Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440202096),
[Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440205387)
and [hosted Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440209086)
comparisons separately from the measurements below. Also check
[CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440181394),
[other systems](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440212624),
[packages](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440216507)
and [replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440184634).
Keep the local M1 free of work.

[CI](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443625584)
and the other systems comparison passed. Both Linux hosts matched
all standard direct installation outcomes, including 597,678 passes.
Keep the [optional engines](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443732979)
separate. The [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52448253520)
also checked all 855,978 records in the complete AVX-512 replay.
The [Apple Silicon calling convention check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445237369)
agreed on all 302 function types.

For the earlier `b445752` implementation the [installed comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52434669913)
preserved all 897,462 ordinary passes and lost one of 103 XPASSes,
the native matplotlib `show` signal case. The grouped comparisons
agreed. The [audit](https://github.com/notaustindaniels/rustynumpy/actions/runs/52449904104)
preserves both results. The [complete matplotlib control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52450006102)
runs the full suite in three separate installs on a hosted Mac,
rotating two NumPy wheels and the current port through each position.

**Current Mac finding.** [All 15,907 SciPy signal outcomes](https://github.com/notaustindaniels/rustynumpy/actions/runs/52451933193)
matched across two NumPy installs and the current port in all three
orders with standard dependencies. The extended isolated component
lost one XPASS in every order. The [oversized filter](docs/DOWNSTREAM.md#additional-hosted-mac-comparisons)
can access data outside the image. Keep this comparison red and the
upstream test unchanged. The [native conversions and in-bounds controls](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440209086/job/162221143452)
passed. The [strided magnitude and least-squares probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52439461921)
also passed on Apple Silicon, Linux Arm64 and Linux x86-64.

The [standard clean installs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52437224482)
on `0572c3d` matched 897,564 passes. In this pair the matplotlib
native signal case was XFAIL for both implementations. All three
[extended package sessions](https://github.com/notaustindaniels/rustynumpy/actions/runs/52437881181)
also agreed on a hosted Mac with the same Rust code.

**New results on `83823cb`.** The three standard grouped runs above
matched, including both pandas discovery modes. All [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440216507)
passed. The [Apple random control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445813993)
reproduced all 34,952 wheel outputs with multiply-add contraction on
and all 34,952 port outputs with it off. In the [complete matplotlib
control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52450006102),
two fresh NumPy installs disagreed in two of three rounds on the
same `show` signal case. The port had XPASS three times.

In the [extended hosted Mac run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52442808786)
matplotlib lost the signal XPASS. SciPy lost one ordinary pass in
`test_hermitian_modes[D2-F-LM-asarray-None]`. Check [the starting
vector comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52460411849)
and [complex product order](https://github.com/notaustindaniels/rustynumpy/actions/runs/52460670862).
For complex matrices `eigsh` calls `eigs` without passing the test's
generator. Keep the original unseeded outcome. Never set the seed in
a test to improve the comparison.

**Compiled wheels.** With the Rust implementation at `fb274c2` installed as
`numpy`, unmodified SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2 matched
the NumPy 2.5.3 wheel on this M1 (300,475 passes), Linux x86-64 (298,830)
and Linux Arm64 (298,818). Each worker could see only one NumPy. Every
outcome matched, including XPASS. The [results](docs/DOWNSTREAM.md#measured-compatibility)
include additional engines and two differences on hosted macOS. The
[build instructions](docs/DOWNSTREAM.md#try-the-three-packages-without-a-numpy-wheel)
also work in a clean environment without any NumPy wheel. Other compiled
callers may still encounter [limitations](docs/DEVIATIONS.md).

**Python package.** In [the compiler-enabled comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227940657)
on Linux x86-64, 49,323 of 51,478 ordinary NumPy passes also pass here (95.81 %).
Both unexpected passes were preserved as well, giving 49,325 of 51,480
when counting them as in the downstream runs.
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
The [package checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227978130)
passed for the source distribution, all twelve native wheels and ten crates
on `fb274c2`.

**Branches.** C interface work started from `main` at `d63aedc` on `capi/compatibility`.
The package workflow now only builds and checks packages. Do not create releases or tags,
upload packages, force-push or delete branches. Keep builds, tests and result processing on
standard GitHub-hosted runners. Do not run workloads on the owner's Mac.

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

GitHub has six workflows. CI starts with every push to `main` or by hand.
Use the standard public runners. Other systems is manual.

[CI](.github/workflows/ci.yml) runs NumPy's tests with the installed
NumPy 2.5.3 wheel and the side-by-side build on the same x86-64 runner.
The command `python tools/compare_ports.py references build/numpy-tests.json build/reference.json.xz`
checks the union of passes and XPASSes from this wheel and the stored reference.
It keeps the existing [documented omissions](docs/DEVIATIONS.md) visible.
A stored pass that both live builds skip requires CPU features absent on
this host, identical test lists for the file and the same nonempty reason.
The [original check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433479784)
reported a missing AVX-512 pass on an AVX2 machine. The wheel and both
ports skipped it there. Check [the original reports on both CPU types](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443512000).
Crashes, timeouts and errors in either live report fail the comparison.

For a manual run, set `reference` to check the build named `numpy` as well.
Set `previous_port` to rebuild the state before the C interface (`d63aedc`).
The latter runs both ports and the wheel on the same host.
Keep both comparisons. The two-way command
`python tools/numpy_tests.py compare --preserve-passes --baseline OLD --outcomes NEW`
strictly reports lost passes. The [Linux comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227940657)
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
Run it by hand. `python tools/check_packages.py` checks versions and dependency pins locally.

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

The [implementation log](https://github.com/notaustindaniels/rustynumpy/blob/a5fc6a7/HANDOFF.md#c-interface-checkpoints)
has intermediate measurements and failed approaches. The results above
are for the same Rust code as the grouped and single-session comparisons
below. The corrections from `b445752` to `0572c3d` are recorded separately.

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
  functions. The [instrumented C probe](tests/capi/slot_reads.py) on this
  M1 read all of them. The 942 reads per build, 15,872 native comparisons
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
  this Mac without the Linux address-space limit. The separate thread
  probes passed here after the private-rank fix. Under AddressSanitizer
  use the actual stack pointer to test recursion.
* The [old CPU comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52216603575)
  against recorded AVX-512 results flags a feature test on some AVX2-only
  hosts. The previous port, new port and wheel skip it there for the same
  reason. Keep the stored baseline and the checks on AVX-512 hardware.
* The [strict replay](docs/REPLAY.md#measured-replay) on AVX-512 at
  `b3b5e9d` completed all 147 drivers twice. The port differed on
  12,281 of 855,978 recordings, down from 12,398. The wheel differed
  on 243. Keep both strict failures visible. In the [latest comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52444860212)
  only two private power digests changed from `0572c3d`.
* Retain all [hosted Mac outcomes](docs/DOWNSTREAM.md#additional-hosted-mac-comparisons).
  A SciPy filter longer than the image width can read beyond the image.
  Its XPASS was lost in all four isolated component comparisons with extra
  dependencies. It passed under both implementations in complete
  package sessions. A matplotlib signal test produced both XPASS and XFAIL
  on each implementation. Do not add padding, change signal handlers,
  drop a component or accept a later pass in place of a lost one.
* The runner checks both Python import paths, installed wheel hashes
  and the component targets. The M1 wheels contained 340 SciPy, 981
  pandas and 101 matplotlib files matching pytest's default module
  patterns. Each was covered once in grouped and single-session mode.
  Keep the pandas script directory in position zero, since a fixture
  can remove that entry. Check the SciPy data cache in both workers.
  Missing data on both sides still fails the comparison.

* Read the wheel's CSV RECORD directly. On CPython 3.13 the
  Distribution.files property can omit a file missing from disk, so
  counting its entries alone can miss an entire test module. Reject a
  missing file and check the selection against both default pytest
  patterns before the workers start. All 30 comparison tool tests
  passed locally, including a missing test with a comma in its filename.
  The wheel digests matched the earlier end-to-end installation.
* The [joint check](docs/DOWNSTREAM.md#using-the-packages-together)
  exercises all six import orders per build. Compare the bytes of
  an interpolated pandas Series, its SciPy transform and a rendered
  matplotlib figure. Also check the seven-tap kernel on in-bounds
  inputs of all six dtypes against independent Python sums. Keep
  the original oversized upstream test in the package runs.
* The completed M1 standard run still stands. The additional M1 run with
  optional dependencies was stopped at the owner's request. Do not count
  the interrupted results. Use the managed Python option on a hosted
  Apple Silicon runner to match CPython 3.13.18. Record the actual OS and
  architecture separately. The joint import-order check now uses the same
  isolated wheel and port trees as the upstream suites on each platform.
* A [whole matplotlib session](https://github.com/notaustindaniels/rustynumpy/actions/runs/52421147801/job/162157157815)
  on a hosted Mac also lost the native signal XPASS. Process grouping
  does not reliably reproduce or prevent this. Keep earlier pairs and
  the additional NumPy-only control separate from the compatibility runs.
* The [evidence check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52423710440)
  verified the original hosted comparisons, source hashes, NumPy
  baselines and both complete replay outputs. The branch `capi/verification`
  handles retrospective analysis on GitHub only. The report generator
  reproduced the checked-in NumPy table byte for byte. Keep the nightly
  toolchain argument quoted and set the certificate path before exporting
  it so lookup failures reach the CI shell.
* Run pandas in both modes. Collecting all its modules together
  additionally registers three dtype names for a parametrized DataFrame
  test. All three passed in both implementations on hosted Apple Silicon
  and both Linux architectures. The full grouped workflow also runs this
  second session and keeps a separate `session-pandas` artifact. These
  numbers are [per run](docs/DOWNSTREAM.md#measured-compatibility).
* The consumer CI job also exercises the direct installation in
  [the guide](docs/DOWNSTREAM.md#try-the-three-packages-without-a-numpy-wheel).
  It installs the port before pip resolves the three consumers. Check
  the development commands and run each import order with isolated
  Python (`-I`) as well as with the two package trees.
* Use the ordinary PyPI wheels of SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2
  with the same interpreter and dependencies for both runs. These were the current
  compatible versions when work started. Supply missing test assets from the matching
  source archives. The package code and tests must stay unchanged.

* The [complex product probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52432676746)
  reproduced bad NaNs and missing invalid-operation warnings from the
  replay. A cached ufunc call with one in-place element bypassed the
  iterator and could take a fused vector loop. Negative output strides
  also exposed discrepancies. Check both cached and uncached calls,
  zero strides, reversed views and masks on x86-64 and Arm64.
  After [the fix](https://github.com/notaustindaniels/rustynumpy/tree/b445752),
  [all 3,812 cases per dispatch level](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433429294)
  matched the wheel in both bytes and warnings on Linux Arm64 and
  on x86-64 at baseline, v3 and v4. All six Rust tests of this path
  passed on both architectures. The M1 measurements at `fb274c2`
  predate this correction. Keep the owner's Mac free of workloads.
* The [extended evidence check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433615302)
  rechecked 42 hosted runs of the earlier implementation. The original
  matplotlib file produced eight XFAILs with the 3.13.17 wheel-only
  environment and eight XPASSes with the 3.13.18 one. The grouped
  managed Mac runs gained that XPASS on the port. The extended run lost
  a SciPy XPASS. Retain the [individual outcomes](docs/DOWNSTREAM.md#additional-hosted-mac-comparisons)
  and compare the full installed wheels on fresh standard runners.

* The replay also reached the private `_umath_linalg.lstsq` directly with
  no right-hand sides. The [wheel comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52434893205)
  found 72 differences in that private call on each Linux host. All 432
  public least-squares cases matched on each. Keep the private failure
  path for nonzero matrices separate from the public Python wrapper
  and from the general Rust solver. The wrapper supplies a spare column.
  The [Arm64 retest](https://github.com/notaustindaniels/rustynumpy/actions/runs/52435528687/job/162205524961)
  agreed for all 864 public and private least-squares calls. Its remaining
  144 discrepancies were signaling NaN payloads in complex magnitudes.

* The [second complete replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433482951)
  on `b445752` corrected 107 ordinary calls. An [independent comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52435632707)
  found no new ordinary differences. On Arm64, check the [payloads of
  signaling and quiet NaNs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52435325512)
  when computing complex magnitudes. Infinity takes precedence in the
  vector loop. Keep each architecture's convention.

* The [Arm64 probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52436129530/job/162207548697)
  now matched all 1,008 calls and all strided magnitude matrices. The
  [x86-64 probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52436129530/job/162207548229)
  agreed for v3 but exposed a payload difference at the baseline level.
  On x86 keep the normalized imaginary component for unordered comparisons.
  Recheck both floating types, signs, masks, views and tails at each level.

* On `0572c3d` the [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52436796677/job/162209785891)
  and [Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52436796677/job/162209785453)
  probes agreed in all 1,008 cases per host. Each included 432 public
  and 432 private least-squares calls, and 144 strided magnitude checks.
  All 1,764 additional magnitude elements per configuration matched in
  bytes and warnings at baseline, v3, v4 and on Arm64. See [numerical
  checks](docs/REPLAY.md#additional-numerical-checks) for the high
  precision analysis of condition numbers and the exceptional norm.

* The [complex fallback diagnostic](https://github.com/notaustindaniels/rustynumpy/actions/runs/52437760333)
  inspected all 653,148 individual elements behind NumPy's private
  complex checksums. The replay adapter called the raw logarithm-based
  power kernel. The recorded driver calls `npy_cpow`, which first handles
  zero bases and exponents and small integral powers. Share that wrapper
  with the regular implementation, selecting the Rust fallback for
  general powers. The ordinary ufunc and static C archive already used
  the wrapper. Do not copy the old C fallback's loss of a factor of two
  in the imaginary part of a square root after rescaling.

* The [hosted Apple Silicon comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52436796677/job/162209785864)
  agreed on all 1,008 cases above. Its separate quiet NaN matrix
  exposed a difference between the two Arm64 wheels. For two normalized
  quiet NaNs the macOS wheel keeps the imaginary payload and the Linux
  wheel the real one. Keep this platform distinction in the NEON test.
  Signaling NaNs take priority in both wheels.
* [Rechecking every complex element](https://github.com/notaustindaniels/rustynumpy/actions/runs/52438633245)
  after correcting the power adapter reduced the value differences
  from 4,677 to 2,743 and the flag differences from 3,666 to 2,709.
  The same 51 kernel digests were unequal. The reference and port use
  different special-value rules for nonfinite arguments.

* [CI on `0572c3d`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52437217549)
  passed all seven jobs. The build named `numpy` matched 49,323 of
  51,478 ordinary wheel passes. On a separate runner the side-by-side
  build matched 49,320 of 51,475. It preserved all 48,223 tests passing
  with both the earlier port and the wheel. The same nine long-double
  differences are still listed. All 2,773 Rust tests, 670 differential
  cases and 248 memory programs passed. The [complete replay](docs/REPLAY.md#measured-replay)
  corrected another ten ordinary calls. Inspect actual input bytes before
  comparing LAPACK status codes. Some drivers generate matrices with
  previous floating-point products.
* [Source review](https://github.com/notaustindaniels/rustynumpy/actions/runs/52438633349)
  found the four whitespace warnings in two generated Cython files at
  exactly the same positions in the unmodified NumPy 2.5.3 source.
  Keep those sources generated and check the full result with
  `python tools/vendor_numpy.py --check`.

* On AMD EPYC 7763 the [replay](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440184634)
  could not complete two v4 arithmetic drivers. NumPy's LAPACK rounding
  driver also failed when its v4 child hit an illegal instruction.
  The port lacked 2,644 outputs and the wheel 5,586. Keep the original
  failures. A complete run requires an AVX-512 CPU.
* A [same-host control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52438902909)
  ran the full interactive matplotlib test file 18 times on a hosted Mac
  in all orders of two fresh NumPy installations and one Rust build.
  Both NumPy installations independently gave five XPASSes and one XFAIL
  for the native `show` signal test. The port gave six XPASSes. Every
  other status agreed. See [the check of the raw reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443192162).

* The [first nine direct installation comparisons](https://github.com/notaustindaniels/rustynumpy/actions/runs/52428679448)
  matched every recorded outcome. They used the earlier `fb274c2` Rust
  code. The [pandas control](docs/DOWNSTREAM.md#why-the-pandas-counts-differ)
  confirmed that using module names instead of file paths gives twelve
  additional XPASSes on the original wheels. Keep both comparisons.
* The [native random probe](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445032813)
  called all 70 exported functions on Linux x86-64 and Linux Arm64.
  The values and external generator state matched on all 34,952 rows
  per architecture. On [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445237346)
  738 floating-point results differed. All integer results and
  generator states agreed.
* The [call signature check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52444714657)
  resolved each of the 302 function entries to a symbol in the live
  extension. All argument and result widths agreed on both Linux CPUs.
  The x86-64 IR check failed on a `zeroext` attribute on 16 byte returns.
  Clang and rustc also differ on this attribute for an independent
  unsigned char function. [GCC and Clang consumers](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445346558)
  agreed with NumPy on all 7,434 results per configuration.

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
