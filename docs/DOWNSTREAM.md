# Testing compiled consumers of NumPy

## Measured compatibility

**Across 36 comparisons**, the port retained all 3,732,310 ordinary
passes from NumPy 2.5.3 and 416 of its 421 unexpected passes (XPASS).
Of 4,103,357 outcomes, 4,103,350 matched. These totals count each
package on three hosts with four setups. The two Python 3.13 setups
are below. [Python 3.12 and 3.14](#other-cpython-versions) used the
standard dependencies. All 48 ordinary failures occurred on both
implementations. All 2,732,734 Linux outcomes and all pandas outcomes
agreed. In two Linux runs, the same passing SciPy case had a
[rounded parameter in its name](#rounding-in-a-test-name).

Seven outcomes changed across three test IDs on Apple Silicon.
SciPy and matplotlib mark all three as expected failures (XFAIL).

| Test | NumPy 2.5.3 → port | Runs affected |
| --- | --- | --- |
| matplotlib native `test_other_signal_before_sigint[show-…]` | XPASS → XFAIL | All four setups |
| SciPy `test_sepfir2d_strided_3[numpy-float]` | XPASS → XFAIL | 3.13 with optional engines |
| SciPy `test_sepfir2d_strided_3[numpy-int]` | XFAIL → XPASS | Standard 3.12 and 3.13 |

Counting both gains and losses, the port had 418 unexpected passes.
The strict comparison fails on a change in either direction.
[Repeating these cases](#repeating-the-two-macos-cases) also exposed variability
between independent installations of the same NumPy wheel.

### CPython 3.13

The [clean installations](#checking-two-clean-installations)
at [`4634240`](https://github.com/notaustindaniels/rustynumpy/tree/4634240)
and [`851ce34`](https://github.com/notaustindaniels/rustynumpy/tree/851ce34)
use the SIMD implementation tested at `95a7f35`. CPython 3.13.18
loaded either NumPy 2.5.3 or the Rust build installed as `numpy`.
Both used the same unmodified SciPy 1.18.1, pandas 3.1.2 and
matplotlib 3.11.2 wheels.

Package counts include unexpected passes (XPASS). An arrow gives
NumPy first and the port second. Outcomes include skips, expected
failures (XFAIL) and shared failures. Each platform counts separately.

**[Standard installation](https://github.com/notaustindaniels/rustynumpy/actions/runs/52767927330)**

| Host | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux x86-64 | 87,979 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| Linux Arm64 | 87,967 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| Apple Silicon | 87,934 → 87,935 | 203,090 | 8,862 → 8,861 | 334,481 | 3 | 2 |

The [comparison of the original reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52776494784)
matched all 897,462 ordinary passes and 1,001,313 of 1,001,315
outcomes. Both installations had 102 unexpected passes. Looking at
the IDs reveals two changes on Apple Silicon.

* The [SciPy integer filter](https://github.com/notaustindaniels/rustynumpy/actions/runs/52767927330/job/163324983878)
  changed from XFAIL to XPASS. The seven-tap filter reads past a
  five-column image. The floating-point variant was XPASS on both.
* The native [matplotlib `show` signal test](https://github.com/notaustindaniels/rustynumpy/actions/runs/52767927330/job/163324983713)
  changed from XPASS to XFAIL. The child process timed out after
  20 seconds. Both implementations passed the `pause` variant.

Both comparisons failed. The three shared failures involved singular
matrices in SciPy. All Linux outcomes and every pandas outcome agreed.
See the [earlier investigations](#additional-hosted-mac-comparisons).

**[With optional engines](https://github.com/notaustindaniels/rustynumpy/actions/runs/52776475994)**

| Host | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux x86-64 | 88,049 | 248,664 | 9,915 | 366,116 | 12 | 0 |
| Linux Arm64 | 88,037 | 248,665 | 9,915 | 366,116 | 12 | 0 |
| Apple Silicon | 88,005 → 88,004 | 249,875 | 8,865 → 8,864 | 367,180 | 15 | 2 |

The [comparison of the extended reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52787732230)
matched all 1,039,876 ordinary passes and 1,099,410 of 1,099,412
outcomes. On Apple Silicon the [floating-point filter](https://github.com/notaustindaniels/rustynumpy/actions/runs/52776475994/job/163354182115)
and [native `show` signal case](https://github.com/notaustindaniels/rustynumpy/actions/runs/52776475994/job/163354182118)
both went from XPASS to XFAIL. The integer filter and `pause` cases
were XPASS on both installations. The same three singular matrix
cases failed on both builds. Each platform also had one shared pandas
warning failure and eleven shared WebAgg failures.

**Across both profiles**, 2,100,723 of 2,100,727 outcomes matched.
The port retained all 1,937,338 ordinary passes and 213 of 216
unexpected passes. One additional XPASS on the port brings its
total to 214. These four changes on Apple Silicon leave both strict
comparisons failing. All 1,399,066 Linux outcomes agreed. The extended Linux x86-64 SciPy job had
[one rounded parameter in a test ID](#rounding-in-a-test-name).
Both implementations passed it.

### Repeating the two macOS cases

On [one hosted Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52787718632)
we installed the same NumPy 2.5.3 wheel twice, the Rust build before
these changes (`22966067`) and the build with SIMD (`95a7f35`).
Each installation ran first, second, third and fourth once. The
[recorded results](https://github.com/notaustindaniels/rustynumpy/actions/runs/52796245556)
include all 166 tests of the matplotlib interactive backend file
and all 15,907 tests in `scipy.signal` with each dependency profile.

The table counts XPASS / XFAIL in the four runs per installation.

| Test | NumPy A | NumPy B | Earlier Rust | Rust with SIMD |
| --- | ---: | ---: | ---: | ---: |
| Native matplotlib `show` | 3 / 1 | 3 / 1 | 3 / 1 | 3 / 1 |
| SciPy integer filter, standard | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| SciPy floating-point filter, standard | 2 / 2 | 2 / 2 | 4 / 0 | 4 / 0 |
| SciPy integer filter, optional engines | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| SciPy floating-point filter, optional engines | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |

Each `show` failure was a 20-second timeout. The two NumPy copies
disagreed on the standard floating-point filter in two of the four
rounds. All other outcomes were stable, including `pause` and
15,893 ordinary SciPy passes per session. The control failed its
strict comparison. The [audit](https://github.com/notaustindaniels/rustynumpy/actions/runs/52796245556)
checked all 48 journals against the test reports, wheel identities,
run order and timeout logs.

Both issues occurred with NumPy alone. These trials found no drop in
pass counts between the two Rust revisions. They do not remove the
four differences from the Python 3.13 package comparisons. See
the [filter
bounds and signal traces](#additional-hosted-mac-comparisons).

### Clean installations before the dtype and SIMD changes

The Rust implementation at [`bdbbbbee`](https://github.com/notaustindaniels/rustynumpy/tree/bdbbbbee)
was installed as `numpy` before pip resolved the consumer packages.
The [two clean installations](#checking-two-clean-installations) used
CPython 3.13.18 and the same unmodified SciPy 1.18.1, pandas 3.1.2
and matplotlib 3.11.2 wheels. The reference installation used
NumPy 2.5.3. Each platform counts separately.

The columns for each package count passes including unexpected passes
(XPASS). An arrow separates the NumPy count from the port count
when they differ. Outcomes include skips and expected failures.
Shared failures failed on both builds. The last column counts changes
to any outcome, including a change between XFAIL and XPASS.

**[Standard installation](https://github.com/notaustindaniels/rustynumpy/actions/runs/52515322415)**

| Host | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux x86-64 | 87,979 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| Linux Arm64 | 87,967 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| Apple Silicon | 87,935 | 203,090 | 8,862 | 334,481 | 3 | 0 |

The port matched all 1,001,315 outcomes, including 897,462 ordinary
passes and 103 unexpected passes.

**[With optional engines](https://github.com/notaustindaniels/rustynumpy/actions/runs/52523428945)**

| Host | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux x86-64 | 88,049 | 248,664 | 9,915 | 366,116 | 12 | 0 |
| Linux Arm64 | 88,037 | 248,665 | 9,915 | 366,116 | 12 | 0 |
| Apple Silicon | 88,005 | 249,875 | 8,865 | 367,180 | 15 | 0 |

The port matched all 1,099,412 outcomes, including 1,039,876 ordinary
passes and 114 unexpected passes.

Each dependency profile produced the same outcomes with both
builds. Across the two profiles the port matched all **1,937,338
ordinary passes** and all **217 unexpected passes**. The total
includes the macOS native `show` and `pause` signal tests. Both
were XPASS with both installations in both profiles. See the
[additional macOS comparisons](#additional-hosted-mac-comparisons)
for the variability of `show` in other sessions.

In each Linux x86-64 SciPy job, the text of one generated test ID
[differed by a single binary64 step](#rounding-in-a-test-name).
Both builds passed that case. The original IDs are in the reports.

The three common failures on Apple Silicon were in SciPy's singular
matrix tests. With extra dependencies, each host had one more failure
in pandas and eleven in matplotlib. The pandas case
`TestEval.test_scalar_unary[numexpr-pandas]` reported a deprecation
warning for Python's `~` operator on a boolean. In all eleven WebAgg
cases, `test_websocket_rejects_cross_origin` reported that the
WebSocket lacked an `application` attribute. These were failures
with NumPy as well as with the port. All remain in the totals.

The [independent comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52532736525)
checks the source revisions, outcome for each test ID and package
hashes. Its `compatibility-evidence` artifact includes `index.html`,
counts for each group and the original test IDs. GitHub retains it
for seven days. The commands below recreate the comparisons.

### Component and whole-package checks

At [`dff30919`](https://github.com/notaustindaniels/rustynumpy/tree/dff30919),
the [comparison runner](#running-the-suites) also tests each
component with fresh imports. The extended runs below load all the
modules of each package in one process. Both modes use the same
consumer wheels. Keep their results separate from the clean installs.

| Host | Collection | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52558284592) | By component | 87,979 | 202,015 | 8,836 | 333,414 | 0 | 0 |
| [Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52568752168) | By component | 87,967 | 202,015 | 8,836 | 333,414 | 0 | 0 |
| [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52542760161) | By component | 87,935 | 203,075 | 8,861 → 8,862 | 334,478 | 3 | 1 |
| [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52578724348) | Whole package with extras | 88,049 | 248,650 | 9,915 | 366,116 | 12 | 0 |
| [Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52586354896) | Whole package with extras | 88,037 | 248,650 | 9,915 | 366,116 | 12 | 0 |
| [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52551133575) | Whole package with extras | 88,005 → 88,004 | 249,860 | 8,865 | 367,180 | 15 | 1 |

The component jobs also collected the full pandas suite again in one
process. Both builds passed 202,018 tests on Linux x86-64, 202,018
on Arm64 Linux and 203,078 on Apple Silicon. See [why collection
changes the counts](#why-the-pandas-counts-differ).

The [audit of the original results](https://github.com/notaustindaniels/rustynumpy/actions/runs/52594494467)
verified the same code as the two clean installations above. Of
the 2,100,718 outcomes in this table, 2,100,716 matched exactly
by status. All ordinary passes matched. Both changed outcomes
were on Apple Silicon. Neither cancels the other.

The [Apple Silicon component run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52542760161/job/162564537710)
reported one change in matplotlib. The native macOS `show` signal
test was XFAIL with NumPy and XPASS with the port. Both had 8,860
ordinary passes. The comparison failed because the outcome changed.

In the [extended SciPy run on Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52551133575/job/162593490890),
the port matched all 87,983 ordinary passes but lost one unexpected
pass. `TestSepfir2d.test_sepfir2d_strided_3[numpy-float]` was
XPASS with NumPy and XFAIL with the port. The [original logs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52558788501)
show that only two of 25 elements differed from the expected image.
Their values, 99 and 130 instead of 91 and 126, are exactly the
[oversized filter case](#additional-hosted-mac-comparisons) with
the symbolic value `p = 1`. SciPy marks the test as flaky because
it may read past an array boundary. Both clean installations and the
component job recorded XPASS on both builds. Keep this lost pass
and the separate matplotlib change in the totals.

In the [earlier measurements for `ec40a8e`](https://github.com/notaustindaniels/rustynumpy/blob/dff30919/docs/DOWNSTREAM.md#component-and-whole-package-checks),
the component run on Apple Silicon lost one macOS signal XPASS.
The extended whole-package run gained that XPASS. The standard
clean installation also lost it. The [earlier controls](https://github.com/notaustindaniels/rustynumpy/actions/runs/52513249043)
retain each comparison, including between separate NumPy copies.

### Other CPython versions

The [Python 3.12 workflow](https://github.com/notaustindaniels/rustynumpy/blob/b23916bcff7cc7fa1f32f4536c8b71b0615393f5/.github/workflows/python-consumers.yml)
and [Python 3.14 workflow](https://github.com/notaustindaniels/rustynumpy/blob/48447f9371bf2244895a7a1127e5b6d4d493b94b/.github/workflows/python-consumers.yml)
use the standard dependencies with the Rust source at `95a7f35`.
Each job builds two clean installations. The package counts include
XPASS. Arrows show NumPy first and the port second.

| Python | Host | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [3.12.16](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799926267) | Linux x86-64 | 87,979 | 202,028 | 8,836 | 333,417 | 0 | 0 |
| [3.12.16](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799926267) | Linux Arm64 | 87,967 | 202,028 | 8,836 | 333,417 | 0 | 0 |
| [3.12.10](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799926267) | Apple Silicon | 87,934 → 87,935 | 203,088 | 8,862 → 8,861 | 334,481 | 3 | 2 |
| [3.14.10](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838208874) | Linux x86-64 | 87,997 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| [3.14.11](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838208874) | Linux Arm64 | 87,985 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| [3.14.11](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838208874) | Apple Silicon | 87,953 | 203,090 | 8,862 → 8,861 | 334,481 | 3 | 1 |

The [Python 3.12 reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838218179)
matched all 897,456 ordinary passes and 1,001,313 of 1,001,315
outcomes. Both installations had 102 unexpected passes. On Apple
Silicon the [integer filter](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799926267/job/163434494483)
went from XFAIL to XPASS and the [native signal test](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799926267/job/163434494309)
went from XPASS to XFAIL. All 666,834 Linux outcomes matched,
including the SciPy case with a [rounded test name](#rounding-in-a-test-name).

The [Python 3.14 reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52871639705)
matched all 897,516 ordinary passes and 1,001,314 of 1,001,315
outcomes. Of NumPy’s 103 unexpected passes, the port kept 102.
On Apple Silicon the [native `show` signal test](https://github.com/notaustindaniels/rustynumpy/actions/runs/52838208874/job/163564822507)
went from XPASS to XFAIL. Both installations had an XPASS for
`pause`. All SciPy and pandas outcomes and all 666,834 Linux
outcomes matched.

After preserving the consumer results, each matplotlib job compared
six original NumPy test files on dtypes, CPU selection and SIMD
directly in the two installations. Each pair of files was identical
byte for byte. Both packages were named `numpy` and ran in separate
interpreters. The [audit of the six files](https://github.com/notaustindaniels/rustynumpy/actions/runs/52871648323)
matched all 32,522 outcomes across both Python versions on the
three hosts. Both builds had 32,439 passes, 69 skips and 14
expected failures. These counts are separate from the consumer tests.

#### Before the dtype and SIMD changes

Each [clean installation](#checking-two-clean-installations) used
the standard dependencies, the Python version shown and the source
at `dff30919`. The [Python 3.12](https://github.com/notaustindaniels/rustynumpy/blob/4737591/.github/workflows/python-consumers.yml)
and [Python 3.14 workflows](https://github.com/notaustindaniels/rustynumpy/blob/5a78239/.github/workflows/python-consumers.yml)
ran one package at a time. The package columns include ordinary
passes and XPASS. An arrow gives the NumPy result first and the
port second.

| Python | Host | SciPy | pandas | matplotlib | Outcomes | Shared failures | Changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [3.12.16](https://github.com/notaustindaniels/rustynumpy/actions/runs/52651675062) | Linux x86-64 | 87,979 | 202,028 | 8,836 | 333,417 | 0 | 0 |
| [3.12.16](https://github.com/notaustindaniels/rustynumpy/actions/runs/52651675062) | Linux Arm64 | 87,967 | 202,028 | 8,836 | 333,417 | 0 | 0 |
| [3.12.10](https://github.com/notaustindaniels/rustynumpy/actions/runs/52651675062) | Apple Silicon | 87,935 | 203,088 | 8,862 → 8,861 | 334,481 | 3 | 1 |
| [3.14.10](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608395520) | Linux x86-64 | 87,997 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| [3.14.11](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608395520) | Linux Arm64 | 87,985 | 202,030 | 8,836 | 333,417 | 0 | 0 |
| [3.14.11](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608395520) | Apple Silicon | 87,953 → 87,952 | 203,090 | 8,861 → 8,862 | 334,481 | 3 | 2 |

The [Python 3.12 audit](https://github.com/notaustindaniels/rustynumpy/actions/runs/52685620590)
found 1,001,314 matching outcomes across 1,001,315 cases. All
897,456 ordinary passes matched, as did every outcome on both
Linux hosts. In the [Apple Silicon matplotlib run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52651675062/job/162938193291)
the native `show` signal test timed out after 20 seconds with the
port. The NumPy wheel had an unexpected pass. The comparison
therefore recorded one lost pass.

The [Python 3.14 audit](https://github.com/notaustindaniels/rustynumpy/actions/runs/52646003757)
checked every test ID in the nine jobs, including 897,516 ordinary
passes. The outcomes matched for 1,001,313 of 1,001,315 cases.
All 666,834 Linux outcomes matched. On Apple Silicon the [oversized
SciPy filter](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608395520/job/162791971840)
went from XPASS to XFAIL with the port. The [macOS signal test](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608395520/job/162791972189)
timed out with NumPy and passed with the port. Both comparisons
failed. These are the same two cases as in the [Python 3.13
component and whole-package checks](#component-and-whole-package-checks).

### Linux graphics with an X display

On [Linux x86-64 and Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52645984401)
the full matplotlib suite ran with Xvfb, Qt 6, Cairo, Ghostscript and
Inkscape. The [job definition](https://github.com/notaustindaniels/rustynumpy/blob/7c20b10/.github/workflows/gui-consumers.yml)
checks the X connection with both Qt and matplotlib before pytest
starts. CPython 3.13.18 loaded either NumPy 2.5.3 or the port in a
fresh environment. All 10,485 outcomes per host agreed.

Each installation had 10,004 ordinary passes, one unexpected pass,
429 skips, 29 expected failures and 22 failures. The [test ID
comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52651692115)
confirmed that both builds passed the `show` and `pause` signal
checks with both QtAgg and QtCairo on each machine.

Of the 22 failures per host, eleven were the WebAgg failures seen
with optional dependencies. Nine Sphinx tests could not find the
`tinypages` directory or its configuration. Two notebook tests
could not find `test_inline_01.ipynb` and `test_nbagg_01.ipynb`.
Both installations lacked these fixtures. The [data installer](../tools/downstream_data.py)
does not add executable test code. The missing fixtures and the
WebAgg errors remain in the comparison.

### Full SciPy sessions without the recorder

A [separate comparison on Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52594453323)
installed two independent copies of NumPy 2.5.3 and the port at
`dff30919`. All three used CPython 3.13.18 and the same [optional
SciPy requirements](../tests/capi/extra/scipy.txt). The job ran the
entire SciPy wheel six times with the pytest CLI. No project plugin
ran in pytest. The two NumPy installations ran on either side of the
port. The order of the NumPy copies reversed for the second command.

| Invocation | NumPy passes, each copy | Port passes | Changes |
| --- | ---: | ---: | ---: |
| `python -I -B -m pytest --pyargs scipy` | 88,005 | 88,005 | 0 |
| `python -I -B -m pytest --import-mode=importlib "$site/scipy"` | 88,005 | 88,003 | 2 |

The [exact commands and options](https://github.com/notaustindaniels/rustynumpy/blob/bd6fa7a/tools/scipy_cli.py)
include the site-packages root, full reporting and JUnit XML.
Each session had 87,983 ordinary passes, three failures and 8,061
skips. With package discovery, all 96,456 outcomes matched, including
the 22 unexpected passes. With importlib, the port lost the XPASS
in both the `numpy-int` and `numpy-float` cases of
`TestSepfir2d.test_sepfir2d_strided_3`. The two NumPy copies agreed
in both modes. The result changes with how the suite is run. The
experiment does not establish that importlib itself is the cause.

Both changed cases applied a seven-tap filter to five columns.
Only elements `[0, 2]` and `[1, 2]` differed from the expected 91
and 126. The integer case gave 151 and 156. The floating-point case
gave 99 and 130. Those are exactly the results of the [filter
calculation below](#additional-hosted-mac-comparisons) for symbolic
values of 7.5 and 1 respectively. No value outside an array is
part of the ABI.

The first console parser missed three outcomes in the first report.
Two `SKIPPED` labels and one `XFAIL` label ran into the following
text. Its comparison failed after all six sessions had finished.
A [separate check of the original XML and terminal output](https://github.com/notaustindaniels/rustynumpy/actions/runs/52608518123)
identified all 96,456 cases in each session, including the module
skipped during collection. It verified the hashes of all 1,425
SciPy files before and after each run. The `mac-scipy-reports`
artifact compares the six sessions and the four earlier results
from the two extended Mac jobs. All ten columns agreed on 96,454
test IDs. The two filter cases account for every change.

### Earlier runs including the local M1

These runs tested the Rust code at
[`fb274c2`](https://github.com/notaustindaniels/rustynumpy/tree/fb274c2)
against the NumPy 2.5.3 wheel in isolated workers. Each row uses the
same CPython 3.13 interpreter, unmodified PyPI wheels and dependencies
on both sides. Each count includes ordinary passes and unexpected
successes (XPASS). The last column counts all changes including skips,
missing tests and expected failures. Every group finished on its first
attempt. The [additional hosted Mac checks](#additional-hosted-mac-comparisons)
include two cases that did change outcome.

| Host | SciPy 1.18.1 | pandas 3.1.2 | matplotlib 3.11.2 | Changed outcomes |
| --- | ---: | ---: | ---: | ---: |
| Local Apple M1 | 87,938 | 203,075 | 9,462 | 0 |
| [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227967633) | 87,979 | 202,015 | 8,836 | 0 |
| [Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227970971) | 87,967 | 202,015 | 8,836 | 0 |
| [Linux x86-64, extra dependencies](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227981717) | 88,049 | 248,647 | 9,915 | 0 |
| [Linux Arm64, extra dependencies](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227984543) | 88,037 | 248,647 | 9,915 | 0 |

The table records the runs with one process per component. In a single
pytest session for the entire package, pandas collected three additional
parameters on both implementations. The test
[`test_setitem_with_ea_name`](https://github.com/pandas-dev/pandas/blob/v3.1.2/pandas/tests/frame/indexing/test_setitem.py#L265-L280)
reads pandas' extension dtype registry during collection. The extension tests
register `decimal`, `decimal2` and `uuid` before the DataFrame test loads.
The three extra cases passed on both implementations. Both had
202,018 pandas passes on [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52419683075)
and [Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52419692608)
and 203,078 on [hosted Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52419668276).
The local M1 figures above cover the grouped run only.

The three standard runs in the table had no ordinary failures on either build.
With [extra dependencies](#more-optional-dependencies), one pandas
NumExpr warning test and 11 matplotlib WebSocket tests failed on both
builds on both Linux hosts. The warning was about bitwise inversion
of a boolean. In all 11 WebSocket cases the test constructed a Tornado
handler without an `application` attribute. Both implementations raised
the same AttributeError. The [comparison of the original reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52425300944/job/162171203639)
retains the shared failure reasons and cross-session changes.
The optional engines and backends enabled thousands of additional tests. An
[extended Linux SciPy run in one session](https://github.com/notaustindaniels/rustynumpy/actions/runs/52229192486)
matched all 88,049 passes from the grouped Linux x86-64 run.

### Rounding in a test name

On x86-64, one SciPy `test_numerical_stability_pi` case had a different
automatically formatted ID. The same `logspace` element was
`9.999999999999999e-06` and `1e-05`, one representable step apart.
Both tests passed. See [the existing SVML difference](DEVIATIONS.md#numbers).
The runner preserves both IDs and hexadecimal values in `differences.json`.
It pairs only a unique, single binary64 parameter with the same function,
name, type and index when both cases pass. A failure or a skip cannot match
this way.

### Additional hosted Mac comparisons

Keep these results separate from the local M1. The first GitHub
runs used macOS 26.7.3 and CPython 3.13.17. The local M1 used macOS
26.2 and CPython 3.13.18. The clean installations above use CPython
3.13.18 on GitHub. A change from XPASS to XFAIL counts as a lost pass. An XFAIL
that turns into an XPASS also fails the comparison.

* The [standard grouped run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227950826)
  lost a matplotlib XPASS. The [extended grouped run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227946996)
  lost that XPASS and a SciPy XPASS. The 3 ordinary SciPy failures,
  and in the extended run one pandas and 11 matplotlib failures, were
  shared by both implementations.
* With the updated comparison tool and unchanged Rust code, the
  [standard grouped run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52231666656)
  matched at 87,935 SciPy, 203,075 pandas and 8,861 matplotlib passes.
  The [extended run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52230473659)
  still lost the SciPy XPASS. The two implementations matched at
  249,857 pandas and 8,865 matplotlib passes.

**SciPy.** In [four paired runs of scipy.signal](https://github.com/notaustindaniels/rustynumpy/actions/runs/52231997079)
with extra dependencies, every pair lost the XPASS in
`TestSepfir2d.test_sepfir2d_strided_3[numpy-float]`, even when the
port ran first. The [test](https://github.com/scipy/scipy/blob/v1.18.1/scipy/signal/tests/test_bsplines.py#L339-L364)
marks this case as flaky. It gives a seven-tap filter a five-column
image. SciPy's [C++ wrapper](https://github.com/scipy/scipy/blob/v1.18.1/scipy/signal/_splinemodule.cc#L95)
documents a length assumption violated by this input.

The [kernel](https://github.com/scipy/scipy/blob/v1.18.1/scipy/signal/_splinemodule.h#L272)
visits columns 4, 4, 3, 2, 1, 0 and −1 for output column 2. On the
first row, −1 is outside the image. Substituting a symbolic value
`p` at that position changes the two outputs from 91 and 126 to
`91 + 8p` and `126 + 4p`. The recorded values 110.05975145422514
and 135.52987572711257 have exactly that relationship. No value outside
an array is guaranteed by the NumPy ABI. The 840 separate C conversion
checks agreed, including the dtype, strides, bytes and shared storage.
The [standard](https://github.com/notaustindaniels/rustynumpy/actions/runs/52229189571)
and [extended](https://github.com/notaustindaniels/rustynumpy/actions/runs/52229186093)
complete SciPy sessions each produced XPASS on both sides.

A [same-host comparison on `83823cb`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52451933193/job/162259907577)
took two independent NumPy installations and the port through three
different orders. Each installation ran first, second and third.
Each session covered all 15,907 `scipy.signal` cases. With standard
dependencies all nine sessions agreed. With the optional SciPy
dependencies only the oversized filter with `numpy-float` changed.
Both NumPy installations had XPASS in all three orders. The port
had XFAIL in all three. Both implementations passed 15,893 ordinary
tests. Including XPASS, NumPy passed 15,897 and the port 15,896.
The isolated extended comparison fails. A passing whole-package run
does not erase this result.

On [`e762be9` with one worker per component](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466311465)
the standard cases again matched in all nine sessions. With optional
dependencies the port again lost the same XPASS in all three orders.
To test the effect of the harness, a [second experiment](https://github.com/notaustindaniels/rustynumpy/actions/runs/52468865830)
ran `python -I -B -m pytest --pyargs scipy.signal` directly in three
clean environments. The two NumPy installs and the port took all
three positions with each dependency set. Every original pytest process
exited successfully. All 18 sessions agreed on every one of the
15,907 outcomes. Each had 15,893 ordinary passes, four unexpected
passes, five expected failures and five skips.

The initial parser for the second experiment took pytest's trailing
source path for the test ID. The workflow remains red. An
[independent check of the original output](https://github.com/notaustindaniels/rustynumpy/actions/runs/52473526937)
recovered each full ID from the verbose output, checked the exit
codes, JUnit XML and file hashes, and compared every outcome.
The [corrected parser](https://github.com/notaustindaniels/rustynumpy/actions/runs/52474076045/job/162332430653)
also replayed all 18 archived sessions with no change to the tests.
Every session had the same 1,425 SciPy files and all IDs agreed.
The component runner still reports its original XPASS loss. Neither
experiment supplies a value for memory outside an array.

A [second Mac](https://github.com/notaustindaniels/rustynumpy/actions/runs/52474076045/job/162332430314)
repeated the two profiles with fresh installations at `e762be9`.
All 18 sessions agreed again on all 15,907 IDs without the project
recorder. The optional-dependency result from the component runner
is still a lost XPASS. The complete SciPy suite keeps this check.

On [`ec40a8e`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482860024),
the same command in three new environments agreed on all 15,907
test IDs in all 18 sessions. This includes the oversized filter
case. All three installations used the same 1,425 SciPy files.

The [compiled conversion checks](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440209086/job/162221143452)
compare the public array metadata, aliasing and every logical element
of the image and filter views. The [joint test](#using-the-packages-together)
checks 18 in-bounds convolutions against independent sums, including
a seven-tap filter on seven columns. The port uses the same small-block
cache sizes and CPython raw allocation API as NumPy. The ABI makes no
promise about the bytes before an array. The port leaves the allocation
bounds and SciPy's code and test markers unchanged.

**Matplotlib.** In [four paired runs of matplotlib.tests](https://github.com/notaustindaniels/rustynumpy/actions/runs/52232000412),
the native macOS backend's `test_other_signal_before_sigint` with
`show` produced both XFAIL and XPASS on each build. Pairs one and
three lost the XPASS. Both sides had XFAIL in pair two and XPASS
in pair four. An [earlier run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52211833810)
had the reverse difference. The [test](https://github.com/matplotlib/matplotlib/blob/v3.11.2/lib/matplotlib/tests/test_backends_interactive.py#L785-L814)
marks this backend as expected to fail. In the recorded timeouts the child
had already drawn the plot and responded to SIGUSR1. The parent then sent
SIGINT and timed out waiting for the process to exit. The
[standard](https://github.com/notaustindaniels/rustynumpy/actions/runs/52231671260)
and [extended](https://github.com/notaustindaniels/rustynumpy/actions/runs/52230416856)
complete matplotlib sessions agreed. A [later whole session](https://github.com/notaustindaniels/rustynumpy/actions/runs/52421147801/job/162157157815)
lost the signal XPASS again, with 8,862 passes on the wheel and
8,861 on the port. Keep the original tests and all failed comparisons.

**Matching the M1 interpreter.** Using the managed CPython 3.13.18
distribution on hosted Apple Silicon did not stabilize these outcomes.
The [standard](https://github.com/notaustindaniels/rustynumpy/actions/runs/52423110872)
and [extended](https://github.com/notaustindaniels/rustynumpy/actions/runs/52423106932)
grouped comparisons changed that same signal case from XFAIL on the
wheel to XPASS on the port. In the extended run SciPy lost the same
oversized filter XPASS as before. The standard SciPy comparison
matched all 87,935 passes.

Two controls ran the original interactive backend test file eight times
each with **only the NumPy wheel**. The signal case had
[eight XFAILs on CPython 3.13.17](https://github.com/notaustindaniels/rustynumpy/actions/runs/52424353975/job/162167989602)
and [eight XPASSes on CPython 3.13.18](https://github.com/notaustindaniels/rustynumpy/actions/runs/52424634073/job/162168934126).
These runs used different hosts. They show both outcomes with the wheel
alone and do not establish a cause. In the same workflows, separate
checks flagged formatting and shell lint issues in the first run and
the one-step change in a SciPy parameter ID in the second. Both
diagnostics were subsequently [checked again](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433615302).

In complete sessions on the managed interpreter the
[standard comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52424978626)
gained the signal XPASS and the
[extended comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52424982556)
lost it. In the latter, SciPy matched 88,005 passes and pandas
249,860. Both implementations had 11 ordinary matplotlib failures.
The port passed all 8,863 ordinary matplotlib cases that passed with
the wheel. The difference was one of two XPASSes on the wheel.

A [same-machine control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52438902909/job/162216756794)
used two independent installations of the same NumPy wheel and one
of the port at `0572c3d`. On one hosted Mac, each installation ran
all 166 tests in the interactive backend file once in each of the
six possible orders. The two wheel installations disagreed with
each other on the native `show` case in two of the six rounds.
Each produced five XPASSes and one XFAIL. The port produced six
XPASSes. All other outcomes, including the `pause` case, agreed
in all 18 sessions. The [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443192162)
compared the recorded ID lists, wheel hashes and outcomes.

A [second control using the entire installed package](https://github.com/notaustindaniels/rustynumpy/actions/runs/52450006102)
ran each of two independent NumPy installations and the Rust build at
`83823cb` in each of three positions. Each of the nine sessions ran
all 10,477 tests, including the three toolkit packages. The native
`show` signal test was the only case that varied. The two NumPy
installations disagreed with each other in two of three rounds. Each
gave XPASS once and XFAIL twice. The port gave XPASS three times.
All 8,860 ordinary passes agreed in every session.

In the [extended complete session with `83823cb`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52442808786/job/162229794698)
the port passed all 8,863 ordinary tests that passed with NumPy and
one of two XPASSes. The same native `show` test had XFAIL on the port.
The [standard grouped session](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440209086/job/162221143881)
had both XPASSes on both builds and no outcome changes.

For [the extended run with `e762be9`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466263592/job/162306903212)
all 8,863 ordinary passes agreed. The reference had two unexpected
passes and the port had one. The difference was the same `show`
signal test. The [standard grouped comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466243780/job/162306841575)
agreed on all 10,477 tests with 8,861 passes counting XPASS.
The [extended console logs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52476772403)
show that the port timed out during `proc.communicate`.

In [nine more full sessions with the standard dependencies](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466311504/job/162307050648)
at `e762be9`, only the native `show` test varied. The first NumPy
installation reported XPASS three times. The second reported XPASS
twice and XFAIL once, as did the port. The control compared 10,477
IDs each time. A DNS failure prevented upload of the raw files.
A [check of the surviving log](https://github.com/notaustindaniels/rustynumpy/actions/runs/52478540275)
confirmed the nine counts, observed signal outcomes and all nine pair
comparisons. The other individual IDs could not be independently
verified in that diagnostic. The records of the primary package
comparisons are separate.

With [Tornado installed](https://github.com/notaustindaniels/rustynumpy/actions/runs/52469635332)
the two NumPy copies disagreed in one of the three orders.
The first had three XPASS results and the second had two XPASS
and one XFAIL. The port had three XPASS results. All other IDs
agreed, including `pause`. An [independent review](https://github.com/notaustindaniels/rustynumpy/actions/runs/52487723086)
compared every outcome from these nine runs with the original
reports.

On `ec40a8e` the [standard component run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482797943/job/162361342345)
again matched all 8,860 ordinary matplotlib passes. The `show` test
changed from XPASS on NumPy to XFAIL on the port. In the [extended
whole-package comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482801915/job/162361356002),
all 8,863 ordinary passes agreed. The same test changed in the
opposite direction. Both comparisons reported a difference. The
two changes are recorded separately.

A separate [plain pytest control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52491188050)
uses `python -I -B -m pytest --pyargs` with `matplotlib.tests` and
the three toolkits. It checks the files listed by the installed wheel
before and after each session. The [first command](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482860168)
omitted the upstream baseline images, so [collection failed](https://github.com/notaustindaniels/rustynumpy/actions/runs/52491057977)
in all 18 sessions. Those sessions provide no test results. The
corrected command and all ordinary suites install the missing
data with [downstream_data.py](../tools/downstream_data.py).
It verifies the source archive's SHA-256 and refuses to replace any
file with different contents. Neither the packages nor their test
code are changed.

The corrected command finished [all 18 sessions](https://github.com/notaustindaniels/rustynumpy/actions/runs/52491188050)
at `ec40a8e`. Its reporter missed five skips in each session.
[Inspection of the original files](https://github.com/notaustindaniels/rustynumpy/actions/runs/52512977980)
found three modules skipped during collection. In two long Qt test
IDs, pytest joined the text `SKIPPED` to the end of its reason.
The [full review](https://github.com/notaustindaniels/rustynumpy/actions/runs/52513249043)
reconciled the terminal output with JUnit XML, exit codes and
installed file hashes without rerunning the tests.

| Native `show` | NumPy, first copy | NumPy, second copy | Port |
| --- | ---: | ---: | ---: |
| Standard, XPASS / XFAIL | 2 / 1 | 1 / 2 | 3 / 0 |
| With Tornado, XPASS / XFAIL | 3 / 0 | 2 / 1 | 3 / 0 |

In **each** dependency profile 10,476 of 10,477 outcomes stayed
the same across the nine sessions. The table shows the remaining
test. Every standard session had 8,860 ordinary passes. Every
extended session had 8,863 ordinary passes and the same eleven
WebAgg failures. The two NumPy copies disagreed once in each
profile. The port had no lost passes in this experiment. The
earlier lost XPASS in the standard installation is still recorded.

A [separate GUI experiment](https://github.com/notaustindaniels/rustynumpy/actions/runs/52491188191)
called the unmodified `test_other_signal_before_sigint` function
with all 32 original parameters in each environment. A process
outside pytest observed only the native macOS `show` subprocess.
If that subprocess was still running after eight seconds, the
observer took a one-second stack sample. Sampling can affect timing.
The ordinary package comparisons have no sampler.

| Installation | Standard XPASS / XFAIL | With Tornado XPASS / XFAIL |
| --- | ---: | ---: |
| NumPy, first copy | 0 / 3 | 2 / 1 |
| NumPy, second copy | 2 / 1 | 1 / 2 |
| rustynumpy | 1 / 2 | 2 / 1 |

The table covers `show`. The `pause` parameter was XPASS in all
18 sessions. Only `show` varied. Seven of twelve wheel controls
and three of six port runs timed out in `proc.communicate`. All ten
samples placed the main thread in matplotlib's native `show`,
then AppKit's `NSApplication` event loop and a Mach wait. None of
those main-thread samples contained NumPy or Rust array code.

The initial reporter expected a filename before `::`. Pytest printed
it after the ID. [Inspection of the archived logs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52497926998)
and [a separate check against JUnit](https://github.com/notaustindaniels/rustynumpy/actions/runs/52498142780)
recovered all 576 statuses, checked the exit codes and verified
the ten stacks without rerunning the tests. The comparison keeps
the failed runs.

The [macOS backend](https://github.com/matplotlib/matplotlib/blob/v3.11.2/lib/matplotlib/backends/backend_macosx.py#L18-L21)
connects [the signal socket](https://github.com/matplotlib/matplotlib/blob/v3.11.2/lib/matplotlib/backend_bases.py#L1685-L1706)
to a [native observer](https://github.com/matplotlib/matplotlib/blob/v3.11.2/src/_macosx.m#L294-L313).
The observer calls `PyErr_CheckSignals` and removes itself on its
first notification. The test sends two signals. After the first,
the second may need another event for Python to handle it. This
provides a timing explanation for the observed timeout. Neither
the port nor the comparison runner should replace this signal handler.

The three shared SciPy failures on hosted Apple Silicon were the
`test_singular` cases in `TestRBFInterpolatorNeighborsInf`,
`TestRBFInterpolatorNeighborsNone` and `TestEig`. In the first two,
neither build raised the expected `LinAlgError`. In the third, both
exceeded the test's tolerance. Their IDs and summaries are in the
[comparison log](https://github.com/notaustindaniels/rustynumpy/actions/runs/52449904104/job/162253180264).

### SciPy Hermitian eigenvectors on Apple Silicon

One [extended whole-package run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52442808786/job/162229794345)
at `b3b5e9d` lost an ordinary pass in
`test_hermitian_modes[D2-F-LM-asarray-None]`. One of twelve entries
of the eigenvector equation missed the tolerance. In the
[original test](https://github.com/scipy/scipy/blob/v1.18.1/scipy/sparse/linalg/_eigen/arpack/tests/test_arpack.py#L201-L283)
SciPy passes a generator to `eigsh`. The
[complex branch](https://github.com/scipy/scipy/blob/v1.18.1/scipy/sparse/linalg/_eigen/arpack/arpack.py#L1654-L1673)
calls `eigs` without forwarding the generator. In 16 observed calls
per installation, all starts were distinct. The failed run did not
record its start. Keep its original result.

A [controlled comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52460411849)
also found a reproducible numerical difference. SciPy builds two
six-by-six Hermitian matrices in double precision before converting
them to `complex64`. All six imaginary diagonal entries of each
matrix were zero with the wheel and slightly nonzero in the port.
With 2,048 identical explicit starts, only three pairs of eigenvalues
matched byte for byte. No pair of eigenvector matrices did. Both
NumPy installations agreed on every input and solution.

[Small product measurements](https://github.com/notaustindaniels/rustynumpy/actions/runs/52462625010)
and a [double-precision check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52462738625)
identified four separate sums of real products and the order used
for row and column strides. The new Rust loops combine the terms
after reducing each sum. In the
[candidate check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52463412725/job/162297538955),
50,064 pairs of products matched for both `dot` and `@`. The inputs,
eigenvalues and eigenvectors matched both NumPy installations for
all 2,048 common starts. Each installation passed the 690 original
ARPACK tests and 2,048 additional calls to the unchanged failing
case. Only the separate experiments supplied common starting
vectors. The package comparison uses the original test and generator.

The [first comparison of exceptional inputs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52463766841)
also showed why finite matrices alone were insufficient. The wheel
scales the right vector by the complex coefficient `1+0j` before a
matrix-vector product. With an infinite component this can give a NaN
in the other component. The [wheel check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52465019829)
also observed no additional floating-point warnings in 1,760 products
on Apple Silicon. The small Rust kernels now perform this scaling
for vectors and restore the caller's floating-point status.

The [second comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52465153194)
checked the values and warning lists of 29,952 additional cases.
All matched. It repeated the product grid, ARPACK module and explicit starts.
We also used the public `eigs` function with a generator for each seed
from 0 through 65,535. Every eigenvalue, eigenvector, residual and
sample of the subsequent generator state matched. Both builds failed
the same eight residual checks. The unmodified ARPACK file passed
all 690 tests in each environment. Among 2,048 additional unseeded
calls to the original case per environment, the two NumPy installations
had one failure and zero failures. The port had one. This experiment leaves the ordinary
SciPy test unseeded. It cannot recover the start of the failed test.

The [whole extended SciPy suite](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466263592/job/162306902863)
on Apple Silicon at `e762be9` matched all 88,005 passes including
the original unseeded test. All three ordinary failures were shared.
The [standard suite](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466243780/job/162306841940)
also matched all 87,935 passes.

The [standalone Rust suite](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466251660/job/162326740406)
caught a separate platform difference in `ma_fuzz::case_58`. The
portable complex matrix product scales its result by complex one.
For six of the nine elements of this masked inner product that turns
an infinite real component and a NaN imaginary component into two NaNs.
The [Apple Silicon wheel](https://github.com/notaustindaniels/rustynumpy/actions/runs/52480050560)
returns the infinity. Its `inner`, `dot` and `@` agree for all 54,000
configurations of size, layout, dtype and operand containing infinity.

On Apple Silicon, initializing the Python extension now selects the
wheel's complex reduction order for both package names. A standalone
Rust program keeps the portable kernel. The choice is made once at
startup and applies to both matrix and vector products. It does not
depend on the input values. The [paired check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52480354656)
ran the existing Rust suite, then checked the masked array, all
54,000 nonfinite configurations, the earlier product grids and the
unmodified ARPACK tests on that same machine.

The [source-verified comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482872008)
matched the three changed files to the commit. Both wheel installations
and the Rust build passed all 690 tests in SciPy's original ARPACK
file. All 2,048 common starts agreed. In a separate 2,048 unseeded
calls per environment there were no failures. The two implementations
also agreed on all 65,536 explicit seeds, including the same eight
residual misses. The script used the ordinary unmodified tests to
obtain the package totals.

## Try the three packages without a NumPy wheel

Use a **new, disposable** virtual environment. The commands below put
the Rust build directly in that environment under the name `numpy`.
The build writes version metadata that pip can use when resolving the
three packages. There is no need for a NumPy wheel or a `PYTHONPATH`
override. Never write these files over an existing NumPy installation.

Run from the repository root on macOS or Linux with Rust 1.101 or newer
and CPython 3.13. Start with a path that does not exist.

```sh
(
    set -e
    unset PYTHONPATH RUSTYNUMPY_PYTHON
    test ! -e build/try
    python3.13 -m venv build/try
    . build/try/bin/activate
    python -c 'import sys, importlib.util; assert sys.prefix != sys.base_prefix and importlib.util.find_spec("numpy") is None'
    site=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
    python tools/vendor_numpy.py --package numpy --output "$site/numpy"
    python tools/dev.py build --profile release --features as-numpy --package-dir "$site/numpy"
    python -m pip install --only-binary=:all: scipy==1.18.1 pandas==3.1.2 matplotlib==3.11.2
    python -m pip check
    "$site/.dev-bin/numpy-config" --cflags
    "$site/.dev-bin/f2py" -v
    python -I tests/capi/downstream.py --port
)
```

Then run programs with `build/try/bin/python`. The last check verifies
the port's identity, exercises compiled SciPy routines and pandas, and
draws a figure with matplotlib. The `-I` option runs Python in isolated
mode. The development commands `numpy-config` and `f2py` are in
`$site/.dev-bin` inside the environment. To switch NumPy implementations
use another environment. The development build lives directly in this
virtual environment. Rebuild it there after changes to the Rust code.

## Checking two clean installations

The [isolated installation workflow](../.github/workflows/installed.yml)
runs the suites directly from two virtual environments. In one, pip
installs the NumPy wheel. In the other, the Rust build is already
installed as `numpy` before pip resolves the consumer wheels. It never
installs upstream NumPy in that environment. Both environments must
pass `pip check` and have identical package versions.

Each worker starts from an empty directory with isolated Python, no
`PYTHONPATH` and its own home and caches. Pytest finds the packages
by name with `--pyargs`, including the separately installed matplotlib
toolkits. The recorder checks the NumPy import during collection and
after the last test. It checks the original wheel hashes before and
after pytest and refuses to overwrite a previous session. A crash or
an incomplete journal fails the job.

For a manual comparison, install the same test dependencies and data
in each disposable environment as in the workflow. Use the port build
above in the second one. Set `repo` to this checkout, `wheel` and
`port` to the two environment directories, and `results` to a new
directory, all as absolute paths. For example, for SciPy use

```sh
unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS
"$wheel/bin/python" -I "$repo/tools/downstream_tests.py" run scipy --installed --which reference --output "$results"
"$port/bin/python" -I "$repo/tools/downstream_tests.py" run scipy --installed --which port --output "$results"
"$wheel/bin/python" -I "$repo/tools/downstream_tests.py" compare scipy --installed --output "$results"
```

Keep these reports separate from the comparisons below. The collection
roots and import modes differ, and a grouped comparison can locate
failures that depend on the order in which modules are loaded.

### Original clean installation check

The [first complete run from site-packages](https://github.com/notaustindaniels/rustynumpy/actions/runs/52428679448)
used the Rust code from `fb274c2`. Across the nine comparisons the port
matched every status, including 897,565 passes and unexpected passes.
The [independent report](https://github.com/notaustindaniels/rustynumpy/actions/runs/52441751040)
checked the test IDs and the source trees against the other runs.
Each platform counts separately. The three SciPy failures on hosted
macOS also failed with NumPy.

| Host | SciPy | pandas | matplotlib | Changed outcomes |
| --- | ---: | ---: | ---: | ---: |
| Hosted Apple Silicon | 87,935 | 203,090 | 8,862 | 0 |
| Linux x86-64 | 87,979 | 202,030 | 8,836 | 0 |
| Linux Arm64 | 87,967 | 202,030 | 8,836 | 0 |

In a [second set of direct installations](https://github.com/notaustindaniels/rustynumpy/actions/runs/52434669913)
using the Rust code at `b445752`, all 897,462 ordinary passes matched.
The wheel had 103 XPASSes. The port had 102. The one lost pass was the
[macOS signal test](#additional-hosted-mac-comparisons) with `show`.
The [comparison of the reports](https://github.com/notaustindaniels/rustynumpy/actions/runs/52449904104)
retains this failure. For the same source the grouped runs matched all
outcomes on [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433525594),
[Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433515212)
and [Linux Arm64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433520466).
The [full-suite control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52450006102)
uses two wheel installs and a separate Rust install on a single host.

### Why the pandas counts differ

Discovering the installed package by name with `--pyargs` gave twelve
additional XPASSes on **both** implementations compared with a single
session using filesystem paths. This is separate from the three extra
dtype parameters collected in a whole session. The affected tests are
the object cases of [`test_arith_frame_with_scalar`](https://github.com/pandas-dev/pandas/blob/v3.1.2/pandas/tests/extension/test_numpy.py#L312-L331).
Pandas marks these as expected failures.

A [wheel-only control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52444363734)
ran the complete file 16 times on Linux x86-64. All 2,034 cases were
collected each time. The same twelve cases had XPASS when discovered
by module name and XFAIL by file path, including when varying the import
mode, interpreter isolation and whether NumPy was imported in advance.
A [second control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52444798166)
varied the configuration search path separately and saw the same split.
The file-path case for `__add__` failed on a `Pandas4Warning` about
tuple operands. The suite and warning filters were left intact.
Compare each invocation only with its equivalent on the other build.

## Running the suites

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

The comparison uses the same interpreter and the same consumer wheels
on both sides. The commands above leave NumPy 2.5.3 installed in the virtual
environment. Each port worker puts the generated package first on its module
path. It checks where NumPy loaded from and rejects foreign NumPy modules.

For stronger isolation the comparison workflow installs NumPy in a separate
directory and checks that each worker can see only its chosen implementation,
before and after pytest. To reproduce this in the **disposable virtual
environment** above, run the following after the build and layout checks.

```sh
python -m pip uninstall -y numpy
python -m pip install --only-binary=:all: --target build/reference numpy==2.5.3
PYTHONPATH="$PWD/build/reference" python -m pip check
PYTHONPATH="$PWD/build/port" python -m pip check
python tools/downstream_tests.py run --reference build/reference --port build/port
python tools/downstream_tests.py run --single-session --reference build/reference --port build/port
```

The coordinator checks the reference wheel and the consumer wheels in both
modes. Its reports record the isolation setting as `environment.isolated`.
Before testing and after each implementation finishes, the runner checks
the installed Python files, tests and native libraries against the SHA-256
digests in the wheels' `RECORD` files. Each report includes the code file
counts and combined hashes under `environment.wheel_code`.

The [CI consumer check](../.github/workflows/ci.yml) also runs a separate
experiment. After testing both implementations it removes the NumPy wheel
from its disposable environment, verifies that NumPy cannot be found and
adds only the Rust build. It runs `pip check`, SciPy numerical operations,
pandas operations and a matplotlib render with the same binary wheels.
The only native module loaded under `numpy` must be `numpy._rust`.

The same job creates a separate virtual environment, puts the port
directly in site-packages and asks pip to install the three wheels
with their dependencies. It checks both development commands and runs
Python with `-I`. The results and figure from every import order must agree
with the path-based run. Look for the second set of checks in the
`installed` directory of the CI artifact `downstream-interop`.

For the SciPy datasets group each worker first downloads the three files
into its own empty cache with `scipy.datasets.download_all()`. This retries
transient HTTP failures before pytest starts. If the raw file host is
unavailable, Pooch requests the same files from the same repositories
through GitHub's contents API. It checks the SHA-256 hashes from the
installed SciPy registry before caching any file. SciPy still runs its
download fixture and checks file hashes. A fixture error on either side fails the
comparison even if the same test could not run on the other side.

The pandas wheel omits fixture files. Its tests use a local HTTP server and
an offscreen Qt clipboard. The Linux Arm64 job uses PyQt6 for that clipboard
because PyQt5 has no compatible wheel. On minimal Ubuntu installations
the [Qt runtime](https://pytest-qt.readthedocs.io/en/latest/troubleshooting.html)
also needs `libgl1`, `libegl1`, `libdbus-1-3` and `libxkbcommon0`. The
workflow checks the clipboard before the build. The matplotlib wheel omits the test fonts and images
against which plots are compared. The data tool fills in those files from
the corresponding pandas release commit and matplotlib source archive, checks
versions and existing files and refuses to replace code or conflicting data.
Use a disposable virtual environment. Some upstream tests need internet access,
optional dependencies or system tools. The runner leaves the packages' own
test selection and markers in effect.

## More optional dependencies

To test additional features, set `extended` in either
[Downstream comparisons](../.github/workflows/downstream.yml) or
[Isolated site-packages comparison](../.github/workflows/installed.yml).
The second workflow installs the same extra packages in each environment
after installing NumPy or its Rust replacement. The two installations
must still agree on the versions of every distribution.

For manual comparisons install the [extra dependencies](../tests/capi/extra)
for one suite per environment. Use the command below for pandas.

```sh
python -m pip install --only-binary=:all: -r tests/capi/extra/pandas.txt
```

The pandas set adds Arrow storage, NumExpr, Bottleneck, PyTables, SQLAlchemy
and spreadsheet readers and writers. SciPy gets PyData Sparse and Numba.
On Linux Arm64 add `--no-binary=asv` after `--only-binary=:all:` when
installing `tests/capi/extra/scipy.txt`. PyPI has no Linux Arm64 wheel
for ASV 0.6.6, so pip builds that test helper from source. SciPy itself
still comes from the unmodified wheel.
Matplotlib gets Tornado and, on Linux, a Cairo binding. Linux runners also
install Ghostscript and Inkscape to compare vector figures. Keep these
reports separate from the normal runs. Optional libraries can change data
types, which tests upstream collects and which backend actually runs.
Both sides still run every collected test with the same dependencies.

## Using the packages together

With NumPy 2.5.3 and all three consumer wheels installed in the reference
environment, run the integration check against a separate build.

```sh
python tests/capi/interop.py --port build/port --output build/interop
```

For two physically separate environments, use
`--port-python build/try/bin/python` in place of `--port build/port`.
On a runner with the NumPy wheel unpacked into `build/reference`
and no NumPy in the base environment, pass both `--reference build/reference`
and `--port build/port`. The comparison workflow uses this arrangement.
Its optional `managed_python` input selects the same CPython patch version
and distribution as the M1 run. The hosted OS and hardware can differ.

Use matching consumer and rendering dependencies. Each invocation with
`--output` needs a new directory.

This starts a fresh process per import order on each implementation.
A pandas Series uses SciPy to interpolate eight samples, SciPy computes
its Fourier transform, and pandas plots the data with matplotlib. The
check compares the arrays, raw canvas and PNG bytes across all twelve
processes. It also tests the seven-tap filter on images at least seven
columns wide, including reversed and transposed inputs. A separate Python
sum checks each result. Signal handlers are checked before and after
the calls. This check supplements the packages' original test suites.

## Checking the function tables

The normal probe compiles a C consumer against both sets of headers. For
a separate coverage check on a Unix host, count the table reads made from
the consumer and its inline functions. Run these commands while the
reference wheel is still installed.

```sh
python tests/capi/slot_reads.py --output build/reference-reads.csv
PYTHONPATH="$PWD/build/port" python tests/capi/slot_reads.py --output build/port-reads.csv
```

The CI consumer job runs both commands and compares the CSV files.
The `slot-reads` artifact contains the function names, positions and counts.

The diagnostic preprocesses a temporary copy of the native consumer, then
counts accesses to constant table indices as it runs. It leaves the headers,
capsules and upstream tests untouched. All 259 array and 43 ufunc function
slots must be reached. The counts are reads, which can include obtaining
a function pointer. Only the separate assertions check the call results.
The ordinary probe also compares the data slots, reserved holes and DType
hooks before and after registration. It checks the strided loop pointer,
the auxiliary data and its destructor, and the flags visible to a caller
that resolves an ArrayMethod.

A [separate signature comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52444714657)
used the actual function addresses from both Rust capsules. On Linux the 302
entries resolved to 294 distinct function addresses. For each index,
Clang compiled the function type from both sets of headers. The check
then compared it with the LLVM definition of the Rust function at that
address. This covers argument and return widths, variadic parameters
and pointer positions. It cannot determine a pointer's element type
or ownership.

On Linux Arm64 and [Apple Silicon](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445237369)
all 302 signatures agreed. The macOS build had 292 distinct addresses.
On Linux x86-64 the strict
IR comparison failed for 16 functions returning `npy_bool`. Clang 18
emitted `zeroext i8`, while rustc 1.101 emitted `i8`. The difference
also occurred for a standalone C `unsigned char` and Rust
`std::ffi::c_uchar` control. The [x86-64 System V ABI](https://gitlab.com/x86-psABIs/x86-64-ABI/-/merge_requests/61)
leaves excess bits unspecified. To test the observable result, a
[C caller](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445346558)
widened the returns of all 16 functions to unsigned int. GCC 13 and
Clang 18 at `-O0` and `-O3`, using each set of headers, agreed between
the two implementations on every one of 7,434 calls per configuration.

The legacy dtype tables contain their own sort callbacks. The probe
calls them with raw data and an existing permutation, including reversed
indices. It compares the value bytes and the index order with the local
wheel. The three entries still have distinct semantics even though
`np.sort` treats `kind="heapsort"` like `kind="quicksort"`. For example,
the half-precision comparison callback orders NaNs first, while the sort
and argsort functions place them last.

### Three Python versions

[The same downstream wheels](https://github.com/notaustindaniels/rustynumpy/actions/runs/52498442853)
ran in six import orders with NumPy and with the port at `ec40a8e`.
All nine combinations of CPython 3.12, 3.13 and 3.14 with Apple
Silicon, Linux Arm64 and Linux x86-64 passed the joint import, long
double and plotting checks. The PNG files matched on each host.
These are smoke tests. See the [full suite results](#measured-compatibility)
for the comparison of test IDs.

The [review of all nine sessions](https://github.com/notaustindaniels/rustynumpy/actions/runs/52506098272)
found 942 matching table reads per implementation in each Python
3.12 and 3.13 job. All three CPython 3.14 jobs failed in the
reference layout and slot probes. They have no final read counts.

### Checking the number of array owners

Run `python tests/capi/resize.py build/port` on Unix. The [C
caller](../tests/capi/resize.c) keeps one, two or three strong
references to a two-element array. It asks `PyArray_Resize` for
zero, one, two or five elements, with and without reference
checking. Each fresh interpreter calls the same native code. The
test compares values, ownership and exceptions using both sets of
headers and both runtimes.

The [original adapter](https://github.com/notaustindaniels/rustynumpy/blob/ec40a8e/crates/rustynumpy-python/src/capi/io.rs)
added a strong reference before asking the engine to count them.
This rejected a two-owner resize on CPython 3.12 and 3.13. On
CPython 3.14 it also rejected a unique owner and gave a different
message for the two-owner case. [The fix](https://github.com/notaustindaniels/rustynumpy/commit/e1776c1c95e6af9a0b346f434c35c0fd3018c382)
borrows the array for the call. The [controlled check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52502480783)
compares the old and new code with NumPy's own wheel on each host.
The original failures remain in its logs.

The [review of five host and interpreter combinations](https://github.com/notaustindaniels/rustynumpy/actions/runs/52505549621)
verified 24 matching results in each run with the corrected code.
It covered CPython 3.12, 3.13 and 3.14 on Linux x86-64, plus 3.14
on Linux Arm64 and Apple Silicon. Each run used both the normal
and the debug Python allocator. The original adapter disagreed on
three cases on 3.12 and 3.13 and six cases on 3.14.

The [reference check in NumPy 2.5.3](https://github.com/numpy/numpy/blob/dd88c0c19b54ad9ed3533224221285bf0873249a/numpy/_core/src/multiarray/shape.c#L75-L119)
is stricter on CPython 3.14. The interpreter can [borrow a local
variable](https://docs.python.org/3.14/whatsnew/3.14.html#whatsnew314-refcount)
for a method call. In the longer [layout check](../tests/capi/layout.py),
the compiler used `LOAD_FAST` at `grow.resize(5)` and added a
reference. In a short function it used `LOAD_FAST_BORROW`.
The long function raised the same `ValueError` on both builds.
The short one succeeded on both. The original layout and slot
checks therefore stopped early on 3.14. No assertion was removed
and reference checking remains enabled.

### Checking C array constructors

Run `python tests/capi/constructors.py build/port` on Unix. The
[C caller](../tests/capi/constructors.c) exercises type numbers,
letter codes, flexible item sizes, descriptor copies and null
arguments. It distinguishes a null result with no exception from
a Python error and checks reference ownership on a failing call.
The [driver](../tests/capi/constructors.py) compares the type,
item size, shape, strides, ownership, and exception type and text.
It calls `PyArray_ValidType` only on known types because the
reference implementation can dereference a failed lookup.

On [Linux x86-64 with CPython 3.13](https://github.com/notaustindaniels/rustynumpy/actions/runs/52505519290)
the adapter at `e1776c1` disagreed with NumPy on 245 of 528
cases. Of those, 138 involved `PyArray_New`. Its type argument
can be a character code. For example, `'c'` requests a one-byte
string and a bare `NPY_STRING` requires the caller to supply a
positive item size. The corrected adapter shares the descriptor
lookup with `PyArray_DescrFromType`. Copying a new-style dtype
with the legacy API raises NumPy's `RuntimeError`. Only
`PyArray_FromString` uses a default dtype among the four tested
input functions. The file, buffer and iterator constructors
return null for a missing descriptor.

The corrected code matched all 528 outcomes with both sets of
headers and both Python allocators. The same job checked all 24
resize cases and reached all 302 C function slots.

### The public headers on different targets

Compare a program built with `np.get_include()` to the same program
built with the NumPy 2.5.3 wheel. On Linux x86-64, Linux Arm64,
Apple Silicon and Windows, [a C and C++ check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52507534758)
compared 17 sizes, 68 field offsets and the public configuration
macros in each language. The only differing value was
`NPY_SIZEOF_OFF_T` on Windows. The MSVC runtime uses a four-byte
`off_t`. NumPy uses the distinct eight-byte `npy_off_t` for its
large-file functions. The [regenerated headers](https://github.com/notaustindaniels/rustynumpy/actions/runs/52508164203)
matched all 109 native values on each Linux platform and all 108
on each of macOS and Windows, in both languages.

For example, `sizeof(PyArrayMultiIterObject)` is 304 bytes in C
and 560 bytes in C++. Its last member is an array of pointers.
C leaves its length open. C++ declares 32. NumPy allocates space
for 64 pointers at runtime. In both languages add 64 pointer
widths to `offsetof(PyArrayMultiIterObject, iters)` to obtain the
816-byte runtime size.

An [earlier regeneration on Windows](https://github.com/notaustindaniels/rustynumpy/actions/runs/52507882397)
also caught platform-specific line endings in the two API headers
and one generated Cython file. The vendor tool now reads all three
with universal newlines. The generated files agree on all four
systems. The comparison to the *installed NumPy wheel* still
reports a file difference on Windows. Its `_bounded_integers.pxd`
has doubled carriage returns and extra blank lines.

The [separate Cython check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52508552584)
saved both files and checked exactly which one each compilation
used. All 26 nonempty lines agree. Both versions of the inline
mask function matched an independent calculation for 190 values
including the 64-bit boundaries. The original Windows comparison
still fails on the file bytes.

The [wheel consumer](../tests/capi/wheel_headers.c) uses the
compiler's `sizeof(off_t)` and tests the two capsules without
importing either package first. To compile and run it in both
languages in an environment with the wheel and setuptools, use
`python -I tests/capi/wheel_headers.py rustynumpy`. For the port
installed as `numpy`, pass `numpy` as the last argument.

The [independent review](https://github.com/notaustindaniels/rustynumpy/actions/runs/52509394466)
checked the exact generator, data files, client sources and results
from all twelve jobs. The compiler check covers the headers. The
tests below also exercise the actual loaded libraries.

## Building consumers

With the same environment, install a Fortran compiler and run
`python tests/capi/development.py build/port`. It builds consumers in temporary
directories and uses separate interpreters for each implementation. It checks
the two static libraries, the Cython bit generators and seed sequences,
random distribution callbacks and an f2py routine built with Meson. The
layout test above builds the same C probe against both sets of headers.

An [additional C comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445032813)
linked the same consumer to the two random libraries in separate processes.
It called all 70 exported random functions using a caller-supplied
`bitgen_t`. On Linux x86-64 and Arm64 all 34,952 output rows per build
matched exactly, including generator state and buffered integer state.
The [test program](https://github.com/notaustindaniels/rustynumpy/blob/e44cfcf/tools/random_exports.py)
also saves each returned floating-point number in hexadecimal.

In the [earlier Apple Silicon run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445237346)
all integer results and generator states matched. The strict comparison
reported 738 differing floating-point values. The largest absolute
difference divided by the larger magnitude or one was `3.54e-7`.

To isolate the [Arm rounding difference](DEVIATIONS.md#numbers), a
[compiler control](https://github.com/notaustindaniels/rustynumpy/actions/runs/52445813993/job/162239657149)
built the same caller with NumPy's own
[distribution sources](https://github.com/numpy/numpy/tree/dd88c0c19b54ad9ed3533224221285bf0873249a/numpy/random/src/distributions)
three times. With Clang's `-ffp-contract=on` or `fast`, every row
matched the wheel. With `-ffp-contract=off`, every row matched Rust.
The 738 differences split into 710 double and 28 single precision
values. The corresponding largest scaled differences were `8.44e-14`
and `3.54e-7`. The original strict comparison still reports a mismatch.

The [updated C archive](https://github.com/notaustindaniels/rustynumpy/actions/runs/52464566354)
now uses fused instructions for these expressions on Apple Silicon.
The 34,952 rows matched exactly on each of Apple Silicon, Linux x86-64
and Linux Arm64. A [second stream with other parameters](https://github.com/notaustindaniels/rustynumpy/blob/873db91/tools/random_extra.py)
matched all 278,664 rows on each host. The [C consumer](../tests/capi/libraries.c)
compares the full precision of 320 more draws and function values
plus the final caller-owned state. The ordinary Rust generator
continues to use its portable uniform stream. The `c-api` feature
builds the archive that native extensions link to.

The [package job](https://github.com/notaustindaniels/rustynumpy/actions/runs/52539131923)
at `dff30919` tested all twelve wheels for CPython 3.12, 3.13 and
3.14. Both C and C++ clients imported the array and ufunc capsules
from each wheel. The [standalone installation check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540447627)
used the four CPython 3.13 wheels. Each virtual environment started
without NumPy. On Linux x86-64, Linux Arm64, Apple Silicon and
Windows, separately compiled C and Cython callers agreed on
2,560 draws across five bit generators per host and on arrays with
negative strides. The Unix builds also compiled and ran a Fortran
extension with f2py. An [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540842642)
verified all 23 package hashes, the installed files and the records
from the native consumers.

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

By default each component runs in a separate process in a temporary working directory.
A full run first checks the package's wheel manifest independently of
the test directory search. Every recorded `test_*.py` or `*_test.py` file
must be covered by exactly one target, including the toolkit tests outside
matplotlib's main directory. This detects omissions shared by both sides.
The runner records pytest node IDs, outcomes and a short reason for failures
and skips under `build/downstream/{reference,port}`. The logs contain tracebacks.
On a fatal signal it records a crash at the active test and starts a fresh
worker for all remaining tests. A crash during collection or process teardown
also fails the check. A test that passed on NumPy and disappeared, failed or
was skipped on the port counts as a lost pass. Any outcome change fails
the comparison, including a gain. A comparison also fails if the builds
have the same hash or one side recorded no outcomes. The runner lists every
change in `differences.json`, including paired one-ULP parameter labels
where both tests passed. Check these against [DEVIATIONS.md](DEVIATIONS.md).

```sh
python tools/downstream_tests.py run --list
python tools/downstream_tests.py run scipy --group scipy.linalg --port build/port --output build/diagnosis
python tools/downstream_tests.py run pandas --which reference
python tools/downstream_tests.py run pandas --which port --port build/port
python tools/downstream_tests.py compare pandas
```

The [comparison workflow](../.github/workflows/downstream.yml) runs on Linux
x86-64, Linux Arm64 or Apple Silicon. Choose the platform under `system`.
To check whether process lifetime or test order matters, collect the
same targets in one pytest session per package on each side. This uses
more memory. It preserves the normal grouped results in `build/downstream`
and writes to `build/downstream-session` by default.

```sh
python tools/downstream_tests.py run scipy --single-session --reference build/reference --port build/port
python tools/downstream_tests.py compare scipy --single-session
```

This mode keeps the same assertions, pytest options, markers and comparison
rules. It includes the top-level files and all the separate toolkit directories.
Use the workflow's `single_session` option for the same check on a runner.
Full grouped pandas jobs also run the whole package in one process per
implementation. Download both `comparison-pandas` and `session-pandas`.
The checks are independent and a failure in either mode fails the job.
Keep both reports if a test changes outcome.

The SciPy job also compiles the layout probe against both sets of headers.
The workflow accepts `group` for manual diagnosis, e.g. select
`scipy` and enter `scipy.optimize`. Leave the field empty for the full suite.
Use the pinned pytest to include tracebacks for unexpected changes to tests
marked xfail. A diagnostic run can use a different output directory to preserve a complete
report. For a full result, use one build on each side. The comparison checks the
Python environment, collected targets and SHA-256 of the implementation files
so that mixing results from different builds cannot give a clean check.

## Checking whether a result repeats

To diagnose a result that varies between runs, use a fixed number of pairs
in fresh processes on one host. For example, run these commands in the
isolated environment described above.

```sh
python tools/downstream_tests.py run scipy --group scipy.signal --reference build/reference --port build/port --repeat-pairs 4
python tools/downstream_tests.py compare scipy --group scipy.signal --repeat-pairs 4
```

The first and third pairs run the wheel first. The other two run the port
first. Each pair has a separate directory under `build/downstream-repeated`
with the normal logs and `differences.json`. The top-level `variation.json`
also lists changes from one run of the same implementation to another.
A difference between builds or a change within either build fails the check,
even if a later pair matches. In the workflow, select one package and
`group`, then set `repeat_component` to run the four pairs on a single host.

## Sparse optimizer diagnostics

The SciPy optimizer suite includes two versions of the same linear program
in `test_bug_6690`. Both are marked as expected failures by SciPy. If a
reference XPASS turns into an expected failure it still counts as a lost
pass here. In a diagnostic `scipy.optimize` job or after a failed SciPy
comparison, the workflow runs the two upstream test methods again in
separate processes and saves intermediate quantities and dot product
rounding information in `trace/`. This leaves the pytest run untouched.

```sh
python tests/capi/linprog_trace.py build/trace/reference.json
PYTHONPATH="$PWD/build/port" python tests/capi/linprog_trace.py build/trace/port.json --port
```

For each method, compare the frames in execution order. Array values give
the dtype, shape and exact bytes in C order. Look first for a divergence
in the input to a solve, a solver return or a scalar residual. The
`products` and `order` fields identify the host's vector reduction order.

The same diagnostic records calls to SciPy's PRIMA linear algebra helpers
from `TestCobyla.test_minimize_simple`. Compare `TestCobyla.frames` to
locate the first divergent reduction. The `small_products` probes cover
strided dots and both orders of vector and matrix products.
