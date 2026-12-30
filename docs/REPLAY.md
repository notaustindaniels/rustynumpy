# Replaying the recorded calls

The fixtures on `claude/affectionate-cannon-uylwrt` are separate from the
smaller differential suite in this branch. The replay reads only the pinned
test data and Python drivers. It checks their combined SHA-256 before use.
The other implementation is never built or imported.

Use Linux x86-64 with AVX-512 (x86-64-v4) and CPython 3.13. Two drivers
assert that the v4 instructions are available. On a v3 host these drivers
will fail and 2,644 rows will be missing. On this hardware the NumPy
wheel can also fail to generate a further 2,942 LAPACK records.
The [v3 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52440184634)
on AMD EPYC 7763 retains both failures. A [check of the logs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443192162)
found that the wheel's `lapack_rounding` child exited on an illegal
instruction in v4 mode. Keep partial runs separate from full replays.

The recording format for extended
precision assumes 16-byte aligned elements. Build as `numpy` as described in
[the consumer guide](DOWNSTREAM.md). Include NumPy's own test data in the
generated tree. Use a separate output directory for each implementation.

```sh
git fetch --no-tags --depth=1 origin fb1ebaea404eac9e1474e0f8cf68f85e3011c38b
python tools/replay_golden.py prepare
python tools/vendor_numpy.py --package numpy --output build/port/numpy
python tools/dev.py build --profile release --features as-numpy,replay --package-dir build/port/numpy
python tools/numpy_tests.py prepare --package numpy --directory build/port/numpy
(ulimit -v "$((10 * 1024 * 1024))" && python tools/replay_golden.py run --port build/port)
```

Only this test build includes the `replay` feature. It makes private calendar
and dtype metadata routines and checked BLAS and LAPACK adapters available to
the drivers. The private kernel calls take ILP64 arguments in column-major
order. The adapter copies plain data into typed Rust storage, checks bounds
and copies the results back. It does not use another NumPy or link OpenBLAS.
The datetime conversions
and ISO operations go through the public C slots used by other packages.

Use `--driver testkit_selftest` for one driver, or `--reference` in place of
`--port build/port` to check the environment with the NumPy wheel. The
10 GiB Linux limit lets either implementation raise a memory error for
the FFT probes that request 16 GiB without exhausting the runner. The replay
runs one process at a time and leaves the originals unchanged. For each
driver the comparison checks the original callbacks with the same seeds.
For regular calls the input key includes the operation, positional and
keyword arguments, buffers, aliasing, alignment and strides. The output
includes exception details, warnings, writes to arguments and result views.

`summary.md` gives an overview in the job summary.
`summary.json` records the counts by topic. The compressed differences file
lists topic, zero-based record number, classification, operation and changed
fields. For a kernel discrepancy, `same_position` compares the fields on
that line for diagnosis only. A record can move to a different line.
`coverage` reports both the recorded and generated row counts for regular
and kernel calls separately. The complete new records and process logs are in separate directories.

* `match` and `different` have exactly the recorded inputs.
* `unmatched_input` indicates the driver did not recreate the recorded input.
  A different output with a different input cannot demonstrate a regression.
* `kernel_match` requires equality of a complete kernel vector or digest.
  `kernel_difference` does not distinguish changed inputs from changed results.
* `missing` counts every record without an adapter output. Crashes, timeouts
  and unexpected extra calls are visible even if other drivers completed.
* `unpaired_outputs` counts surplus regular outputs and all kernel outputs
  without an exact match. Do not add these to the total number of inputs.

This is a stricter, byte-level comparison than the original branch's numerical
tolerances. A nonzero exit means there are discrepancies or incomplete calls
to examine. It does not change the comparison of the downstream suites.

The [workflow](../.github/workflows/replay.yml) also runs the unmodified
NumPy 2.5.3 wheel in a second environment on the same CPU after the port
finishes. Both runs compare independently with the pinned data. Download
`replay` for the port and `reference-replay` for NumPy. Look at the inputs
and actual values before attributing a discrepancy to the port. Shared
differences are never subtracted from the counts.

## Current replay

The [Linux x86-64 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52796226312)
used [`7099575`](https://github.com/notaustindaniels/rustynumpy/tree/7099575)
and the NumPy 2.5.3 wheel on one Intel Xeon 6975P-C with AVX-512.
All 147 drivers finished on each implementation. All 713,945 ordinary
inputs were present and both produced all 142,033 kernel records.
The strict comparison still failed on both builds. Of the 855,978
recordings, 12,281 differed on the port and 243 on NumPy.

| Implementation | Equal calls | Different calls | Equal kernels | Different kernels | Extra regular outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| rustynumpy | 707,969 | 5,976 | 135,728 | 6,305 | 3,059 |
| NumPy 2.5.3 | 713,702 | 243 | 142,033 | 0 | 662 |

An [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52799317405)
read all 310 files and compared the same inputs on the port, the wheel
and the [earlier SIMD build](https://github.com/notaustindaniels/rustynumpy/actions/runs/52738211620)
at `3b7838a`. Every paired ordinary result and every kernel record
on the port was unchanged. Against the live NumPy wheel, the port
differed on 5,733 ordinary calls and 6,305 kernel results, or 12,038
in total. The 243 other ordinary differences from the recordings
occurred identically on both builds. Extra outputs beyond the recorded
inputs are counted separately in the table.

In the [comparison of `3b7838a` with `dff30919`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52740619624),
all kernel records were identical and 615 ordinary results changed.
Each already differed from the recordings.
A [byte comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52741380627)
traced every change to `BufferData SizeOf` in the output of
`nditer.debug_print()`. It grew from 528 to 560 bytes in 345 random
iterator sessions and 270 flag sessions. Each buffer can now keep a
binding to a string arena. The [diagnostic](../crates/rustynumpy-core/src/nditer/debug.rs)
reports the actual Rust structure size. The strict counts include
these differences.

### Before the dtype and SIMD changes

On the [earlier AMD run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52540427678),
[`dff30919`](https://github.com/notaustindaniels/rustynumpy/tree/dff30919)
and NumPy 2.5.3 ran all 147 drivers on an AMD EPYC 9V45 with
AVX-512. Both reproduced all 713,945 ordinary inputs and produced
all 142,033 kernel records. The strict comparison failed on
12,281 of 855,978 records for the port and 259 for NumPy.

| Implementation | Equal calls | Different calls | Equal kernels | Different kernels | Extra regular outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| rustynumpy | 707,969 | 5,976 | 135,728 | 6,305 | 3,059 |
| NumPy 2.5.3 | 713,702 | 243 | 142,017 | 16 | 662 |

An [independent calculation](https://github.com/notaustindaniels/rustynumpy/actions/runs/52542848297)
verified the two reports against all 310 original files. Among
the ordinary differences on the port, 1,059 concern iterator
allocation sizes, 581 concern only NaN bits and 243 concern only
warnings. The port and the wheel gave identical results on the
243 calls with changed warnings. The nineteen changes in exception
behavior are described below. All differences count.

The [comparison with the Intel run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52542788504)
found no change to any matched port output or kernel record since
[`ec40a8e` on a Xeon 6973P-C](https://github.com/notaustindaniels/rustynumpy/actions/runs/52482783976).
The wheel had the same ordinary outputs, but 16 LAPACK records
changed between the two hosts. It matched all 142,033 kernel
records on Intel. See [the earlier replay on AMD](#previous-replay-on-amd)
for the corresponding comparison with `e762be9`.

Of the 19 calls with different exception behavior on the port, four
involve `fftfreq` on an unsigned 64-bit zero. Its signed-frequency
split computes `n - 1` in unsigned arithmetic before dividing by
two. Adding one then gives a range ending at 2⁶³. Eleven histogram
calls also request oversized ranges. The port rejects these lengths
at construction. The wheel can produce an empty array, followed by
an indexing error in the histogram functions. Four more calls
involve `inv` or `solve` on inputs containing NaNs. The differences
are included in the totals. See [DEVIATIONS.md](DEVIATIONS.md)
for the corresponding size and factorization rules.

### Previous replay on AMD

On [`e762be9` on an AMD EPYC 9V45](https://github.com/notaustindaniels/rustynumpy/actions/runs/52466259393)
all 147 drivers completed on each implementation. Both reproduced
all 713,945 ordinary inputs and produced all 142,033 kernel records.
The strict comparison failed for both implementations. The port
differed on 12,281 of 855,978 recordings and the NumPy wheel on 259.

| Implementation | Equal calls | Different calls | Equal kernels | Different kernels | Extra regular outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| rustynumpy | 707,969 | 5,976 | 135,728 | 6,305 | 3,059 |
| NumPy 2.5.3 | 713,702 | 243 | 142,017 | 16 | 662 |

On the [earlier Intel AVX-512 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443043424)
the counts for the port were the same. An [independent check of both runs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52468547819)
compared the serialized output of every matched ordinary call and
every kernel row. No port results changed. The wheel produced the
same ordinary outputs on both CPUs. All 16 kernel changes were in
LAPACK, including six large factorizations, five general eigenvalue
problems, three singular value decompositions, a Hessenberg reduction
and a symmetric eigenvalue problem. The wheel on the Intel host matched
all 142,033 kernel records. The strict replay compares with the original
recordings. The [downstream suites](DOWNSTREAM.md#measured-compatibility)
compare directly with an installation of the wheel on the same host.

## Measured replay

The [strict run on Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52227943504)
compared [`fb274c2`](https://github.com/notaustindaniels/rustynumpy/tree/fb274c2) and a separate NumPy 2.5.3
wheel with the [original records](https://github.com/notaustindaniels/rustynumpy/tree/fb1ebaea404eac9e1474e0f8cf68f85e3011c38b).
Both comparisons returned nonzero. All 147 drivers completed on each
side. All 713,945 ordinary calls had matching inputs. All 142,033
kernel records had output files. The final column counts extra regular
outputs from the generators, separate from the 855,978 records.

| Implementation | Equal calls | Different calls | Equal kernels | Different kernels | Extra regular outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| rustynumpy | 707,852 | 6,093 | 135,728 | 6,305 | 3,069 |
| NumPy 2.5.3 | 713,702 | 243 | 142,017 | 16 | 662 |

* The two reports have 243 identical regular difference entries, all
  of the wheel's regular differences. The report includes them in both
  totals. The wheel control identifies warnings that also changed
  when replaying with upstream NumPy. The wheel also differed in
  16 LAPACK records. The abbreviated differences agreed in
  1 of those records.
* The port has 3,347 different regular results in linear algebra. The
  comparison includes raw bytes, singular vector signs and the contents
  of output buffers. See [numerical differences](DEVIATIONS.md#numbers).
* In 1,059 iterator sessions, only `Iterator SizeOf` or `BufferData SizeOf`
  in the debug output differed between the two implementations. The
  dump describes the private allocation used by each implementation.
* Nineteen regular calls differed in exception behavior. Fifteen involve
  out-of-range sizes in histograms or FFT frequencies. The remaining
  four involve NaNs in inverse or solve inputs. Keep the checks for
  oversized allocations and the [documented behavior](DEVIATIONS.md).
* Of the port's 6,305 kernel differences, 5,680 concern linear algebra,
  586 math functions, 33 FFTs and 6 core operations. The results above
  count all of them. Retain the strict comparison and the control run.

## Investigating the byte differences

The [independent check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433615302)
recomputed the two reports above and compared the full serialized
records. The 243 ordinary differences on the wheel were byte-for-byte
identical to the corresponding port outputs.

* For 89 ordinary results with a component difference greater than
  `1e-5` after scaling by `max(1, abs(x), abs(y))`, all 89 involved
  linear algebra. For 85 of them the check used the original inputs
  to compute [residuals in extended precision](https://github.com/notaustindaniels/rustynumpy/blob/8037333/tools/inspect_residuals.py)
  for both answers. The largest scaled residual was below `4.54e-15`
  for double precision and `1.50e-7` for single precision. This
  includes checks of reconstructions and eigenvector equations,
  which are insensitive to a change of sign of the vectors.
  The other four operations were a norm, a condition number and two
  log determinants. The threshold only selected examples for study.
  The original strict comparison still counts every unequal byte.
* Four complex products returned an infinity where NumPy gave NaN.
  They also missed an invalid-operation warning. The cached call used
  a vector loop for an in-place array with one element, even though
  NumPy switches to zero-stride iteration. Backwards output strides
  could also select a different loop. The [probe before the change](https://github.com/notaustindaniels/rustynumpy/actions/runs/52432676746)
  showed 363 mismatches at each of x86-64-v3 and v4 and 285 on Arm64.
  [After the change](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433429294)
  all 3,812 cases per configuration matched on both architectures,
  including the x86-64 baseline. The original counts above are for
  the earlier code.

On [`b445752`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52433482951)
both implementations again completed 147 drivers. The port matched
707,959 ordinary calls, leaving 5,986 ordinary and 6,305 kernel
differences. The wheel had 243 ordinary and 16 kernel differences.
The [comparison by input and output hashes](https://github.com/notaustindaniels/rustynumpy/actions/runs/52435632707)
found 107 newly matching ordinary calls and no new differences.
It also checked all six unequal core vectors and 33 FFT vectors.
Only NaN bits differed in those vectors, in 12 real or imaginary
components of powers and 136 components of FFTs. The strict verdicts
remain failures.

On [`0572c3d`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52437221015)
all 147 drivers finished again. The port matched 707,969 ordinary
calls and 135,728 kernel records. Of the 5,976 different ordinary
calls, none were new. The [comparison with `b445752`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52439373076)
identified ten corrections, eight in zero-column private least squares
and two in complex absolute value. On this CPU the NumPy wheel differed
on 243 ordinary calls and matched all 142,033 kernel records.

For the [AVX-512 run](https://github.com/notaustindaniels/rustynumpy/actions/runs/52443043424)
on a Xeon 6975P-C, `b3b5e9d` used the Rust implementation at `83823cb`.
All 147 drivers completed on both builds. The port and the wheel each
recreated all 713,945 ordinary inputs and produced all 142,033 kernel
records. The [independent comparison with `0572c3d`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52444860212)
found no changed ordinary results among the matched inputs. Two kernel
outputs changed, the private complex power digests for single and double
precision. Both still differ from the originals. The corresponding
[element comparison](#private-complex-fallbacks) shows what changed
inside those digests.

| Implementation | Equal calls | Different calls | Equal kernels | Different kernels | Extra regular outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| rustynumpy | 707,969 | 5,976 | 135,728 | 6,305 | 3,059 |
| NumPy 2.5.3 | 713,702 | 243 | 142,033 | 0 | 662 |

The port differed on 12,281 recordings and the original wheel on 243.
Both jobs report failure under strict byte comparison. The total for
the port fell by 117 ordinary differences from `fb274c2`.

An [independent check of the full outputs](https://github.com/notaustindaniels/rustynumpy/actions/runs/52448253520/job/162247718556)
found that each of the wheel's 243 differences was a warning change.
Each of those outputs matched the corresponding port output byte for
byte. Of the port's 5,976 unequal ordinary calls, 1,059 changed only
the reported size of an iterator or its buffer. There were 19 changes
in exception behavior, including four in `fftfreq`, four in `histogram`,
seven in `histogram_bin_edges` and two each in `inv` and `solve`.
These are included in the totals above. The check also repeated the
residual calculations and the comparison of NaN bits.

## Additional numerical checks

An [independent inspection](https://github.com/notaustindaniels/rustynumpy/actions/runs/52436637555/job/162209242904)
evaluated the exceptional spectra at 60 and 120 decimal digits. All nine
condition numbers that were finite in the recordings and infinite in
the port came from rank-one matrices of ones. The smallest singular
value is zero. In a separate nearly singular complex matrix, the
1-norm condition number was about `3.54e17` at both higher precisions,
`4.20e17` in the recording and `4.06e17` here.

For a 7-by-9 unsigned integer input the smallest singular value was
about 3.54 and the largest about `4.26e19`, also after conversion to
binary64. The recording gave 13.42 for the smaller one and the port
gave 257.96. The absolute errors divided by the largest singular
value were below `6e-18` on both sides. All twelve changed determinant,
log determinant, inverse and solve cases with nonfinite inputs contained
NaN. For the three private QR calls differing only in modified buffers
the largest absolute change was below `4.45e-16`.

The [small factorization check](https://github.com/notaustindaniels/rustynumpy/actions/runs/52439691965)
compared all 2,102 recorded LU and Cholesky factorizations at their
original x86 instruction levels. The same seed regenerated 102
different input buffers and there were 62 changes to LAPACK's
`info` status. The check then supplied the exact original buffers
to Rust. Of the 59 status differences that remained, 12 had nonfinite
inputs. For the other 47 the smallest singular value (LU) or magnitude
of the lowest eigenvalue (Cholesky), divided by the spectral norm,
was at most the matrix order times machine epsilon for the input type.
This measurement describes how close the matrices are to singularity.
All status differences remain in the strict results.

In all 535 differing [BLAS records](https://github.com/notaustindaniels/rustynumpy/actions/runs/52439373076/job/162218332612)
only output fields changed. The finite component differences scaled
by the larger magnitude or one were at most `3.58e-7` in single
precision and `1e-15` in double precision. Other component differences
were confined to signs of zero and NaN signs or payloads.

### Private complex fallbacks

The complex fallback driver stores checksums of groups of 256 elements.
The [element comparison](https://github.com/notaustindaniels/rustynumpy/actions/runs/52437760333)
verified the original checksums against NumPy's fallback C source. Out of
653,148 elements, 4,677 results and 3,666 sets of flags differed. In
particular, the replay adapter for `npy_cpow` called the raw logarithmic
power kernel without the handling of zeros and small integral exponents
that the ordinary Rust ufunc and C API already applied.

[Using the same power rules](https://github.com/notaustindaniels/rustynumpy/actions/runs/52438633245)
reduced those figures to 2,743 values and 2,709 sets of flags. The
same 51 kernel records still differed. Finite component differences
above `1e-5` scaled were confined to the fallback complex square root.
NumPy's old C fallback rescales only one component after reducing large
inputs. The Rust implementation rescales both and handles tiny inputs
that underflow in the C formula. The private Rust functions also follow
C99 rules for some nonfinite values where the C fallback differs.
Both standard Linux and macOS builds use the system math library for
these elementary functions.

## Interpreting results

Several generators build matrices with previous floating-point results or
pass uninitialized output arrays to reductions. Re-running them with the
same seed can give different *inputs*. For stateless operations the runner
retains the original callback, reconstructs the recorded memory blocks and
views and issues additional calls when the original input is absent. It
uses a callback only when the binding is unambiguous. The original encoder
must still reproduce all the input fields. New cases from the generators
are retained, even when they were absent from the recording.

The type resolver tables store integer indices into a per-file dictionary.
Compare the outcomes they refer to, since one extra error can renumber all
later rows. Identify the equivalence classes in the dtype generator by their
first member for the same reason. Neither transformation applies any
tolerance to the data or changes the saved results.

The Python text driver also checks the CPython 3.13 primitives used by
the extension. Its NumPyOS_ascii_strtod vectors go through the Rust parser.
The private complex fallback tests exercise rnp-math's msun kernels,
including the floating-point flags. These can differ from the fallback
built from the NumPy C source, even when the default Linux libm paths agree.

The BLAS and LAPACK drivers include private building blocks that are not
part of the Python or C interfaces. Some routines store only selected rows
of a result or the result of a sequence of factorizations. In particular,
compare spectra, vector signs, ordering and scaling before ascribing a
matrix discrepancy to a kernel. For the multishift tests, use the saved
matrices and shifts. A search for a seed that produces a given deflation
pattern need not terminate on another machine. The rounding driver also
records which instruction sets are available.
