# Replaying the recorded calls

The fixtures on `claude/affectionate-cannon-uylwrt` are separate from the
smaller differential suite in this branch. The replay reads only the pinned
test data and Python drivers. It checks their combined SHA-256 before use.
The other implementation is never built or imported.

Use Linux x86-64 and CPython 3.13. The recording format for extended precision
assumes 16-byte aligned elements. Build as `numpy` as described in
[the consumer guide](DOWNSTREAM.md). Include NumPy's own test data in the
generated tree. Use a separate output directory for each implementation.

```sh
git fetch --no-tags --depth=1 origin fb1ebaea404eac9e1474e0f8cf68f85e3011c38b
python tools/replay_golden.py prepare
python tools/dev.py build --features as-numpy,replay --package-dir build/port/numpy
python tools/numpy_tests.py prepare --package numpy --directory build/port/numpy
python tools/replay_golden.py run --port build/port
```

Only this test build includes the `replay` feature. It makes private calendar
and dtype metadata routines available to the drivers. The datetime conversions
and ISO operations go through the public C slots used by other packages.

Use `--driver testkit_selftest` for one driver, or `--reference` in place of
`--port build/port` to check the environment with the NumPy wheel. The replay
runs one process at a time and leaves the originals unchanged. For each
driver the comparison checks the original callbacks with the same seeds.
For regular calls the input key includes the operation, positional and
keyword arguments, buffers, aliasing, alignment and strides. The output
includes exception details, warnings, writes to arguments and result views.

`summary.json` records the counts by topic. The compressed differences file
lists topic, zero-based record number, classification, operation and changed
fields. The complete new records and process logs are in separate directories.

* `match` and `different` have exactly the recorded inputs.
* `unmatched_input` indicates the driver did not recreate the recorded input.
  A different output with a different input cannot demonstrate a regression.
* `kernel_match` requires equality of a complete kernel vector or digest.
  `kernel_difference` does not distinguish changed inputs from changed results.
* `missing` counts every record without an adapter output. Crashes, timeouts
  and unexpected extra calls are visible even if other drivers completed.

This is a stricter, byte-level comparison than the original branch's numerical
tolerances. A nonzero exit means there are discrepancies or incomplete calls
to examine. It does not change the comparison of the downstream suites.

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
