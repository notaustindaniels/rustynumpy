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
python tools/numpy_tests.py prepare --package numpy --directory build/port/numpy
python tools/replay_golden.py run --port build/port
```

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
