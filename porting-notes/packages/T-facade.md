# T-facade: the crate `rustynumpy`  (crates/rustynumpy, README, docs)

Everything else is merged when you start. Make the port usable and prove that it is complete.
1. **Facade**: `rustynumpy` re-exports the member crates under NumPy's module names (`np::linalg`, `np::fft`, `np::random`, `np::polynomial`, `np::ma`, `np::lib::{format, scimath, stride_tricks, recfunctions, ...}`, `np::strings`, `np::char`, `np::rec`, `np::testing`, `np::exceptions`, `np::dtypes`), the main namespace flat, `prelude`, constants, `show_config`/`show_runtime` equivalents, `NumpyVersion`, `info` (what is sensible).
   Cargo features `default = ["fft", "random", "polynomial", "ma"]`, `linalg` always (lib needs it). `docs/ownership.toml` + `tools/check_ownership.py --strict`: every one of the 1,303 public names is either reachable from the facade (compile-time test generated from the table: `crates/rustynumpy/tests/names.rs`) or listed as "not applicable" with a reason.
2. **Documentation**: crate-level guide (arrays, dtypes, broadcasting, indexing macros, ufuncs, errors, threads), doc examples that run, `missing_docs = "warn"` for the workspace with zero warnings: write the missing item docs. README: what works, how it was checked, how to use it from Rust and from Python, honest list of limits (f2py, C API for extensions, typing stubs, BLAS last bits, platforms tested). Keep the licence notes.
3. **Examples**: `crates/rustynumpy/examples/` with five short programs people really write with NumPy (statistics of a CSV file, least squares fit, image filter with stride tricks, random walk, FFT spectrum), each checked against the same Python script's output in a test.
4. **Commands**: every command that README.md and docs/*.md name works as written, from a fresh clone (`git worktree` in the scratchpad) with only Rust 1.101.0 and Python 3.13 installed. Do NOT add CI workflows (`.github/`): nobody asked for them; the coordinator offers them to the user.
5. **Clean-up**: remove the silenced `[workspace.lints.cargo]` unused-dependency warnings, rename test files `k_*.rs`/`f_*.rs`/`w_*.rs` by topic, remove leftovers (stub text "not ported yet", dead code, `allow(dead_code)`), `cargo tree -d`, metadata of the crates checked with `cargo package --list` and `cargo publish --dry-run --no-verify` (never publish anything).
6. Whole-workspace check: all tests in debug and with `--release` (what users build; LLVM vectorises more there, which has produced false floating point warnings before) at each CPU level (`RUSTYNUMPY_CPU=base|v2|v3|v4`); report totals and times, fix what fails.

## Open points found before you start
* Error state: only `errstate::{current, set, with, ignoring}` exist. Add NumPy's names with NumPy's checks and messages: `errstate` (a guard or a builder with `all divide over under invalid call`), `seterr`, `geterr`, `seterrcall`,
  `geterrcall`, `setbufsize`, `getbufsize`.
* The README says "under construction" and has a table of what is there: rewrite it. Lines for section 11 of docs/ARCHITECTURE.md that engineers asked for: `$S/bin/debts.py | grep -i "section 11"` ($S = /tmp/claude-0/s/451962231063/scratchpad);
  check each against real NumPy before you write it down.
* `$S/bin/targets.sh DIR` checks the workspace for ARM Linux, Windows and macOS.
