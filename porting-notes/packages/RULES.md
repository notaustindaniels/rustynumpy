# Rules for every engineer on rustynumpy

rustynumpy ports NumPy 2.5.3 to Rust: first a pure Rust library, then a Python extension on
top of it that NumPy's own test suite will judge. The reference is NumPy's *behaviour*: results,
dtypes, memory layouts, error types and messages.

## Paths
* S = /tmp/claude-0/s/451962231063/scratchpad   (scratch space; put temporary files in $S/tmp/<your package>/)
* NumPy source: $S/ref/numpy-2.5.3/numpy  (read only. This is 2.5.3: read it, do not rely on memory of older versions)
* Real NumPy 2.5.3 for reference values: $S/pyenv/bin/python
* Rust 1.101.0 is the minimum version (`rust-version`, `rust-toolchain.toml`) and what `$S/bin/cargo` uses. Everything stable up to it may be used. Never go back to 1.100.x, and do not change the pins.
* Contract: docs/ARCHITECTURE.md in the repository. Read it first. Your package text wins where they differ.
* Package texts name functions, options and messages partly from memory: where a text and NumPy's source or behaviour differ, NumPy is right.

## Your worktree
* You are in your own git worktree. Your task names a setup command (`setup.py`): run it first. (If it names none:
  `git reset --hard full && git merge -q --no-edit claude/affectionate-cannon-uylwrt`.)
* The local branch `full` holds the integrated state, with everybody's history; it moves while you work. To get what was merged
  since: `git merge full`. Do that before your final tests, and never rebase or squash: others build on your commits.
  Once is enough: if `full` moves again while your final tests run, do not merge and test again, hand over. The integrator merges and tests what came in between.
* The shell may start in another directory on every call: use `cd <your worktree> && ...` or absolute paths,
  and never edit files under /home/user/rustynumpy itself unless your worktree is that directory's child.
* Commit on your own branch, early and often. Never push, never touch other branches, never open pull requests.
  End every commit message with these two lines:
  Claude-Session: https://claude.ai/code/session_01S4nnEFReEJM4TVDHfgtkjL
  Do not write model names, personal names or email addresses anywhere else.
* You own the files your package names, and may add files below its directories. All `mod` lines, re-exports and
  Cargo.toml edges already exist. Do not edit files owned by others except to fix a real bug (small, with a
  test, listed in your report as a shared fix).

## The machine
* 4 cores and 15 GB shared by about fifteen engineers, so builds are the bottleneck. Run cargo ONLY as `$S/bin/cargo`
  (a queue: long builds and test runs, two at a time; a lane for commands that took less than 30 seconds the last times, so run the test you need and not all of them; one for `check`, `clippy` and `doc`; two for Miri); it accepts the same arguments. If it seems to
  hang it is waiting for a slot: set a longer timeout (up to 600000 ms), and do not start a second build meanwhile.
* Do as much as you can per build: write a whole module, `check` it, then test. Name the package and the test binary
  (`-p rustynumpy-core --test casting some_filter`), never `--workspace`. Think and read while a build runs in the background.
* Heavy experiments (fuzzing, Miri, sanitizers, benchmarks) hold everybody up: limit each to about three minutes of CPU, one
  at a time, and all of them together to about twenty minutes. Miri always gets a test filter and small inputs (it is stopped with SIGXCPU after 5 minutes of CPU time; use `cfg!(miri)`,
  no golden files), with one shared `--target-dir target/miri`.
* Build and test for this machine only (x86-64 Linux). Other targets and `-Zbuild-std` are checked for all crates together at the end.
* If the package changes what Python code sees: `$S/bin/accept PATH...` (NumPy's own tests) and then `$S/bin/fuzz --only NAME` (random calls compared with real NumPy; docs/TESTING.md, last section). Reviewers: run both for
  the functions of the package; every difference that belongs to it is a defect.
* No release builds except to measure speed. `--profile fastrel` is the optimised profile for heavy tests.
* Never use /dev/null as an output file (`-o /dev/null`): we run as root and that destroys the device.
* Never run `cargo clean`, `pkill`, `killall` or anything that touches other engineers' processes or trees.
* No network access is needed. No new third-party crates.

## Porting
1. Read the NumPy source of what you port, plus its tests, before writing. Port the algorithm, not your memory of it.
   Start each file with a one-line `//!` note naming the NumPy files it ports.
2. Behaviour first, then idiomatic Rust: collapse C templates and macros into generics; no transliterated
   reference counting or `goto`. Keep files below about 1500 lines; split by topic.
3. No `todo!()`, no silently ignored arguments, no fallback that returns plausible but wrong data, no stubs left
   behind. If something truly cannot be done, return an error that says so and list it in your report.
4. Floating point: same operations in the same order as NumPy. No implicit FMA (`mul_add`) and no reassociation
   unless NumPy does it.
5. Integer arithmetic that wraps in C must use wrapping operations: debug builds panic on overflow. Sizes come from
   users: use checked arithmetic.
6. Memory safety for every input of a safe function. `unsafe` blocks that are not obvious get `// SAFETY:`.
7. Never use Rust's `Display`, `parse` or `char` predicates where NumPy uses Python's text rules: use
   `core::pytext` and `core::strings::unicode`.
8. Every public item has a short doc comment in your own words (never paste NumPy docstrings).
9. Comments explain why, not what. No history, no names, no "TODO".
10. `cargo fmt`; no compiler warnings and no clippy warnings in your files.

## Testing: this is what makes the port trustworthy
* NumPy's own tests of what you port are your specification: read them and turn every behaviour they check into golden cases.
* Tests must be able to fail. Expected values come from real NumPy 2.5.3 (or from Python itself, or from NumPy's test
  files), never from running our own code.
* Golden tests: `tools/golden/gen_<topic>.py` imports `golden` (tools/golden/golden.py) *before* numpy, calls real
  NumPy and writes `crates/<crate>/tests/golden/<topic>.jsonl.gz` (aim for < 500 KiB, hard limit 1 MiB per file;
  seeded and reproducible). Tests that replay it live in one or two test binaries per package, named after the topic
  (`crates/core/tests/casting.rs`; more files as modules in `crates/core/tests/casting/`), never in `#[cfg(test)]` modules,
  because testkit links the normal build of core.
* Array functions use `Golden.case` and `run_golden!`: see docs/TESTING.md.
* Kernels (code that knows no arrays) use `golden.write_records` / `golden.raw` and `rustynumpy_testkit::raw`
  (`golden_records!`, `raw::vec`, `raw::one`, `Ulp`, `Checker`).
* Cover every type, option, edge value (0, -0.0, inf, nan, min/max, subnormals, empty, one element, sizes around
  every threshold in the algorithm) and every error path, with randomised inputs from a fixed seed on top.
* Compare exactly. Allow an error in ULPs only where the platform libm or an iterative algorithm is involved,
  with the smallest bound that holds, and say why in a comment.
* Never delete, ignore or loosen a failing test to get green. If you think a test is wrong, show what NumPy does.
* If NumPy itself has a bug, reproduce its behaviour and say so in a comment. Two exceptions, where the port does the right thing and your report asks for
  a line in section 11 of docs/ARCHITECTURE.md: it is memory-unsafe, or it returns garbage (e.g. `np.isnan(x, out=y[::2])` gives answers of other elements).

## Finishing
* All tests of your package pass (say exactly which commands you ran), `$S/bin/cargo fmt --check` is clean, the tree is
  committed. Then delete your worktree's `target` directory.
* Report honestly: what is done, what is missing, which tests fail and why. An honest gap is fine; a hidden one is not.
