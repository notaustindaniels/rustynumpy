# Handover, 26 December 2026

NumPy was ported to Rust twice at the same time, on this branch and on `claude/affectionate-cannon-uylwrt`, by two
sessions that did not know of each other. Only this one goes on; the other branch stays as it is. This file says what is
here, what is not finished, and what is worth taking from the other one, whose own notes are in its `docs/HANDOVER.md`.

## What is here

| | |
| --- | --- |
| `crates/rnp-*` | numeric kernels without arrays: math, sorting, FFT, linear algebra, random numbers, formatting of numbers, dates, text |
| `crates/rustynumpy-core` | the array engine without Python |
| `crates/rustynumpy-python`, `python/` | the extension that replaces NumPy's compiled modules, and NumPy's own Python files on top of it |
| `crates/rustynumpy` | the safe library for Rust |
| `tools`, `tests` | NumPy's test suite, comparisons with the real NumPy, speed, crash tests |

[ARCHITECTURE.md](ARCHITECTURE.md) explains the engine, [EXTENSION.md](EXTENSION.md) the extension,
[RUST_API.md](RUST_API.md) the rules of the library, and [DEVIATIONS.md](DEVIATIONS.md) what differs from NumPy on
purpose.

## How to work on it

```sh
python3 tools/dev.py build                      # the extension; --profile release for speed
python3 tools/numpy_tests.py prepare && python3 tools/numpy_tests.py run && python3 tools/numpy_tests.py compare
python3 tools/dev.py python tests/differential/compare.py cases          # recorded snippets
python3 tools/dev.py python tests/differential/compare.py fuzz ufuncs    # random programs; see `areas/`
python3 tools/dev.py python tests/memory/run.py                          # Python code that changes arrays in use
cargo test --workspace --exclude rustynumpy-python
```

The owner of the project wants the newest Rust: 1.101.0 at this time, which `rust-version` in `Cargo.toml` asks for.

GitHub runs two workflows. `CI` starts with every push to `main`, and takes less than an hour of machine time in all.
`Other systems` has to be started by hand, under "Actions" on the page of the repository: it builds the package on a
Mac, on Windows and on Linux with an Arm processor, and runs the tests of the Rust code and those of NumPy there. As
long as the repository is private, GitHub charges for the minutes, and several times as much for those of a Mac.

There, NumPy's tests run on Ubuntu 24.04. Ubuntu 26.04 has a second C library for newer processors (`amd64v3`), whose
`cbrt` can be wrong by 3 units in the last place. `test_validate_transcendentals` allows 2, and so it fails with that
library, as it does with NumPy itself on processors without AVX-512.

Most of what goes wrong on these systems also does on Linux, in an emulator: with Wine, or with QEMU after building for
`aarch64-unknown-linux-gnu`. With `RUSTFLAGS="-C target-cpu=apple-m1"`, the compiler does what it does on a Mac. It then
divides in some places before it is known whether the result is needed, which must not lead to a warning; `opaque` in
`crates/rnp-math/src/libm.rs` prevents it.

`cargo check` does not find everything that a build of the extension does (constants in generic functions), and some
errors only show with `--profile release`. So build both before a change counts as done.

## Rules for the extension that are easy to break

* Python code can run in most operations: `__float__`, `__index__`, `__array_finalize__`, `__buffer__`, destructors. It
  can resize the array in use, or change its shape or dtype. NumPy crashes then. Here, arrays keep their old memory while
  a call is running or somebody can know the address (`array/storage.rs`, `support/calls.rs`).
* Look at an array once, after the last Python code has run (`Checked`), and read an element with a reference right
  before it is used.
* Check an index whenever it is read. Another thread may have changed it since the last check.
* `Pinned` counts who remembers the address of an array. Whoever gives up such a reference has to go through it.

## What is not finished

* Known weaknesses that NumPy has as well. The bytes of an array that contains references can be changed through a
  `memoryview` or DLPack. An object array that contains itself is never released, since arrays do not take part in
  Python's search for cycles. `nditer` with buffers keeps references that it was given after an error. Python code
  that a ufunc made by `np.frompyfunc` calls can replace the element that it was given. In linear algebra, only the
  buffers for the matrices are checked: if there is no memory for the smaller work arrays, the process ends.
* Classes derived from `ndarray` do not see the copies that functions of the engine make (`__array_finalize__` is not
  called for them).
* Of the public names of NumPy, the Rust library lacks about 90. Most of them make sense in Python only. `argmax`,
  `argmin`, `ndim`, `shape` and `size` exist as methods; `matrix`, `memmap`, `vectorize` and `nditer` do not exist.
* Left out on purpose: the C API for compiled extensions such as SciPy or pandas, f2py, `_simd`, and a `longdouble` that
  is longer than a `double`.

## What to take from the other branch

* `tools/fuzz` makes random calls of all public functions and compares the results with NumPy. This port has been
  tested with it. The differences that are left are rounding in linear algebra and what
  [DEVIATIONS.md](DEVIATIONS.md) says.
* `crates/*/tests/golden/*.jsonl.gz`: 855,978 calls with the results of NumPy 2.5.3, which do not depend on its code. A
  program that replays them with this port has not been written.
* The mistakes of NumPy in section 11 of its `docs/ARCHITECTURE.md` have been tried here. In none of them, this port
  crashes, does not return, or reads memory that it must not.
