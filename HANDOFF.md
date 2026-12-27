# Handoff

State of 27 December 2026. Start here to go on with the project; everything else is linked from this file.

## The goal

"Port NumPy to Rust." This is what it was taken to mean:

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

**Python package.** 48,220 of the 50,396 tests that pass with NumPy pass here, too (95.68 %). The others are about what
is left out on purpose, nearly all of them (2,148) about a private module with NumPy's vector instructions.
[COMPATIBILITY.md](docs/COMPATIBILITY.md) lists them by file, and [DEVIATIONS.md](docs/DEVIATIONS.md) says what differs
from NumPy on purpose.

| System | NumPy's tests that pass |
| --- | --- |
| Linux, x86-64 (the same share with CPython 3.12, 3.13 and 3.14) | 95.68 % |
| Linux, Arm | 95.65 % |
| macOS, Apple's processors | 95.62 % |
| Windows, x86-64 | 94.31 % |

**Rust library.** It has 444 of the 498 public names of NumPy's main module, and all of `fft`, `random`, `strings` and
`emath`. `tools/rust_names.py` lists what is missing. Most of that only makes sense in Python.

**Speed.** On average 0.91 times the time that NumPy takes, and 0.96 on processors with AVX-512; the
[README](README.md#speed) has the details.

**Checks.** 2,751 tests of the Rust code, 643 recorded comparisons with NumPy, random programs in 29 areas, 241 programs
that try to damage the memory, and Miri and the address sanitizer for the unsafe code. All of them pass.

**Branches.** Everything is on `main`. It was written on `claude/gallant-cannon-xvb8m1`, which has the same content.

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

GitHub runs two workflows. `CI` starts with every push to `main` or by hand, and takes about 40 minutes of machine time
in all. `Other systems` has to be started by hand, under "Actions" on the page of the repository: it builds the package
on a Mac, on Windows and on Linux with an Arm processor, and runs the tests of the Rust code and those of NumPy there.
While a repository is private, GitHub charges for the minutes, and several times as much for those of a Mac.

## What is next

In the order in which I would do it:

1. **Run `Other systems` again.** The last correction for Macs, in `crates/rnp-linalg/src/blas/level3.rs`, has been
   tested in an emulator only.
2. **Publish it.** `cargo package` works for all crates, and maturin builds the wheels. Accounts at PyPI and crates.io
   are needed, and a workflow that builds wheels for each system.
3. **Replay the recorded calls of the other branch** (see below), and delete that branch then.
4. **Functions that are slow in comparison on processors with AVX-512:** `tan`, `arcsin`, `arctan2`, `cbrt`, `expm1`,
   `log1p` and `power` take 5 to 30 times as long as NumPy, which has a library of Intel for them.
5. **Weaknesses that NumPy has as well.** The bytes of an array that contains references can be changed through a
   `memoryview` or DLPack. An object array that contains itself is never released, since arrays do not take part in
   Python's search for cycles. `nditer` with buffers keeps references that it was given after an error. Python code that
   a ufunc made by `np.frompyfunc` calls can replace the element that it was given. In linear algebra, only the buffers
   for the matrices are checked: if there is no memory for the smaller work arrays, the process ends.
6. **Only if somebody needs it,** since each of these is a project of its own: the C API, without which SciPy, pandas
   and matplotlib cannot use these arrays; f2py; a `longdouble` that is longer than a `double`.

Not tested so far: Macs with Intel processors, 32-bit systems, Linux with musl, Python without the GIL, and other
versions of Python than 3.13 anywhere but on Linux with x86 processors.

### The other branch

NumPy was ported twice at the same time, here and on `claude/affectionate-cannon-uylwrt`, by two sessions that did not
know of each other. Only this one goes on. That branch has its own notes in its `docs/HANDOVER.md`, and one thing that
is still worth taking: `crates/*/tests/golden/*.jsonl.gz` has 855,978 calls with the results of NumPy 2.5.3, which do
not depend on its code. A program that replays them with this port has not been written. Its `tools/fuzz` and its list
of NumPy's mistakes (section 11 of its `docs/ARCHITECTURE.md`) have been tried here already.

## Key decisions

* **Keep NumPy's Python files, and replace only what is compiled.** They define most of the behaviour, and NumPy's tests
  can run unchanged. They are generated by `tools/vendor_numpy.py`: change the list in there, never the files.
* **The package is called `rustynumpy`,** so that it can be installed next to NumPy and compared with it. With the Cargo
  feature `as-numpy` it is `numpy`.
* **The engine does not know Python.** So the Rust library is not a wrapper around Python, and the extension stays a
  thin layer that translates arguments, errors and objects.
* **No C API.** It has several hundred functions, and would fix the layout of all objects in memory to that of NumPy.
* **The same digits as NumPy where that is possible.** The mathematical functions are those of the system's C library,
  in the versions that NumPy uses. On processors with AVX-512, NumPy has other ones, whose last digits differ; the port
  gives the same result on all processors instead.
* **BLAS, LAPACK and FFT are written in Rust,** so that no other compiler or library is needed. Linear algebra agrees
  with NumPy up to rounding.
* **`longdouble` is a `double`,** as with NumPy on Windows and on Macs with Apple's processors, because Rust has no
  longer type.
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
  tests. `--memory 10` runs these, too; the 48,220 above include them.
* **`PySlice::new` of PyO3 0.30.1** never releases its three numbers. The extension has a function of its own.
* **Working side by side without merging.** Two ports at once cost far more than one. And a change of 31 files, with
  which classes of arrays saw every copy that a function makes for itself, was in conflict with 17 files on the day it
  was written. Others had solved most of it in another way by then, so only its tests were taken over; what is left of
  the difference is in [DEVIATIONS.md](docs/DEVIATIONS.md#python). Merge small changes early.
