# rustynumpy

**This port is unfinished.** The [build installed as `numpy`](docs/DOWNSTREAM.md#try-the-three-packages-without-a-numpy-wheel)
runs unmodified SciPy, pandas and matplotlib wheels from PyPI.
In [two clean installation profiles](docs/DOWNSTREAM.md#measured-compatibility)
using CPython 3.13 on Linux x86-64, Linux Arm64 and Apple Silicon,
all 2,100,727 test outcomes matched NumPy 2.5.3. On Apple Silicon,
[a SciPy filter test and a matplotlib signal test](docs/DOWNSTREAM.md#other-cpython-versions)
varied with the Python version and how pytest collected the tests.
Both projects mark these tests as expected failures. The port
retained every ordinary pass on all three platforms.

Installing `rustynumpy` under its own name leaves the three packages
using their existing NumPy installation.

rustynumpy runs [NumPy](https://numpy.org)'s Python files on a Rust implementation
of its compiled core. The same engine is available as a library for Rust programs.

## For Python

To try the current checkout, follow [Building](#building). You can keep NumPy installed alongside it.

```python
import rustynumpy as np

a = np.arange(12).reshape(3, 4)
np.linalg.svd(a @ a.T)
```

The Python package aims to match NumPy's functions, dtypes, memory layouts, warnings
and error messages. In the Linux x86-64 comparison, 49,323 of 51,478 tests that
passed on NumPy also passed here, including all 971 passing f2py cases. Most of the gap concerns a private
module with NumPy's vector instructions.
[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) has the numbers for each file, and
[docs/DEVIATIONS.md](docs/DEVIATIONS.md) says what is different on purpose.

### Compiled extensions

[Testing compiled consumers](docs/DOWNSTREAM.md) gives per-platform
results for SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2, including
shared failures and changes in unexpected passes on hosted macOS.
It also explains how to repeat the comparison with one NumPy implementation
visible at a time. Untested native callers can still crash the interpreter.

The headers are in `np.get_include()`. Builds also include Cython declarations,
the random and math archives, and f2py. The side-by-side package installs
`rustynumpy-config` and `rustynumpy-f2py`. Use the build named `numpy` to run
third-party wheels that import `numpy`.

NumPy's tests have been run with CPython 3.12, 3.13 and 3.14 on 64-bit Linux with x86
processors, and with CPython 3.13 on Windows, on macOS with Apple's processors, and on Linux
with Arm processors.

### Speed

This is how long the port takes in relation to NumPy for the 545 statements of
`tools/benchmark.py`, on a server with an Intel Xeon processor. Below 1, the port is faster.
The second row is for processors without AVX-512, which those of most computers are.

| | all | small arrays | ufuncs | reductions | indexing | manipulation | sorting | linear algebra | FFT | random numbers | others |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| with AVX-512 | 0.96 | 1.12 | 1.35 | 0.98 | 0.74 | 0.94 | 0.57 | 1.02 | 0.83 | 0.64 | 0.87 |
| without | 0.91 | 1.12 | 0.99 | 0.98 | 0.75 | 0.97 | 0.56 | 1.13 | 0.82 | 0.63 | 0.87 |

These are averages, and single functions differ a lot. With AVX-512, NumPy has a library of
Intel for `tan`, `arcsin`, `arctan2`, `cbrt`, `expm1`, `log1p` and `power`. The port takes 5 to
30 times as long for these.

## For Rust

```rust
use rustynumpy as np;

fn main() -> np::Result<()> {
    let a = np::arange(12)?.reshape((3, 4))?;
    let b = &a * 0.5 + 1;
    println!("{}", b.mean(np::axis(0).keepdims(true))?); // [[3.  3.5 4.  4.5]]
    Ok(())
}
```

The crate has the functions of NumPy in safe Rust, with the same dtypes, results and error
messages, and does not need Python. Its [README](crates/rustynumpy/README.md) shows how to
use the library. To follow the development branch, add this dependency.

```toml
[dependencies]
rustynumpy = { git = "https://github.com/notaustindaniels/rustynumpy" }
```

## Building

You need Rust 1.101 or newer and Python 3.12 or newer.

```sh
pip install .                         # needs no other tools
```

To work on the code:

```sh
python tools/dev.py build             # compiles the extension module into python/rustynumpy
python tools/dev.py python -c "import rustynumpy as np; print(np.arange(3))"
```

## Layout

| | |
| --- | --- |
| `crates/rnp-*` | numeric kernels without arrays: mathematics, sorting, FFTs, BLAS and LAPACK, random numbers, printing and parsing numbers, dates, text |
| `crates/rustynumpy-core` | the array engine: dtypes, casts, iteration, ufuncs, indexing, `einsum`, ... It knows nothing of Python |
| `crates/rustynumpy-python` | the extension module with `ndarray`, `dtype`, scalars and ufuncs for CPython |
| `crates/rustynumpy` | the library for Rust programs |
| `python/rustynumpy` | NumPy's Python files, with few changes ([VENDORED.md](python/rustynumpy/VENDORED.md)) |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the design,
[docs/EXTENSION.md](docs/EXTENSION.md) how the extension is written, and
[docs/RUST_API.md](docs/RUST_API.md) how the Rust library is.
[HANDOFF.md](HANDOFF.md) says what is done, what comes next, and why things are as they are.
The [package checks](.github/workflows/release.yml) build and test the source archive, wheels and Rust crates.

## Tests

```sh
cargo test --workspace --exclude rustynumpy-python      # the Rust code by itself
python tools/numpy_tests.py prepare                     # creates NumPy's tests from its source
python tools/numpy_tests.py run                         # runs them, in about two minutes
python tools/numpy_tests.py compare                     # why tests fail that pass with NumPy
```

With NumPy 2.5.3 installed, `tests/differential/compare.py` runs the same code with both
packages and reports every difference, for code that you type, that was wrong once, or that
it makes up. `tests/differential/objects.py` compares the names, signatures and documentation
of all public objects, and `tools/benchmark.py` the speed. `tests/memory/run.py` runs programs
that change arrays while an operation uses them, which must not harm the memory of anybody.

[Running the downstream suites](docs/DOWNSTREAM.md) explains how to compare SciPy,
pandas and matplotlib with both implementations, down to individual test IDs.

## Licence

BSD 3-Clause, like NumPy. This is a derived work of NumPy and of the libraries that it
contains, whose licences are in [LICENSES](LICENSES). It is not affiliated with or endorsed
by the NumPy project.
