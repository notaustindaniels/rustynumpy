# rustynumpy

[NumPy](https://numpy.org) 2.5.3, ported to Rust. There are two products:

1. **A Rust library.** Everything `numpy` offers, whether NumPy implements it in C, C++, Cython, Fortran or
   Python, as Rust crates that need no Python.
2. **A Python extension** on top of that library, which takes the place of NumPy's compiled modules. NumPy's own
   test suite then runs against the port and judges it.

The yardstick is what NumPy does, down to dtypes, memory layouts, rounding, warnings and error messages.

## State: under construction

| | |
| --- | --- |
| There | dtypes, promotion and casts; creating, viewing, indexing, joining and rearranging arrays; the ufunc engine with reductions, accumulations, `at` and generalised ufuncs; the loops for arithmetic, mathematics, comparisons, logic and bits; sorting, searching and counting; matrix products; printing; `.npy` and `.npz` files; BLAS and all LAPACK routines NumPy uses; the kernels of FFTs, bit generators and random distributions |
| There for Python | dtype objects, the basics of `ndarray`, `numpy.random` |
| In progress | statistics, strings, dates, Python objects as elements, iterators, `einsum`, text files, `linalg`, `fft`, `lib`, `ma`; scalars, ufunc objects and indexing for Python |
| Next | `polynomial`, the public functions of `random` for Rust, the rest of `lib` |
| Not working yet | `import numpy` with the published state of the extension, and `use rustynumpy as np;`: the crate `rustynumpy`, which will re-export everything, is still empty |

Out of scope are `f2py`, NumPy's C API for other compiled extensions, and type stubs.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the design and lists in section 11 where the port differs from
NumPy on purpose.

## Building and testing

Rust 1.101.0 or newer is required; with `rustup`, `rust-toolchain.toml` selects it.

```sh
cargo test -p rustynumpy-core -p rustynumpy-math -p rustynumpy-linalg -p rustynumpy-fft -p rustynumpy-random
```

These tests need no Python. They replay more than 360,000 cases that were recorded from the real NumPy 2.5.3.
Results are compared bit by bit, with a small tolerance only for functions that NumPy takes from the platform's C
library and for linear algebra.
[docs/TESTING.md](docs/TESTING.md) describes how to record more.

The Python extension needs an interpreter with NumPy 2.5.3, whose Python files it uses:

```sh
cargo build --release -p rustynumpy-python
python tools/python/assemble.py              # puts a `numpy` package that runs on Rust into build/python
python -m pytest crates/python/tests         # compares the extension with the installed NumPy
```

`tools/acceptance/run.py` runs NumPy's test suite, 48,596 tests, and compares the outcome of each with that of the
real NumPy. `tools/fuzz/run.py` does the same with random calls, and `tools/bench/run.py` compares speed.

## License

BSD-3-Clause, like NumPy. The port is derived from NumPy's sources; [LICENSE](LICENSE) and [LICENSES](LICENSES)
hold the notices of NumPy and of the libraries it bundles.
