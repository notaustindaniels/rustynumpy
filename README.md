# rustynumpy

**This port is unfinished.** The [build installed as `numpy`](docs/DOWNSTREAM.md#try-the-three-packages-without-a-numpy-wheel)
runs unmodified SciPy, pandas and matplotlib wheels from PyPI.
Across [36 comparisons](docs/DOWNSTREAM.md#measured-compatibility)
on Linux x86-64, Linux Arm64 and Apple Silicon with CPython 3.12–3.14,
the port retained all **3,732,310 ordinary passes** from NumPy 2.5.3.
Of 4,103,357 outcomes, 4,103,350 matched. All seven changes involved
tests marked as expected failures on Apple Silicon. Five passed only
with NumPy and two only with the port. See the results for
[Python 3.13](docs/DOWNSTREAM.md#cpython-313) and
[Python 3.12 and 3.14](docs/DOWNSTREAM.md#other-cpython-versions).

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

The port retained every ordinary and unexpected pass from NumPy 2.5.3
on all four platforms. The [Linux x86-64](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756696478)
and [other platform](https://github.com/notaustindaniels/rustynumpy/actions/runs/52761777342)
comparisons used the upstream wheel on the same runner as the port.
The [per-file report](docs/COMPATIBILITY.md) covers the first row.

| Platform | Package | Ordinary passes retained | SIMD passes included |
| --- | --- | ---: | ---: |
| Linux x86-64 | [`rustynumpy`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52754011772/job/163277825797) | 51,475 of 51,475 | 2,148 |
| Linux x86-64 | [`numpy`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52754011772/job/163277825694) | 51,475 of 51,475 | 2,148 |
| Linux Arm64 | [`rustynumpy`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756681853/job/163286821049) | 48,526 of 48,526 | 739 |
| Apple Silicon | [`rustynumpy`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756681853/job/163286821651) | 49,172 of 49,172 | 739 |
| Windows x86-64 | [`rustynumpy`](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756681853/job/163286821493) | 49,752 of 49,752 | 1,444 |

The [comparison by test ID](https://github.com/notaustindaniels/rustynumpy/actions/runs/52756850792)
confirmed seven new dtype passes and 2,148 new SIMD passes on Linux
x86-64. Both package names also retained all 971 f2py passes.
The available CPU targets affect how many tests run. Some cases
the upstream wheel skipped or failed [passed on the port](HANDOFF.md#what-is-done).

Passing these tests still leaves [known differences](docs/DEVIATIONS.md)
and [byte-level differences in recorded calls](docs/REPLAY.md#current-replay).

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

The [full NumPy comparisons](HANDOFF.md#what-is-done) above used
CPython 3.13. The installed wheels also ran six upstream files on
CPython 3.12 and 3.14 on all four platforms.

### Speed

The [installed wheels](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764568964)
ran about as fast as NumPy 2.5.3 overall on Linux x86-64 and Apple
Silicon. On Windows the port was 11.5% faster. On Linux Arm64 it
took 4.2% longer. Sorting, searching, indexing and random generation
were faster on all four hosts. Small arrays had more overhead.

**Above 1× means rustynumpy is faster.** At 2× a call takes half as long.
The last row counts statements. Large gains on a few operations can
raise the average even when most statements run more slowly.

| Workload | Statements | Linux x86-64 | Linux Arm64 | Apple Silicon | Windows x86-64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All statements | 545 | **1.004×** | **0.960×** | **0.991×** | **1.115×** |
| Small arrays and call overhead | 70 | 0.87× | 0.79× | 0.84× | 0.83× |
| Elementwise functions | 119 | 0.68× | 0.85× | 0.91× | 1.11× |
| Reductions | 71 | 0.98× | 0.76× | 0.80× | 0.99× |
| Indexing | 38 | 1.33× | 1.16× | 1.56× | 1.33× |
| Array manipulation | 39 | 1.03× | 0.96× | 1.01× | 1.23× |
| Sorting and searching | 48 | 1.75× | 2.03× | 2.45× | 1.80× |
| Linear algebra | 58 | 0.99× | 0.79× | 0.58× | 0.83× |
| Fourier transforms and convolution | 14 | 1.25× | 0.98× | 0.84× | 1.52× |
| Random numbers | 26 | 1.59× | 1.39× | 1.31× | 1.58× |
| Other operations | 62 | 1.10× | 1.00× | 1.03× | 1.10× |
| Statements faster on the port | 545 | 242 | 166 | 216 | 264 |

The Linux runners used an [Intel Xeon Platinum 8573C with AVX-512](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764568964/job/163313582482)
and an [Arm Neoverse N2](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764568964/job/163313582477).
The other hosts used a [virtual Apple M1](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764568964/job/163313581959)
and an [AMD EPYC 9V74 with AVX2](https://github.com/notaustindaniels/rustynumpy/actions/runs/52764568964/job/163313582508).
These are measurements of particular machines. For example, on
the M1, linear algebra took 74% longer with the port. NumPy used
Apple Accelerate on that host and OpenBLAS on the others.

[`tools/benchmark.py`](tools/benchmark.py) alternates between the two
packages in one CPython 3.13 process and records each package's best time.
Each host ran the suite three times with one BLAS thread. The
[calculation from the twelve timing files](https://github.com/notaustindaniels/rustynumpy/actions/runs/52767944871)
uses the median of three speed ratios for each statement and the
geometric mean across statements. Each statement has equal weight.

For 10,000 `float32` values on the Xeon, a stable sort took 26 µs
with the port and 500 µs with NumPy. The outputs matched byte for byte.
On the same machine, `np.tan` took 116 µs with the port and 4 µs
with NumPy. For 2,546 of the 10,000 inputs, the tangent results differed
by at most two [units in the last place](docs/DEVIATIONS.md#numbers).

Use `np.lib.introspect.opt_func_info("^add$", "^float64$")` to see
which CPU target the installed build selected for double addition.
The [targets and signatures](docs/DEVIATIONS.md#private-simd-module)
depend on the build and the CPU. NumPy's private `_simd` test module
exposes individual vector instructions. Array expressions use the
engine's own kernels.

To repeat the measurement with both wheels installed, run
`python -P tools/benchmark.py`. For a source build, run
`python tools/dev.py build --profile release` and
`python tools/dev.py python tools/benchmark.py` with NumPy 2.5.3
installed. The script prints relative **times**, the reciprocal of
the speed ratios above.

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
of all public objects. [The SIMD comparison](tests/differential/simd.py)
checks all 807 operations on each enabled CPU target, including stored
bytes and floating-point flags. `tests/memory/run.py` exercises operations
that can change an array while other code is using it.

[Running the downstream suites](docs/DOWNSTREAM.md) explains how to compare SciPy,
pandas and matplotlib with both implementations, down to individual test IDs.

## Licence

BSD 3-Clause, like NumPy. This is a derived work of NumPy and of the libraries that it
contains, whose licences are in [LICENSES](LICENSES). It is not affiliated with or endorsed
by the NumPy project.
