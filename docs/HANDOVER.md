# Handover, 26 December 2026

NumPy was ported to Rust twice at the same time, on this branch and on `claude/gallant-cannon-xvb8m1`, by two sessions
that did not know of each other. Only one of them goes on. This file says what this branch has, what was still being
written, and what is worth taking from it.

## What is here

| | |
| --- | --- |
| `crates/core` | the array engine without Python: dtypes, casts, ufuncs with kernels for four CPU levels, reductions, indexing, sorting, building and joining arrays, products, strings, `.npy` and `.npz`, printing, `nditer`, objects |
| `crates/math`, `testkit` | half and complex numbers, dragon4; the harness for tests with recorded results |
| `crates/linalg`, `fft` | `numpy.linalg` with its LAPACK routines, and `numpy.fft`, both complete |
| `crates/random` | bit generators and distributions, without arrays |
| `crates/lib` | set operations, `vectorize`, statistics, nan functions, histograms, `pad` |
| `crates/python` | the extension that replaces NumPy's compiled modules, so that NumPy's own Python files run on it |

* **NumPy's own tests** (`tools/acceptance/run.py`): 32,355 of 48,596 do what they do with NumPy 2.5.3. Most of the
  others need the methods of `ndarray` (first row of the next table). With all unfinished packages joined, before their
  reviews, it was 47,236 on 26 December at 07:30 UTC.
* **Functions for Rust**: of 1,226 public functions, ufuncs and classes of NumPy, about 800 are here and 1,000 with the
  unfinished packages, counted by their names.
* **Tests of the Rust code**: 855,978 calls with the results of real NumPy in `crates/*/tests/golden`, see
  [TESTING.md](TESTING.md).
* It needs Rust 1.101.0 or newer, as the owner of the project wants it.

## What is not finished

Every package is one commit on top of `b8282e5`. They are parents of the commit that adds this file, so they
are on GitHub although no file here shows them. `git diff b8282e5 COMMIT` is what a package changes.

| Commit | Package | State |
| --- | --- | --- |
| `bd923548a` | methods, operators and indexing of `ndarray` for Python | in review |
| `c82ef2323` | `linalg` and `fft` for Python | being written |
| `a87b4ec2c` | `datetime64` and `timedelta64` | in review |
| `2fce302f6` | `StringDType`; based on `8f7c1f6`, conflicts with the object arrays in 11 files | being written |
| `ea3aa965e` | `loadtxt`, `genfromtxt`, `savetxt`, `fromregex` | being written |
| `103b16045` | `einsum`, `einsum_path` | being written |
| `aafd67f7b` | `Generator` and bit generators for Rust | in review |
| `26b1c2893` | `RandomState` for Rust | being written |
| `68d4d6eba` | masked arrays | in review |
| `55074cd73` | functions of masked arrays | reviewed, waits for the one above |
| `a30133849` | `numpy.ma.extras`, contains the two above | being written |
| `79aef32bf` | record arrays, `recfunctions`, masked records | being written |
| `1f5b61d10` | polynomial classes, power and Chebyshev series | being written |
| `1ec606016` | Legendre, Hermite and Laguerre series | in review |
| `20f796d33` | `poly1d`, `matrix`, `user_array` | in review |
| `ad0197d99` | `numpy.testing` | being written |
| `369fefaca` | `porting-notes/`: work orders, notes of the engineers, hints for merging, scripts | |

Not started: speed, a review of all `unsafe` code, the crate `rustynumpy` that joins the others, and its documentation.

## What another port can use

* **Recorded results of NumPy.** `crates/*/tests/golden/*.jsonl.gz` has one call per line: arguments with their memory
  layout, result, warnings or error. The generators are in `tools/golden`. They do not depend on this port.
* **55 differences from NumPy 2.5.3**, most of them where NumPy itself is wrong, each compared with the real one:
  section 11 of [ARCHITECTURE.md](ARCHITECTURE.md). Every item is a call that is worth trying with a port.
* **Rust versions of NumPy's Python layers**: `numpy.ma`, `numpy.polynomial`, `recfunctions`, `numpy.testing`, `numpy.lib`
  and `numpy.linalg`. They use the arrays of this branch, so the algorithms can be taken over, but not the files.
* **Errors that only optimised builds have.** Products of complex numbers reported a false "invalid value" with
  `opt-level = 3` only. Run the tests with `--release` as well, at every CPU level.

## If work goes on here

1. Merge the packages in the order of the table. They are ancestors of this branch, so `git merge` finds nothing to do:
   use `git merge-tree --write-tree --merge-base=b8282e5 HEAD COMMIT` or apply the difference.
2. Finish those that were being written; their orders are in `porting-notes/packages`, hints for merging in
   `porting-notes/after`.
3. Run `tools/acceptance/run.py` and fix what differs; then speed, `unsafe` code, the joint crate and documentation.
