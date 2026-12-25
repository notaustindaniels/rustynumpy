# Architecture and porting contract

This document is the contract every part of rustynumpy is written against. It
describes what we build, the shared types, the rules all code follows and how
correctness is established. If code and document disagree, fix one of them in
the same change.

## 1. Goal

Port NumPy 2.5.3 to Rust, in two layers that are both products:

1. **A pure Rust library.** Everything `numpy` offers, whether NumPy implements
   it in C, C++, Cython, Fortran or Python, as Rust crates with no Python
   dependency.
2. **A Python extension** built on that library which replaces NumPy's compiled
   modules, so that NumPy's own test suite can judge the port.

The reference is NumPy's *behaviour*: results, dtypes, memory layouts, error
types and error messages. "Close enough" is a bug unless listed in section 11.

Out of scope: `f2py`, the C API/ABI for third-party compiled extensions,
`numpy.distutils`-era build helpers, static typing stubs.

## 2. Crates

| directory | crate | ports |
| --- | --- | --- |
| `crates/math` | `rustynumpy-math` | `npymath`: half, C99 complex functions, ULP helpers, FP status flags, Dragon4 |
| `crates/core` | `rustynumpy-core` | `numpy._core`: dtypes, arrays, casting, ufuncs, indexing, sorting, einsum, nditer, printing, datetime, strings, `.npy`/text IO |
| `crates/linalg` | `rustynumpy-linalg` | `numpy.linalg` and the BLAS/LAPACK routines it needs |
| `crates/fft` | `rustynumpy-fft` | `numpy.fft` and pocketfft |
| `crates/random` | `rustynumpy-random` | `numpy.random`, bit-exact streams |
| `crates/lib` | `rustynumpy-lib` | `numpy.lib` |
| `crates/polynomial` | `rustynumpy-polynomial` | `numpy.polynomial` |
| `crates/ma` | `rustynumpy-ma` | `numpy.ma` |
| `crates/rustynumpy` | `rustynumpy` | facade: `use rustynumpy as np;` |
| `crates/testkit` | `rustynumpy-testkit` | golden-file differential tests (dev only) |
| `crates/python` | `rustynumpy-python` | the Python extension |

Dependencies point downwards only: `math` <- `core` <- everything else;
`linalg` <- `lib` <- `polynomial`, `ma`. New third-party crates need a reason;
pure numerics never justify one.

## 3. Core types (already in the tree: read them first)

* `error::{Error, ErrorKind, Result}`: one-word error. Each `ErrorKind` *is* a
  Python exception type. Use `bail!(Value, "...")` and `err!(Type, "...")`.
  Copy NumPy's message text exactly.
* `dtype::DType`: cheap-to-clone descriptor. `DType::F64` etc. are `const`s.
  `==` is NumPy equality (equivalence); compare `num()` to separate `long` from
  `longlong`. `TypeNum::canonical()` collapses types with one representation.
* `element::Element`: Rust types that can live in arrays (`bool`, `i8..u64`,
  `f16`, `f32`, `f64`, `c64`, `c128`). Always access memory with `T::read` and
  `T::write`: array memory may be unaligned, and any nonzero byte is a true
  `bool`.
* `with_number_type!`, `with_integer_type!`, `with_float_type!`: turn a runtime
  `TypeNum` into a compile-time type.
* `storage::Storage`: reference counted memory block, owned or foreign.
* `array::NdArray`: data pointer, dtype, shape, strides, flags, `Arc<Storage>`.
* `strided::LoopNest`: coalesced N-operand loop nest. **Every** elementwise
  operation goes through it (or through `nditer` when its features are needed).
* `cast::get_cast(from, to) -> CastLoop`: strided conversion kernel. **Every**
  dtype conversion goes through it.
* `scalar::Scalar`: one detached element. `args::{Axis, Order, Casting}` and the
  `IntoShape`/`IntoNewShape` traits: argument types.
* `object::ObjectRuntime`: what `dtype=object` elements mean (section 6).
* `warnings::warn(category, message)?`: may return an error, so always use `?`.

### 3.1 Aliasing, safety and threads

`NdArray` is a handle. `clone()` and views share elements; `copy()` does not.
Writes go through `&self` and are visible through all handles, as in NumPy.
This is sound because:

* `NdArray` is `!Send` and `!Sync`.
* Elements are only touched by raw pointer reads and writes. **Never** create a
  `&[T]` or `&mut [T]` over array memory in safe API or across a call that could
  reach another handle. Offering slices is fine only as `unsafe fn`, or when
  `Arc::get_mut` on the storage proves uniqueness through `&mut self`.
* Safe functions must stay memory-safe for *every* input: overlapping operands,
  zero-size axes, negative and zero strides, unaligned and byte-swapped data,
  huge shapes (use checked arithmetic), read-only destinations.

Kernels may be `unsafe fn`; state the contract in a `# Safety` section or, for
loop functions, rely on the `LoopFn` contract. Non-obvious `unsafe` blocks get a
`// SAFETY:` comment.

Destination overlaps source? NumPy behaves as if the source was copied first.
Use `overlap::may_share_memory` (cheap bounds) or `overlap::shares_memory`
(exact) and copy when needed.

### 3.2 Zero-dimensional results

Functions that return a scalar in Python return a 0-d `NdArray` here. Use
`a.item()` or `a.get::<T>(&[])`. The Python layer converts at its boundary.

## 4. Universal functions

```rust
/// Inner loop. `args[i]` points at operand i (inputs, then outputs), `dims[0]`
/// is the number of iterations, `dims[1..]` the core dimensions of a gufunc.
/// `steps[i]` is the outer stride of operand i; core strides follow in
/// signature order. Data is native-endian; it may be unaligned.
pub type LoopFn =
    unsafe fn(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()>;

pub struct LoopDef {
    pub types: SmallVec<[TypeNum; 4]>,  // inputs then outputs, as in ufunc.types
    pub func: LoopFn,
    pub resolve: ResolveFn,             // picks dtype instances (string lengths, units)
    pub flags: LoopFlags,               // e.g. NO_FPE: skip floating point status checks
}
```

* `UFunc` holds name, `nin`, `nout`, identity, optional core signature, its
  `LoopDef`s in NumPy's order (the order in `generate_umath.py` matters: it is
  the public `ufunc.types` and drives resolution) and a type resolver.
* A ufunc is a `static NAME: LazyLock<UFunc>` in the `loops/` module that owns
  it. Each module exports `UFUNCS: &[&LazyLock<UFunc>]`; the registry chains
  them.
* Loops for non-numeric dtypes live with their dtype: the `datetime`, `strings`,
  `vstring`, `object` and `structured` modules each export
  `fn extra_loops(ufunc: &str) -> Vec<LoopDef>`, which the ufunc builder appends.
* `UFunc::call`, `reduce`, `accumulate`, `reduceat`, `outer`, `at` implement the
  machinery once: broadcasting, type resolution including NEP 50 weak scalars,
  casting through fixed-size buffers, `out=`, `where=`, `axis/axes/keepdims`,
  overlap handling, floating point error reporting.
* **Reductions** call the binary loop with `args = [out, in, out]` and
  `steps = [0, s, 0]`. Loops recognise that pattern and use a fast reduction.
  Floating point `add` must use NumPy's pairwise summation (block 128, eight
  accumulators) so that sums agree bit for bit.
* `Operand` is an array or a *weak* scalar. Rust `i32`, `i64`, `usize`, `f64` and
  `c128` values behave like Python `int`, `float` and `complex`:
  `&f32_array * 2.0` stays `float32`. Other Rust numbers are strongly typed.
* Operators (`&a + &b`, `a += 1`) panic on error, with the NumPy message. The
  function forms (`np::add(&a, &b)?`) return `Result`.

### Floating point errors

Loops never test for errors themselves. The engine clears the hardware status
flags (`rustynumpy_math::fpe`), runs the loop, reads them and applies the active
`errstate` (`ignore`/`warn`/`raise`/`call`/`print`/`log`). Kernels that would set
spurious flags must avoid or clear them.

## 5. Kernels and performance

* Give every kernel fast paths for contiguous operands and for one operand with
  stride 0, written as simple loops LLVM can vectorise. Move `Result`, dispatch
  and bounds logic out of inner loops.
* Monomorphise over `Element` types with macros or generics, but keep generic
  code thin: public generic functions convert arguments and call a non-generic
  body.
* Never change rounding to gain speed: no reassociation, no implicit FMA.
* Use `#[target_feature]` multiversioning only in hot kernels, always with a
  portable fallback giving identical results.

## 6. Object dtype

An object element is one word holding an opaque refcounted pointer; null reads
as `None`. `ObjectRuntime` defines incref/decref, arithmetic, comparison, method
calls, `repr` and conversion to and from `Scalar`. Pure Rust programs get the
default runtime over `object::Value`; the Python extension installs one whose
pointers are `PyObject*`. Generic code must treat elements as opaque, must
incref on copy and decref on overwrite, and must propagate errors.

## 7. API conventions

* Names and semantics follow NumPy. A module path maps one to one:
  `np.linalg.norm` is `linalg::norm`. Rust keywords get a trailing underscore:
  `where_`, `mod_`.
* `foo(required, ...)` uses NumPy's defaults. If there are optional parameters
  beyond the common ones, add `foo_with(required, ..., &FooOpts)`, where
  `FooOpts` derives `Clone, Debug, Default` and its public fields are named like
  NumPy's keyword arguments. Reductions take `axis: impl Into<Axis>` directly.
* Take `&NdArray` for arrays, `impl Into<Operand>` where a scalar is natural,
  `impl IntoShape` for shapes. Return `Result<NdArray>`, or a tuple.
* ndarray methods are inherent methods in `impl NdArray` blocks that live next to
  the implementing module.
* Every public item has a doc comment: what it does, how it can fail and, for
  major functions, a short runnable example. Write your own words; do not paste
  NumPy's docstrings.

## 8. Porting rules

1. Read the NumPy source of what you port, C *and* Python, plus its tests. Port
   the algorithm, not your memory of it. Start each file with a one-line note
   naming the NumPy files it ports.
2. Behaviour first, then idiomatic Rust. Collapse C templates and macros into
   generics; do not transliterate reference counting or `goto`.
3. No `todo!()`, no silently ignored arguments, no fallbacks that return
   plausible but wrong data. If something is really not supported, return
   `NotImplemented` with a clear message and list it in your report.
4. Fix bugs you find in shared code at their source, with a test, and say so in
   your report. Do not work around them.
5. Keep files below roughly 1500 lines; split by topic.
6. `cargo fmt`, no compiler warnings, no new clippy warnings.

## 9. Testing

Tests must be able to fail. Expected values come from real NumPy 2.5.3 or from
NumPy's tests, never from running our own code.

* **Golden tests** (main tool). `tools/golden/gen_<topic>.py` calls real NumPy
  through the helper in `tools/golden/golden.py` and writes
  `crates/<crate>/tests/golden/<topic>.jsonl.gz`.
  `crates/<crate>/tests/golden_<topic>.rs` replays the cases against the port.
  Cover all dtypes, 0-d, empty, broadcast, Fortran-ordered, strided, reversed,
  unaligned and byte-swapped inputs, every option, and error cases (exception
  type *and* message). Seed the generators; keep each file under about 1 MB.
* Compare exactly by default: dtype, shape, bits (all NaNs are equal). Allow an
  error in ULPs only for functions that go through `libm` or iterative
  algorithms, with the smallest bound that holds, and say why.
* **Unit tests** in `#[cfg(test)]` for internal invariants.
* Port the cases of NumPy's own test files that golden data cannot express.

Never delete, ignore or loosen a failing test to get green. If you believe a
test is wrong, show what real NumPy does.

## 10. Working in parallel

* You work in your own git worktree on your own branch. Start from the commit
  named in your task: `git reset --hard <commit>`.
* You own the files named in your task. Touch shared files only for `mod` lines,
  re-exports, `Cargo.toml` entries and real bug fixes, and keep those edits
  small: someone merges them.
* The machine has 4 cores shared by everyone. Build only what you need
  (`cargo test -p <crate> --test golden_<topic>`), never `cargo clean` another
  tree, do not run release builds unless you measure speed.
* Commit early and often on your branch with clear messages. Before you finish:
  tests of your crate pass, tree is committed, then delete your worktree's
  `target` directory to free disk space.
* Report honestly: what is done, what is missing, which tests fail and why.

## 11. Deliberate differences from NumPy on Linux x86-64

* `longdouble` is `float64` with its own type number (as NumPy does with MSVC and
  on macOS/arm64); `clongdouble` likewise. There is no `float128`.
* `long` is 64 bits on every platform. 32-bit targets are not supported.
* Warnings are dropped unless a handler is installed; the Python extension
  installs one.
