# Architecture and porting contract

This document is the contract every part of rustynumpy is written against: what we
build, the shared types, the rules all code follows and how correctness is
established. If code and document disagree, fix one of them in the same change.

## 1. Goal

Port NumPy 2.5.3 to Rust, in two layers that are both products:

1. **A pure Rust library.** Everything `numpy` offers, whether NumPy implements it in
   C, C++, Cython, Fortran or Python, as Rust crates without a Python dependency.
2. **A Python extension** built on that library which replaces NumPy's compiled
   modules, so that NumPy's own test suite can judge the port.

The reference is NumPy's *behaviour*: results, dtypes, memory layouts, error types and
error messages. "Close enough" is a bug unless section 11 lists it.

NumPy's suite judges the compiled modules directly. Our versions of what NumPy writes
in Python (`lib`, `ma`, `polynomial`, `matrixlib`, `testing`, `fromnumeric`,
`arrayprint`, `_linalg`, ...) are judged by the same tests with the overlay plugin,
which puts the Rust functions in place of the Python ones.

Out of scope: `f2py`, the C API and ABI for third-party compiled extensions,
`numpy.distutils`-era build helpers, static typing stubs.

## 2. Crates

| directory | crate | ports |
| --- | --- | --- |
| `crates/math` | `rustynumpy-math` | kernels without arrays: half, C99 complex functions, ULP helpers, floating point flags, Dragon4, sorting, BLAS |
| `crates/core` | `rustynumpy-core` | `numpy._core`: dtypes, arrays, casting, ufuncs, indexing, sorting, einsum, nditer, printing, datetime, strings (`numpy.char`, `numpy.strings`), `.npy` and text files |
| `crates/linalg` | `rustynumpy-linalg` | `numpy.linalg` and the LAPACK routines it needs |
| `crates/fft` | `rustynumpy-fft` | `numpy.fft` and pocketfft |
| `crates/lib` | `rustynumpy-lib` | the rest of `numpy.lib`, `numpy.matrixlib`, `numpy.matlib`, `numpy.rec`, `numpy.testing` |
| `crates/polynomial` | `rustynumpy-polynomial` | `numpy.polynomial` |
| `crates/ma` | `rustynumpy-ma` | `numpy.ma`, and `numpy.lib.recfunctions`, which needs masked arrays |
| `crates/random` | `rustynumpy-random` | `numpy.random`, bit-exact streams |
| `crates/rustynumpy` | `rustynumpy` | facade: `use rustynumpy as np;` |
| `crates/python` | `rustynumpy-python` | the Python extension |
| `crates/testkit` | `rustynumpy-testkit` | golden-file differential tests (development only) |

Dependencies point one way: `math` <- `core` <- `linalg` <- `lib` <- `polynomial`, `ma`,
`random`; `fft` needs only `core` and `math`. Nothing in `lib` may need `ma`. New
third-party crates need a reason, and pure numerics never are one.

Only the facade follows semantic versioning. The other crates are its implementation:
they are released together and pin each other's exact version.

Rust 1.101.0 is the oldest supported version; `rust-toolchain.toml` selects it, and newer ones work too. Miri and
other checks with nightly name it: `cargo +nightly miri ...`.

## 3. Core types (read their source first)

* `error::{Error, ErrorKind, Result}`: a one-word error. Each `ErrorKind` *is* a Python
  exception type. Write `bail!(Value, "...")` and `err!(Type, "...")`, and copy NumPy's
  message exactly.
* `dtype::DType`: cheap to clone. `DType::F64` etc. are constants.
  * `==` is structural equality for use as a key: `longlong` equals `int64`, `<f8` and
    `>f8` differ. Where NumPy's C code calls `PyArray_EquivTypes`, use
    `cast::equiv_types(from, to)`. `is_same` is Python's `is`.
  * `num()` is the type number, `num().canonical()` merges types with one representation,
    `class()` is the Python class, which ufunc loops are selected by.
  * If a result has the dtype of an operand, clone that `DType`. Do not build an equal one:
    metadata would be lost.
  * Every `match` on `TypeNum` has an arm for `User`: forward to `dtype::UserDType` or
    return NumPy's `TypeError`. Never `unreachable!`, never a silent default.
* `element::Element`: Rust types that can live in arrays (`bool`, `i8..u64`, `f16`, `f32`,
  `f64`, `c64`, `c128`). Access memory with `T::read` and `T::write`: it may be unaligned,
  and any nonzero byte is a true `bool`.
* `with_number_type!`, `with_integer_type!`, `with_float_type!` turn a `TypeNum` into a
  compile-time type.
* `array::NdArray`: data pointer, dtype, shape, strides, flags and a `storage::Storage`,
  which is a reference counted memory block, owned or foreign.
* `strided::LoopNest`: coalesced loops over N operands. **Every** elementwise operation goes
  through it, or through `nditer` where its features are needed. `NestOrder::Any` is for
  loops whose order nobody can observe; reductions use `KNoFlip`, object loops `K` or
  `KNoFlip`.
* `cast`: **every** dtype conversion goes through it. `cast_info(from, to)` tells how safe a
  conversion is and what comes out; `can_cast`, ufunc validation and assignment are built
  on it, and nobody keeps a second table. `get_cast(from, to, opts)` returns the kernel;
  never call it to find out whether a conversion exists. Which module handles which pair of
  classes is decided in one place, `cast::route`.
* `dtype_ops::dtype_ops(dtype)`: comparison, truth value and argmax for single elements. Sorting,
  searching, `nonzero` and truth tests use it for everything that is not a plain number.
* `scalar::Scalar`: one detached element. `operand::Operand`: an array or a Python-like
  number. `args`: `Axis`, `Order`, `Casting`, `IntoShape`, `IntoNewShape`.
* `object::ObjectRuntime`: what `dtype=object` elements mean (section 6).
* `errstate`: floating point error handling (section 4.3).
* `warnings::warn(category, message)?`: may return an error, so always use `?`.

### 3.1 Aliasing and safety

`NdArray` is a handle. `clone()` and views share elements, `copy()` does not. Writes go
through `&self` and are visible through all handles, as in NumPy. This is sound because:

* `NdArray`, `Storage`, `ObjectRef` and `Scalar` are `!Send` and `!Sync`. Never write an
  `unsafe impl` to change that. What lives in a `static` (`UFunc`, `DType`) holds no
  objects.
* Elements are touched by raw pointer reads and writes only. **Never** create a `&[T]` or
  `&mut [T]` over array memory in a safe function or across a call that could reach
  another handle. Offering slices is fine only as `unsafe fn`, or from `&mut self` if
  `Storage::is_unique()` *and* `Storage::is_exclusive()` hold (two storages can wrap the
  same foreign memory) *and* the element type is not `bool`.
* Array memory turns into Rust values (`Vec<T>`, slices) only through `T::read` or
  `cast::read_cast`. The raw copies of `get_cast` go from array to array.
* Every array, views included, passes `args::checked_nbytes`, so `size()`, `nbytes()` and
  offsets cannot overflow. Make views with `NdArray::view_layout`, which checks size and
  bounds. `view_raw` and `from_raw_parts` are for what it cannot express, such as another
  dtype.
* Safe functions never hand out uninitialised memory. `NdArray::uninit` is for outputs whose
  every byte is about to be written. Use `zeros` where a byte may stay unwritten: `empty`,
  `empty_like`, `where=` without `out=`, padding of structured dtypes. Zeroing costs nothing
  for large blocks.
* What NumPy documents as dangerous is checked or `unsafe` here: `as_strided` always checks
  bounds, opening a memory map is an `unsafe fn`.

Safe functions stay memory-safe for *every* input: overlapping operands, zero-size axes,
negative and zero strides, unaligned and byte-swapped data, huge shapes, read-only
destinations. If the destination overlaps a source, NumPy behaves as if the source had been
copied first; use `overlap::may_share_memory` (cheap) or `overlap::shares_memory` (exact) and
copy where needed.

Kernels may be `unsafe fn`: state the contract under `# Safety`, or rely on that of `LoopFn` or
`CastFn`. An `unsafe` block that is not obvious gets a `// SAFETY:` comment.

### 3.2 What functions return

Follow the type NumPy returns.

* NumPy scalar or array: `Result<NdArray>`, zero-dimensional for a scalar. If any combination
  of arguments gives an array, the type is always `NdArray`.
* Python `bool`, `int`, `str`, `dtype`: `bool`, `usize` (`i64` if it can be negative), `String`,
  `DType`; inside `Result` only if the call can fail.
* Tuple of fixed length (`divmod`, `histogram`): a Rust tuple. Named tuple: a struct with
  NumPy's name and snake_case fields, e.g. `SVDResult { u, s, vh }`.
* Tuple or list whose length depends on the input (`nonzero`, `split`): `Vec<NdArray>`.
* Number of results depends on a flag: `foo` returns the main result, `foo_with` a `FooResult`
  whose optional parts are `Option<NdArray>`: `unique(&a)?` is an array,
  `unique_with(&a, &UniqueOpts { return_counts: true, ..Default::default() })?` a
  `UniqueResult { values, index, inverse, counts }`.
* Type of the result depends on a mode: separate functions (`load` and `load_npz`).

Typed reads (`get`, `item`, `to_vec`) return the exact value or an error. To convert on purpose,
call `astype` first. `let m: f64 = a.mean(None)?.item()?;` reads a zero-dimensional result.

### 3.3 Indexing

`a.i(index)` is `a[index]`, `a.set_i(index, value)` is `a[index] = value`. An index is an integer,
a range, `NewAxis`, `Ellipsis`, an array, a field name, or several of these: `a.i(s![1.., ..;2, -1])`.
An integer array or `Vec` inside an index is a list, as in Python: `a.i([2, 0])` is `a[[2, 0]]`, while
the element at row 2 and column 0 is `a.i(s![2, 0])`, or `a.get::<T>(&[2, 0])`. For in-place work on a
part, bind it first: `let mut v = a.i(s![..3])?; v += 1;`.

### 3.4 Threads and re-entrancy

The Python extension keeps core values in Python objects, so different threads may use and drop
them, one at a time. Therefore:

* No `Rc`, thread ids or other state bound to a thread inside `NdArray`, `DType`, `UFunc`, `Error` or an
  iterator. No array, object or parametric dtype in a `thread_local!` or a static cache.
* Every call to `ObjectRuntime`, `warnings::warn` or `errstate::report` and every drop of a `Storage` or
  `ObjectRef` may run arbitrary Python: it can call this library again, change the array being processed
  and let other threads run. Never hold a lock, a `RefCell` borrow or a `LazyLock` initialiser across
  it, and work on handles you own.
* Iterators own clones of their operands and keep their buffers in `Storage`s, so what they hand out may
  outlive them.
* Only matrix products and the updates of the LAPACK routines use several threads, through
  `math::parallel` and only for work above about a millisecond. Workers get raw pointers, never an array or
  an object. Results do not depend on the number of threads.

## 4. Universal functions

### 4.1 Tables and loops

The list of ufuncs is data. `tools/golden/gen_ufunc_table.py` writes `ufunc/table.rs` (one static per
ufunc: `ufuncs::ADD`) and `umath.rs` (one function per ufunc: `np::add`) from NumPy's
`generate_umath.py`. A table entry holds name, number of operands, identity, core signature, type
resolver and the rows of `ufunc.types`, in NumPy's order, which matters: the search for a loop is
linear.

Kernels are registered by the module that has them:

```rust
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    match ufunc {
        "add" => b.row("dd->d", ...),
        ...
    }
}
```

* `row(types, kernel)` fills a row of the table, all of its duplicates and its twins
  (`qq->q` with `ll->l`, `gg->g` with `dd->d`). A row that does not exist is a panic.
* `method(LoopDef)` adds a loop that is not in `ufunc.types`: `S`, `U`, `StringDType`, comparisons of an
  integer with a Python integer. It is found by its exact classes.
* `promoter(patterns, function)` answers which classes to use for operands without a loop.
* Structured dtypes have no loops. `==` and `!=` on them are `NdArray::rich_compare`.

```rust
/// args[i] points at operand i (inputs, then outputs), dims[0] is the number of iterations,
/// dims[1..] are the core dimensions. steps[i] is the outer step of operand i; core steps follow
/// in signature order. Data is native-endian and may be unaligned.
pub type LoopFn =
    unsafe fn(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()>;
```

An output may overlap an input in exactly three ways, and the result must be as if the
iterations ran one after the other: in place (same pointer, same step); accumulate
(`args = [out, in, out + step]`); reduce (`args = [out, in, out]`, `steps = [0, s, 0]`). So loop over
raw pointers, and never build slices from `args`.

### 4.2 Finding a loop

The search works on classes (`DTypeClass`): (1) exact match over `methods`, `rows` and loops added at run
time; (2) the most specific promoter, whose answer is looked up again; (3) if all operands have old style
dtypes, the type resolver of the ufunc goes through the rows; (4) `UFuncNoLoopError`. A reduction without `out`
does not know class 0; if nothing matches, it takes that of operand 1 and tries again.

`Operand` is an array or a *weak* number. Rust's `i32`, `i64`, `isize`, `usize`, `f64` and `c128` behave
like Python's `int`, `float` and `complex`: `&f32_array * 2.0` stays `float32`. Other Rust numbers are
strongly typed. Weak integers have any size. With a single input a weak number is converted to its natural
dtype first and is then strong.

Operators exist for every combination of owned and borrowed arrays, and for `i64`, `f64`, `bool`,
`c64` and `c128` on the left. That list is closed: a second integer or float type would make `10 * &a`
ambiguous. They panic with NumPy's message where a function would return an error. An operand that is consumed
and is the only handle to its memory (`NdArray::is_temporary`) may take the result.

### 4.3 Floating point errors

Loops never handle errors themselves. The engine clears the hardware flags (`math::fpe`), runs the loop
together with its buffered casts, and applies the active `errstate` under a name:

| operation | name |
| --- | --- |
| elementwise call | the ufunc's |
| `reduce`, `accumulate`, `reduceat` | `reduce`, `accumulate`, `reduceat` |
| `ufunc.at` | `at`, or the ufunc's on NumPy's short cut for one index array and nothing to cast |
| any conversion outside of a loop | `cast` |
| `dot`, `matmul` | `dot`, `matmul` |
| arithmetic on NumPy scalars | `scalar add`, `scalar multiply`, ... |

Whoever runs a cast or kernel outside of the engine wraps it in `errstate::checked(name, ...)`. Loops
that cannot raise anything, and those whose vectorised form raises INVALID for NaN where NumPy does not
(comparisons, minimum and maximum, `sign`, `isnan`, ...), carry `NO_FPE`. Integer division, remainder and
`divmod` raise DIVIDE for a zero divisor and OVERFLOW for `MIN // -1` themselves, with `fpe::raise`. Other
integer arithmetic on arrays reports nothing.

### 4.4 Reductions

The engine calls the binary loop with `args = [out, in, out]` and `steps = [0, s, 0]`. Never leave that case
to an ordinary loop, which would be many times slower than NumPy: use `kernel::reorderable`,
`float_extremum`, the pairwise `add`, or a kernel that handles it, and mark it `REDUCES`. Floating point
`add` is NumPy's pairwise summation (blocks of 128, eight accumulators), so that sums agree bit for bit.
The start value belongs to the loop and may depend on whether the reduction is empty.

## 5. Kernels and performance

* Build numeric loops with `loops::kernel`, e.g. `binary(|a: f64, b: f64| a - b)`. Write only the operation
  on one element; the driver supplies the contiguous, scalar-operand and strided paths and compiles them for
  each CPU level. Closures must not capture. For anything else implement `Kernel` and pass it to `select`. Do
  not write `#[target_feature]` functions by hand. Debug builds contain the base level only; tests must also pass
  with `--profile fastrel` and `RUSTYNUMPY_CPU` set to `base`, `v3` and `v4`.
* Never change rounding to gain speed: no reassociation, no fused multiply-add that NumPy does not have.
* Convert `f64` to `f16` with `math::half`, never with `half::f16::from_f64`, which rounds twice on some
  machines.
* Keep `Result`, dispatch and allocation out of inner loops. Public generic functions convert their
  arguments and call a body that is not generic.
* Target: at most twice NumPy's time for every operation at 1000 and 10^6 elements, and faster than
  NumPy's whole call at 1 to 10 elements. `np::add` on arrays of one `f64` takes at most 80 ns, with `out=` at
  most 30 ns: no loop nest, no buffer and no temporary array when every operand is a scalar or contiguous and
  nothing has to be cast.

## 6. Elements that hold references

An object element is one word holding an opaque counted pointer; null reads as `None`. `ObjectRuntime`
defines arithmetic, comparison, method calls, `repr` and conversion. Pure Rust programs get the default runtime
over `object::Value`; the Python extension installs one whose pointers are `PyObject*`. Generic code
treats elements as opaque and passes errors on.

Every runtime call, releasing a reference included, can run arbitrary code that reads and writes the arrays
being processed. Hence:

* Read elements with `ObjectRef::load` (takes a reference), write them with `ObjectRef::store` (puts the new
  element in place, then releases the old one). Operands are `&ObjectRef`, so they outlive the call.
* Keep no raw element pointer, and trust no length computed from an element, across a runtime call. Sorting
  and similar work on their own copy of the references and store the result at the end.
* Memory of refcounted dtypes is always initialised, and whoever writes to it releases what was there.
  Temporary buffers are `Storage`s with `set_items`, so that `?` and panics release them too.
* References are never viewed as bytes or numbers, nor the reverse (`TypeError: Cannot change data-type for
  array of references.`).
* Conversions between object and any other dtype call only `ObjectRuntime::load` and `store`; they do not go
  through `Scalar`.

`StringDType` elements follow the same rules. An element owns its text: 16 bytes, up to 15 bytes of text
inline, longer text in a heap block that belongs to this element alone; all zero is the empty string. There is
no arena as in NumPy, so equal dtypes are interchangeable. `object::{clone_elements, release_elements}` are
the only functions that know how elements of each refcounted dtype are copied and freed.

## 7. API conventions

* Names and semantics follow NumPy; `np.linalg.norm` is `np::linalg::norm`. Rust keywords get a trailing
  underscore: `where_`. Classes are CamelCase (`Poly1d`, `NdIter`), constants upper case (`np::PI`).
* `foo(required, ...)` uses NumPy's defaults. Optional parameters go into `foo_with(required, ..., &FooOpts)`,
  whose public fields are named like NumPy's keyword arguments. `FooOpts` implements `Clone`, `Debug` and
  `Default`, which gives NumPy's defaults: write the impl unless deriving it gives exactly those, and never
  invert a flag to make it fit. Array-valued options are `Option<NdArray>`. Every options struct ends with
  `#[doc(hidden)] pub __more: ()`, so that fields can be added later. If `order` is the only option, the long
  form is `foo_order(.., order)`.
* Parameters: `&NdArray`; `impl Into<Operand>` where a number is natural; `impl IntoShape`; `impl Into<Axis>`
  for every axis (call `axis.single(ndim)?` where NumPy takes one integer); `impl IntoDType`; sequences of arrays
  as `&[A]` with `A: Borrow<NdArray>`; files as `impl AsRef<Path>`, plus `foo_from(impl Read)` and
  `foo_to(impl Write)`; callbacks as `impl FnMut(..) -> Result<..>`.
* A string from a fixed set (`side`, `mode`, `kind`, `method`) is a `#[non_exhaustive]` enum with a `FromStr` that
  gives NumPy's error, never a `&str`. Number, string or array (`bins`, `ord`): an enum with `From` impls.
* The impl lists of `Axis`, `IntoShape`, `IntoNewShape`, `IntoDType`, `Index` and `Operand` are closed. An integer
  position accepts either one integer type or a set that contains `i32`; any addition breaks literals in every
  caller.
* Methods of `ndarray` are inherent methods in `impl NdArray` blocks next to the implementation; those of crates
  above `core` are functions. No extension traits. `NdArray` has no `PartialEq` and no `Index`.
* Every public item has a doc comment: what it does, how it can fail and, for major functions, a short example
  that runs. Use your own words, not NumPy's docstrings.

## 8. Porting rules

1. Read the NumPy source of what you port, C *and* Python, plus its tests. Port the algorithm, not your
   memory of it. Start each file with a one-line note naming the NumPy files it ports.
2. Behaviour first, then idiomatic Rust. Collapse C templates and macros into generics; do not transliterate
   reference counting or `goto`.
3. No `todo!()`, no silently ignored arguments, no fallbacks that return plausible but wrong data. What is really
   not supported returns `NotImplemented` with a clear message.
4. Never use Rust's `Display`, `parse` or `char` predicates where NumPy uses Python's: call `pytext` or
   `strings::unicode`.
5. Integer arithmetic that wraps in C uses wrapping operations. Sizes come from users: use checked arithmetic.
6. Fix bugs in shared code at their source, with a test. Do not work around them.
7. Keep files below roughly 1500 lines; split by topic. `cargo fmt`, no compiler or clippy warnings.

## 9. Testing

Tests must be able to fail. Expected values come from real NumPy 2.5.3 or from NumPy's tests, never from running
our own code.

* **Golden tests** are the main tool. `tools/golden/gen_<topic>.py` calls real NumPy through
  `tools/golden/golden.py` and writes `crates/<crate>/tests/golden/<topic>.jsonl.gz`; a test in
  `crates/<crate>/tests/` replays the cases against the port. See [TESTING.md](TESTING.md). Cover all dtypes,
  zero-dimensional, empty, broadcast, Fortran-ordered, strided, reversed, unaligned and byte-swapped inputs, every
  option, and errors (type *and* message). Seed the generators; keep each file under 1 MB.
* Compare exactly by default: dtype, shape, bits (all NaNs are equal). Allow an error in ULPs only for functions that
  go through the platform's `libm` or an iterative algorithm, with the smallest bound that holds, and say why.
* What uses the test kit lives in `crates/<crate>/tests/`. `#[cfg(test)]` modules in `math` and `core` cannot use
  it: it links the normal build of the crate, whose types are different ones there.
* **Unit tests** in `#[cfg(test)]` check internal invariants. If a module has `unsafe` code, run them under Miri
  before you finish: `cargo +nightly miri test -p <crate> --lib <module>`. Mark tests that allocate gigabytes or read
  floating point flags `#[cfg_attr(miri, ignore)]`.
* Run golden tests once with `--profile fastrel` too: aliasing mistakes and wrapped arithmetic give wrong
  results in optimised builds only. Test floating point flags with 1 and with at least 64 elements: short inputs
  do not reach the vectorised code.
* Never delete, ignore or loosen a failing test to get green. If you believe a test is wrong, show what real NumPy
  does.

The **acceptance set** is every test NumPy 2.5.3 collects without f2py, except `test_simd.py`,
`test_simd_module.py`, `test_limited_api.py`, `test_cython.py`, `test_mem_policy.py` and the test in
`test_array_interface.py` that compiles C, and those of `numpy.typing`: 48,596 tests. The target is the outcome real NumPy has for each.
`tools/acceptance/` holds those outcomes and the script that compares them. The few tests that are meant to differ
are in `expected.txt` with the reasons; add one only if NumPy itself gives the other outcome on some platform, or
if the test is about something the port leaves out. Every other difference is a defect.

## 10. Who owns what

[ownership.toml](ownership.toml) lists every public name of NumPy with the part of the port that provides it, and
`tools/check_ownership.py` checks that none is missing or listed twice. All module files, `mod` lines and Cargo
edges exist; add files below a directory you own instead of touching `lib.rs` and `mod.rs` lists of others.

## 11. Deliberate differences from NumPy on Linux x86-64

* `longdouble` is `float64` with its own type number, as in NumPy with MSVC and on macOS/arm64; `clongdouble`
  likewise. There is no `float128`.
* `format_float_positional` and `format_float_scientific` take 0-d arrays for NumPy scalars: they use the precision of
  their dtype. NumPy converts 0-d arrays, but not its scalars, to `float64` first.
* `long` is 64 bits on every platform. 32-bit targets are not supported.
* Warnings are dropped unless a handler is installed; the Python extension installs one.
* `np::array([1, 2, 3])` is `int32`, because an integer literal without a suffix is an `i32` in Rust; NumPy gives
  `int64`. Write `np::array([1i64, 2, 3])`. Functions that build an array from weak numbers alone (`arange`, `full`)
  use `int64` like NumPy.
* `numpy.ctypeslib`, `numpy.lib.mixins`, `add_docstring`, `add_newdoc` and `tracemalloc_domain` exist only in the
  Python layer.
* `promote_types` and `result_type` of subarray dtypes whose base changes give a dtype with the size of
  the new base times the shape. NumPy keeps the size of the first dtype, so that
  `np.promote_types(('i4', (2,)), ('i8', (2,)))` has 8 bytes for two `int64`.
* A structured dtype with a field that has padding keeps the flag `NPY_NOT_TRIVIALLY_COPYABLE` when it is pickled. NumPy
  looks only at the outermost layout then and loses it.
* Structured dtypes can be nested 500 levels deep; more is a `RecursionError`. So are the byte order, promotion and
  casts of subarray dtypes nested deeper than that. NumPy has no limit and crashes.
* `as_strided` refuses layouts that leave the memory of the array.
* Where NumPy reads or writes outside its memory, never returns, or relies on signed overflow in C, the port returns an
  error or a defined value. Known cases: `partition` of strings with a position out of range; `MT19937` positions
  above 624; `SeedSequence.spawn` past 2**32 - 1 children; `geometric` with p >= 1/3 when its sum stops growing; the 0/0
  proposal of the hypergeometric rejection sampler; sums of hypergeometric arguments near 2**63; datetime units with
  a multiplier or divisor of 0; casts of the five smallest `datetime64[D]` values to a multiple of weeks;
  `busday_offset` that walks past the largest date; `bincount` of the largest `int64`.
* Where NumPy hands out memory it has never written, the port gives zeros or an error: `fromstring` with a separator that
  finds fewer than `count` numbers, and `unpackbits` of an empty array with a positive `count`, fill up with zeros;
  `frombuffer` over an array of objects or of `StringDType` is a `TypeError`, where NumPy returns addresses.
* An `__array_interface__` whose buffer is too small for its shape is a `ValueError`. NumPy reads past the end of the
  buffer.
* `np.array(a, dtype=(base, shape))` repeats every element of `a` as documented for all layouts. NumPy steps through
  its memory wrongly if `a` is not C-contiguous or the result is in Fortran order, and gives arbitrary values.
* `np.arange(2**63)` and other ranges of 2**63 or more elements are a `ValueError`. NumPy relies on a conversion that C
  leaves undefined and returns an empty array for some of them.
* Arrays without bytes in their elements (`V0`) with 2**63 or more elements are too big, like all other arrays, and those
  with more than one dimension are contiguous in both orders.
* `ufunc.at` refuses arrays that are not writeable. NumPy writes to them, even if the memory belongs to a `bytes` object.
  It also reads behind the end of a second operand with one dimension if the index of a one-dimensional array has more.
* `fromstring` and `fromfile` in text mode give the right numbers for byte-swapped dtypes; NumPy forgets to swap them.
* An integer `power` with a negative exponent that has to go through a buffer leaves `out` as it was; NumPy copies the
  buffer to it, with whatever was in there. If a conversion of the same call raises a floating point error as well,
  the port still gives the `ValueError`, NumPy a `SystemError` or `FloatingPointError`.
* `bitwise_xor` of truth values takes every byte but 0 as true. NumPy compares a repeated operand with a byte other than
  0 and 1 (from a view) wrongly for the last few elements; how many depends on the CPU.
* `argsort`, `partition` and `argpartition` arrange equal elements like NumPy's portable code. NumPy itself arranges
  them differently on CPUs with AVX2 or AVX-512.
* `argsort` with `axis=None` of a `StringDType` array that is not C-contiguous returns the right order. NumPy reads long
  strings of its flattened copy from the memory of the original array and returns wrong indices. `lexsort` of
  `StringDType` keys works where NumPy crashes because it has to copy them.
* `isnan`, `isinf`, `isfinite` and `signbit` of floats are right for every `out=`. NumPy 2.5.3 gives wrong answers when
  `out` has gaps between its elements and there are 16 or more of them, e.g. `np.isnan(x, out=y[::2])`.
* Byte-swapped `timedelta64` without a unit is padded to the width of its longest element. NumPy forgets to swap it when
  it looks for that one.
* `np._core.multiarray.scalar(np.dtype('S0'))` does not change the dtype. NumPy sets its size to 1, and as it is a
  shared object, `np.dtype('S5').itemsize` is 1 from then on.
* The singular value decomposition of a matrix with an infinity and no NaN gives NaN for all values and vectors. NumPy
  mostly gives NaN values with arbitrary vectors, and infinite values for some sizes.
* `linalg.cond` takes a 0-d array as `p` for a number. NumPy raises a `TypeError`, because arrays cannot be looked up in
  a dictionary.
* The floating point errors of `numpy.linalg` for NaN and infinite input can differ, where NumPy's depend on the unused
  parts of vector registers in its BLAS and LAPACK. Ufuncs of `_umath_linalg` report `invalid` or nothing.
* `linalg.lapack_lite` raises a `ValueError` for wrong arguments, as the `xerbla` in NumPy's source does. The OpenBLAS of
  the published NumPy prints the text and goes on. Arrays that are too small for the given dimensions, which NumPy
  overruns, and read-only ones are a `LapackError`.
* `a.astype(dtype, order='F')` with a subarray dtype gives the same values as with `order='C'`. NumPy mixes them up and
  reads beyond its memory, e.g. for a 2x2 array and `('i4', (2,))`.
* `gcd` and `lcm` of objects raise a `ValueError` as soon as a remainder is NaN. NumPy never returns.
* `split` and `rsplit` of `bytes` in an object array with another object array as the separator are a `TypeError`. NumPy
  looks for the addresses of its elements.
* Memory maps of dtypes with objects are a `ValueError`. NumPy takes the bytes of the file for addresses.
* `np.load(path, mmap_mode='w+')` and `open_memmap(path, 'w+', shape=None)` fail and leave the file as it was. NumPy
  empties it before it fails.
* `vecmat` of complex numbers with gaps between the elements of `out=`, and `matvec` with an `out=` whose elements share
  one place in memory, write the right values. NumPy hands wrong steps to BLAS there: the first writes to other
  elements, the second prints a message and leaves `out` as it was.
* `choose` with an `out` that is not contiguous writes the right elements. NumPy treats it as contiguous for the modes
  `wrap` and `clip`, and writes to memory that does not belong to it.
* `a[mask] = v` copies a value, or a mask other than `a`, that shares memory with `a`; NumPy reads elements that it has
  already overwritten, so that `a[a >= 0] = a[::-1]` does not reverse `a`. `place` of `StringDType` elements onto
  themselves keeps the strings; NumPy loses some.
* `take` with `mode='wrap'` and positions near 2**63 returns at once; NumPy counts down to them. `repeat` with a
  result too large for memory is an error; NumPy crashes for some sizes. `ravel_multi_index` refuses negative lengths.
* `accumulate` of one dimension with an `out` that has none is an error; NumPy crashes.
* `sum`, `mean` and `var` with `dtype=float` and `any` and `all` with `dtype=bool` store their result in an `out` array of
  objects. NumPy can crash there.
* If elements of `out` share a place in memory, it can end up with another of the values written there than in NumPy.
* The loops that NumPy chooses for a call with `signature=`, objects or structures can depend on earlier calls, because
  its cache does not tell them apart. The port chooses what a fresh process does, unless a loop registered for a user
  dtype was found: that one is kept, also if it was found because of `out`, as NumPy's tests want it.
* Products of complex numbers do not report the overflows that NumPy sees in the unused part of a vector register.
* Products of object arrays stop at the first exception; NumPy goes on calling Python code and raises the last one.
* `a.resize` refuses negative lengths, with which NumPy makes a broken array. `np.ndarray(shape)` gives zeros where
  NumPy gives arbitrary bytes.
* `irfft` and `hfft` with `n` and an input of length 0 along the axis give zeros; NumPy gives arbitrary numbers. The
  ufunc `rfft_n_even` with an output of one point is always a `RuntimeError`; for many transforms at once NumPy leaves
  `out` as it was.
* The ufuncs `fft` and `ifft` with an `out=` that is the input, but other axes for it, give the results of separate
  memory. In double precision NumPy raises `RuntimeError: stride mismatch`.
* `arange` and `rfftfreq` of 2**63 elements are a `ValueError`. NumPy converts the length to an integer that is
  out of range and returns an empty array.
* Buffered `nditer`s give defined results where NumPy 2.5.3 gives wrong values, reads memory it has not written or
  crashes: `remove_multi_index()`, also with a range that does not start at 0; reductions that start inside a chunk after
  `iterindex=`, `iterrange=` or `copy()`, or whose range is shortened; masks inside a buffered reduction; an external
  loop enabled in the middle of a chunk; an index with buffers; delayed buffers before `reset()`; an empty range, which
  is finished after `reset()`. Nested buffered `writeonly` operands start with zeros. `debug_print` shows another
  `REDUCE OuterSize` after the range is shortened.
* `flat[True]` is an `IndexError` when the iterator is at its end; NumPy reads what lies behind the array. Indexing the
  iterator of a 0-d operand of a `broadcast` stays inside its memory, too.
* Neighbourhood iterators with mirror or circular padding refuse arrays without elements, where NumPy divides by zero.
  In a one-dimensional array they start at the position of the iterator they are made for; NumPy does not move its
  coordinates there.
* The test modules: `_umath_tests.euclidean_pdist` refuses an `out` whose size does not fit the number of points,
  where NumPy writes past its end. Divisions of `rational` by zero for which NumPy divides an integer by zero raise
  `ZeroDivisionError`. The functions for neighbourhoods refuse constant padding without a constant, and an array
  whose dtype changes together with that of `fill`, of which NumPy reads the bytes as elements of the common dtype.
  Functions that crash NumPy with arrays of `_ScaledFloatTestDType` (`nonzero`, `argmax`, `dot`) give a result or an
  error.
* NumPy copies small operands that are not contiguous to buffers, so that one call of a kernel gets several rows. The port
  calls it for every row. Only kernels that look at the number of elements show it, such as `indexed_negative`.
* Windows: `datetime64` strings in local time are not supported.
* `nanquantile` and `nanpercentile` of objects in one dimension with `keepdims=True` give the quantile. NumPy fails
  with "'int' object is not subscriptable".
* `unique` and the set operations compare the values of byte-swapped complex numbers. NumPy takes their bytes for native
  numbers when it looks for equal ones, and so can lose numbers or find them twice.
* `gradient` of byte-swapped `datetime64` gives the right differences; NumPy takes the bytes for native ones.
* `vectorize` of a function that returns the wrong number of outputs is a `ValueError`. NumPy silently fills the outputs
  with NaN or `None`.
