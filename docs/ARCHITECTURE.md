# Architecture

rustynumpy is a port of NumPy 2.5.3's C and C++ code to Rust. Python and Rust programs use the
same engine and the same kernels:

```
python/rustynumpy/        NumPy's own Python files (BSD licence), importing as `rustynumpy`
crates/rustynumpy-python  CPython extension: ndarray, dtype, scalars, ufunc objects
crates/rustynumpy         NumPy for Rust programs: a safe interface, see RUST_API.md
crates/rustynumpy-core    the array engine: no Python anywhere
crates/rnp-*              numeric kernels: no arrays anywhere
```

The specification is NumPy's source and its behaviour. When the two disagree with
the documentation, behaviour wins, including the wording of error messages, because
NumPy's own test suite is what we are measured against.

## Kernels (`crates/rnp-*`)

Independent crates that work on scalars and strided slices: `rnp-math` (scalar
functions, `f16`, complex numbers, floating point status flags), `rnp-sort`,
`rnp-fft`, `rnp-linalg` (BLAS and LAPACK subset), `rnp-random` (bit generators and
distributions), `rnp-format` (Dragon4, number parsing), `rnp-datetime`, `rnp-text`
(string operations). The engine re-exports them.

## Engine (`crates/rustynumpy-core`)

| module | contents | NumPy source |
|---|---|---|
| `dtype` | `DType`, `TypeNum`, promotion, casting rules, text forms | `descriptor.c`, `convert_datatype.c`, `common_dtype.c`, ... |
| `raw`, `dims`, `alloc` | array descriptions, shapes and strides, memory | `arrayobject.c`, `alloc.c`, `common.c` |
| `refs`, `object`, `vstring` | elements that own something | `refcount.c`, `static_string.c` |
| `transfer` | moving and casting elements, assignment | `dtype_transfer.c`, `array_assign_*.c`, `lowlevel_strided_loops.c.src` |
| `overlap` | memory overlap | `mem_overlap.c` |
| `nditer` | the multi-operand iterator | `nditer_*.c` |
| `ufunc` | ufuncs: dispatch, execution, reductions | `ufunc_object.c`, `dispatching.cpp`, `reduction.c`, `ufunc_type_resolution.c` |
| `loops`, `datetimes`, `strings`, `gufuncs` | inner loops and methods | `loops*.src`, `matmul.c.src`, `string_ufuncs.cpp`, `umath_linalg.cpp`, ... |
| `index`, `select`, `shape`, `products`, `einsum`, `compiled`, `creation` | everything that is not a ufunc | `mapping.c`, `item_selection.c`, `shape.c`, `einsum.cpp`, `compiled_base.c`, ... |

### Arrays

`RawArray` describes memory: pointer, shape, strides, dtype, flags. It owns
nothing, is cheap to create and clone, and is what engine functions take.
`Allocated` owns memory and dereferences to a `RawArray`; it is what they return.
Functions with an optional output take `out: Option<&RawArray>` and return
`Option<Allocated>` (`None` when `out` was used).

The extension turns an `Allocated` into an `ndarray` without copying, so its memory
comes from `malloc`.

Everything that dereferences a `RawArray` is `unsafe`, with the contract that the
memory is valid for the access announced. The safe `Array` API is built on top.

### Dtypes

`DType` is an immutable, reference counted descriptor. `dtype.num()` is the type
number, `dtype.detail()` holds what parametric types add. `==` means
`np.dtype.__eq__`. `DTypeClass` stands for NumPy's DType classes (`Float64DType`)
plus the weak classes of Python's `int`, `float` and `complex` (NEP 50).

`match_numeric!(num, T => expr, _ => other)` instantiates generic code for a type
number. Element types implement `Element`.

`rnp_math::LongDouble` follows the platform C ABI. On x86-64 SysV the ten
significant bytes of an x87 value occupy a 16-byte slot. On Linux Arm64
the same slot holds an IEEE binary128 value. Windows and Apple Silicon use
`f64`. An element of `clongdouble` is a pair of those values. The type
numbers remain distinct on all platforms. Arithmetic, narrowing and calls
to the platform math library live in `rnp-math/src/extended`.

### Elements that own something

`object` elements are reference counted pointers and `StringDType` elements can
refer to an arena or a heap allocation. `dtype.has_refs()` identifies dtypes that need
special handling.

* A valid element may be read, overwritten through a `Transfer`, or cleared.
  All-zero bytes are always a valid element.
* Fresh memory for such dtypes is zeroed.
* A byte copy of an owned reference needs `refs::adopt_copy`. A move leaves the
  source unusable. For packed strings, use `transfer::copy_element` while the
  source address still identifies its arena.
* `refs::clear` releases an array's elements and zeroes them.

In a `StringDType` array, short strings fit inside the element. A longer
string may have an offset relative to the descriptor's arena. Two arrays
can use the same offset for unrelated strings. The allocation's
[`Binding`](../crates/rustynumpy-core/src/vstring/arena.rs) associates its
address range with the arena and moves with the storage on resize or
transfer to Python. Views share this binding. A C caller with a packed
copy outside that range supplies the descriptor's allocator. The arena
keeps the bytes in fixed chunks so growth cannot invalidate another
element's data.

The engine reaches Python objects only through `object::vtable()`, a table of
operations the extension installs. Anything that uses it must be flagged
`LoopFlags::NEEDS_HOST` so that callers keep the interpreter lock.

### Errors, warnings, floating point flags

* Functions return `crate::error::Result`. `Error` has a kind for each Python
  exception type and NumPy's exact message. User input never causes a panic.
* `warn::warn(kind, message)?` emits a warning, which the host may turn into an
  error.
* Loops let the hardware raise floating point status flags. Whoever drives a loop
  brackets it with `errstate::checked(name, check, || ...)`, which reports the flags
  to `np.errstate`. Kernels must therefore not raise spurious flags, and must raise
  the ones NumPy does.

### Casting

`transfer::find` returns the `Transfer` that converts strided elements between two
dtypes. `transfer::assign_array` applies one to whole arrays, with broadcasting,
masks and overlap handling. Whether a cast is allowed is a separate question:
`dtype::can_cast_types`.

### Ufuncs

See `ufunc/mod.rs`. A `Ufunc` has a list of `ArrayMethod`s, each for one combination
of dtype classes. An `ArrayMethod` resolves dtypes and binds an inner loop. Numeric
loops are `Kernel` functions, looked up by ufunc name and type string through
`loops::get`; loops that can fail or are parametric are `StridedLoop`s that receive
a `LoopCtx`.

Calls have two steps, so that the host can give up its lock in between if
`needs_host` allows that. `exec::prepare` finds the method (`dispatch`, `resolvers`),
converts Python scalars to the loop's dtypes and matches core dimensions.
`Prepared::run` chooses the inner loop (`Loop`, NumPy's `get_strided_loop`) and calls
it on the operands directly, or through an `NdIter` that broadcasts and casts.
`reduce`, `accumulate` and `at` work the same way. `resolve` only tells which dtypes a
call would have.

## Extension (`crates/rustynumpy-python`)

One shared library, `rustynumpy/_rust`, with one submodule object per native module
of NumPy (`_multiarray_umath`, `_umath_linalg`, `mtrand`, ...). Small Python files at
NumPy's module paths forward to them.

`ndarray`, `dtype`, the scalar types and `ufunc` are static type objects with the
same memory layout as NumPy's, created by `support::StaticType`. Less central types
use `#[pyclass]`. There is one Rust module per NumPy C file, or a few small ones
together.

* `Arr<'py>`, `Descr<'py>`, `Obj<'py>` are bound references to an array, a dtype and
  any object. `ArrayMethods` and `DescrMethods` add accessors, `arr.raw()` gives the
  engine's view.
* Methods are `fn(&Arr, &Args) -> PyResult<Obj>`, module functions
  `fn(Python, &Args) -> PyResult<Obj>`; the `methods!`, `getset!`, `functions!` and
  `slot!` macros connect them to type slots. `Args::parse` replaces
  `PyArg_ParseTupleAndKeywords` and `npy_parse_arguments`.
* Engine results cross over with `.or_raise()?`. Exceptions raised by Python code
  inside engine callbacks travel as `Error::foreign` and come out unchanged.
* `PyArray::from_allocated` wraps engine results. `PyDescr::from_dtype` returns *the*
  Python object for a `DType`: identity is preserved in both directions.
* `detach_if` / `detach_unless` release the interpreter lock.

## Conventions

* `unsafe_op_in_unsafe_fn` is denied; every `unsafe` block has a `SAFETY:` comment.
* Integer arithmetic that may wrap says so (`wrapping_*`); debug builds check the
  rest.
* Doc comments say what a function does and name the C function it replaces, so that
  the two can be compared. Comments inside functions explain why, not what.
* No dead code, no commented-out code, no `TODO`s without an issue.
* Hot loops are written so that LLVM vectorises them: contiguous and
  scalar-operand cases get their own loop, and `#[target_feature]` variants are
  selected at run time.
* Unit tests live next to the code and compare against values produced by NumPy.
  Behaviour visible from Python is tested by NumPy's test suite.
