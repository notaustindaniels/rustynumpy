# Working on the extension

`crates/rustynumpy-python` is the Rust side of NumPy's Python objects. This is a guide
to its conventions and to the helpers that exist, for anyone who adds or changes a
function. [ARCHITECTURE.md](ARCHITECTURE.md) has the overview.

## Where things are

There is one Rust module per NumPy C file, or a few small ones together, and its first
line names the C file.

| Module | Contents |
|---|---|
| `module.rs` | creates `_multiarray_umath` and has the list of its functions |
| `lib.rs` | creates the other native modules when they are first asked for |
| `support/` | argument parsing, conversions, type slots, errors, releasing the GIL |
| `array/` | `ndarray` and all that makes, converts, assigns or prints arrays |
| `descr/` | `dtype` objects, their classes, `np.dtype(…)` |
| `scalar/` | the scalar types |
| `ufunc/` | `ufunc` objects, `np.errstate`, `__array_ufunc__` |
| `index/` | indexing, sorting, searching, `bincount`, `unique` |
| `iter/` | `flatiter`, `broadcast`, `nditer` |
| `capi.rs`, `capi/` | the public C tables, array operations, registered dtypes and loops |
| `random/capi.rs` | Cython capsules for the random number module |
| `datetime/`, `busday.rs` | conversions of dates and times, business days |
| `object_ops.rs` | what the engine may ask of Python objects |
| `testing/` | the native modules that only NumPy's own tests use |
| `testing/simd.rs`, `testing/simd/` | `_core._simd`, NumPy's private interface to vector operations |

### Checking SIMD changes

The wheel provides different intrinsics modules on different platforms.
Check the wheel and the port on the same CPU. A disabled target has a
`None` entry in `targets`. A target the wheel does not build has no entry.
Keep the target selection in sync with `cpu_features.rs`. The private
module and the kernels for ordinary array expressions are separate.

NumPy initializes CPU detection three times. Read the environment at
the first import of each of `_multiarray_umath`, `_simd` and `_umath_tests`.
Only the first module sets the engine's CPU limit. The other modules
can see different feature masks. Use the detected features after
applying those masks. A user can edit the exported Python dictionary.
A V4 vector module requires both X86_V3 and X86_V4. Arm builds
accept optional feature groups even with just one vector module.

For `np.lib.introspect.opt_func_info()`, keep the selected function and
its CPU targets together in `loops::isa::Selected`. The registration path
extracts the function. `loops::targets()` uses the same selection for
each built-in type signature and supplies the table to Python. Include
the instruction sets the build contains in priority order, even when
a CPU mask leaves only the baseline enabled. For wrappers that call
the strided math routines, check which variants those routines actually
compile. Calls without a dispatch choice have no entry. The Python
table describes the choices. Editing it cannot redirect a native call.

Run both `test_simd.py` and `test_simd_module.py` and the
[direct comparisons](../tests/differential/simd.py). The latter check
every intrinsic, including the bytes written by stores. Read exception
flags immediately after the operation. Even an unused result can change
the flags if the compiler evaluates an extra floating-point operation.
Check an optimized build as well as the development build.

## Functions, methods and types

```rust
/// `np.example(a, /, *, dtype=None)`
pub fn example<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a, dtype] = args.parse("example", ["", "$dtype"])?;
    let array = as_any_array(a.expect("a required argument"))?;
    let dtype = DTypeArg::optional(dtype)?;
    ...
}
```

* Module functions have the signature above, methods get `slf: &Bound<'py, T>` instead of
  `py`. The tables have groups for those without keyword arguments, with just one argument and
  with none: `positional { … }`, `one { … }` and `none { … }`. CPython checks that itself, and
  the message is like NumPy's if the flags of the functions are the same. `__class_getitem__`
  comes after `class { … }`.
* `functions!(m => { "name" => function, … })?` adds functions to a module;
  `slot!`, `methods!` and `getset!` (`"name" => get, set set;`) make the parts of types.
  `slot!` has a form for every kind of slot, see `support/slots.rs`.
* Types are `static`s of type `StaticType` that `ready` fills in once
  (`support/types.rs`). If their instances hold a Rust value and nothing else, use
  `Instance<T>`. `iter/broadcast.rs` and `busday.rs` are good examples.
* `m.setattr(…)`, not `m.add(…)`, which would create an `__all__`.

### Arguments

`Args` has one parser for each of NumPy's, because their messages differ:

| NumPy | here |
|---|---|
| `npy_parse_arguments` | `parse(func, […])`, `parse_required(func, [required], [optional])` with `"|name"` for optional, `"$name"` for keyword-only and `""` or `"|"` for positional-only parameters |
| `PyArg_ParseTupleAndKeywords` | `parse_c(func, [required], [optional])` |
| `PyArg_ParseTuple` | `exactly::<N>(func)`, `between(func, min, max)`, `one`, `none` |
| `NpyArg_ParseKeywords` | `parse_keywords([…])` |

`parse` complains about missing arguments before anything is converted. NumPy does it the
other way round, which matters if both are wrong; `parse_with` offers that.

The converters of `conversion_utils.c` are in `support/convert.rs`: `axis_arg`,
`multi_axis_arg`, `normalize_axis`, `shape_arg`, `bool_arg`, `int_arg`, `c_int_arg`,
`order_arg`, `casting_arg`, `sortkind_arg`, `clipmode_arg`, `copy_arg`, `out_arg`,
`text_arg`, `buffer_arg` and so on. Dtype arguments go through
`descr::construct::{from_object, optional_descr, DTypeArg}`.

### Errors and warnings

* `.or_raise()?` turns an engine error into the Python exception, `support::foreign`
  carries a Python exception through the engine.
* `.or_raise_for(ufunc)?` is for calls of a ufunc: exceptions about missing loops and
  casts have an attribute with the ufunc.
* `support::{deprecated, runtime_warning, warn_with}` emit warnings, which can raise.
* `support::to_pyerr` knows about NumPy's own exceptions; the engine has to use the
  right `ErrorKind`.
* Messages are part of the behaviour: copy them from the C source.

## Arrays

* `Arr`, `Descr` and `Obj` are bound references. `ArrayMethods` has `dims()`, `strides()`,
  `data()`, `dtype()` (the engine's), `descr()` (the Python object), `flags()`, `size()`.
* `arr.raw()` is the engine's view of an array. It borrows the array, because a
  `RawArray` does not keep memory alive; `.raw().detached()` is for when something else
  does.
* **Making arrays** (`array/ctors.rs`): `as_any_array(obj)` is `np.asanyarray`,
  `from_any(obj, &wanted, min_dims, max_dims, requirements)` is `PyArray_FromAny`,
  `as_array_of(obj, &dtype, flags)` is `PyArray_FROM_OTF`, `PyArray::from_allocated`
  takes over an engine result, `PyArray::{empty, zeros}`, `allocate`, `new_like`,
  `new_copy` and `view_memory` do what their names say.
* **Assigning** (`array/assign.rs`): `copy_object(array, value)` is `array[...] = value`,
  `copy_array` is `PyArray_CopyInto`.
* **Subclasses** (`array/wrap.rs`): `find(&inputs)` looks for `__array_wrap__`,
  `apply(…)` calls it. `ArrayMethods::is_base_class` tells whether there is any need.
* **Single elements** (`array/element.rs`): `getitem`, `setitem`, `getitem_of`,
  `for_each`; `array/coercion.rs` has `pack` (any object into an element) and `discover`
  (the dtype and shape of nested sequences).
* **0-d results**: `scalar::api::unwrap_0d(array)` is `PyArray_Return`,
  `scalar::api::from_memory` is `PyArray_Scalar`.
* `PyDescr::from_dtype(py, &dtype)` returns *the* object of a dtype, `PyDescr::builtin`
  that of a type number.
* `__array_function__` overrides of C functions with `like=`: `honour_like!`.

## The GIL

`detach_unless(py, needs_api, size, || …)` releases it for work on `size` elements,
unless there are too few or `needs_api`: elements of `object` arrays and of
`StringDType` can only be used with the GIL. Python code can run whenever something is
called or a reference goes away, so do not hold a borrow of a `RefCell` across that.

## Python code in between

Nearly every operation can run Python code before it is done: `__float__` of a value that is
stored, `__lt__` of an element, `__array_finalize__` of a result, a handler of warnings, a
`__del__`, or another thread as soon as the GIL is released. That code may do anything with
the arrays in use, for example `resize` them. These rules keep the memory valid:

* **What you have got from an array stays valid until the current call from Python
  returns**: addresses in its memory, `dims()`, `strides()`, `dtype()`, `descr()`. It may be
  out of date, though. After Python code has run, go on with one consistent set, such as
  the `raw()` from before; never combine the old dtype with the new strides.
* Whoever replaces a part of an existing object makes the object complete first and then
  gives the old part to `array::storage::release_part`. It is released when all calls that
  are running have returned. `support/calls.rs` explains how that works, and every
  `trampoline!` counts as a call.
* Whoever remembers the address of an array's memory for longer than a call has a `Pinned`
  reference to the array, not a `Py`: views, iterators, structured scalars, DLPack capsules.
  Whoever gives the address to others, as a buffer or a number, uses `note_export`. In all
  these cases, `resize` and `__setstate__` let the array keep its old memory for as long as
  it lives. `storage::keep` does the same with any object.
* The loops over objects have references of their own to the elements they work with
  (`object_ops.rs`), because a method can take its own object out of the array.
* The memory of a dtype object that arrays have (`is_used`) must not get another meaning.

`tests/memory` has programs that try to break this. They crash NumPy.

The extension installs its data allocator before creating any arrays. The default
handler and the public `PyDataMem_*` functions use CPython's raw memory domain.
The public functions release blocks directly. Only the handler can keep small
blocks for reuse because it receives the allocation size on release. The size
comes from storage owned by the array, independent of shape and dtype changes.
An external block with `OWNDATA` and no handler still needs C `free`. The
standalone Rust library continues to use the C allocator.

The address sanitizer also notices reads of released memory that do not crash. Rust does not link its
runtime into the extension, but that of GCC fits. `PYTHONMALLOC` makes it watch Python's objects, too:

```sh
RUSTFLAGS=-Zsanitizer=address cargo +nightly build -p rustynumpy-python --target x86_64-unknown-linux-gnu
# Copy target/x86_64-unknown-linux-gnu/debug/lib_rust.so over the file in python/rustynumpy that
# `tools/dev.py build` has made, and then:
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libasan.so.8 PYTHONMALLOC=malloc ASAN_OPTIONS=detect_leaks=0 \
    python tools/dev.py python tests/memory/run.py
```

CI also instruments the extension and the C layout probes together with the
Clang runtime, with [use-after-return detection](https://clang.llvm.org/docs/AddressSanitizer.html#stack-use-after-return-uar)
enabled. AddressSanitizer can allocate a local whose address escapes on
a [fake stack](https://github.com/google/sanitizers/wiki/AddressSanitizerUseAfterReturn).
Its address cannot measure space left on a native thread. On x86-64 and
AArch64 `support/recursion.rs` therefore compares the actual stack pointer
against the OS limit. Keep both the reserved space and the Python recursion
check. The probe constructs a self-referential dtype on two threads and
checks that both can make another dtype after the exception.

## Compiled callers

The two capsules in `_core._multiarray_umath` expose process-lifetime tables
of pointers. NumPy 2.5.3 numbers the array slots 0 through 378 and the ufunc
slots 0 through 48. Keep the unused positions empty. In `capi.rs`, `types`
installs the shared objects, and `slots!` maps the numbered functions in
each module. Check signatures, return values and reference counts against
the installed headers. A non-null slot alone says nothing about its type.

* An entry point that handles Python objects uses `capi::boundary` with the
  function's error return. This counts the call for deferred cleanup and
  restores Python exceptions. A raw inner loop can be called without the
  GIL. Follow its loop flags and keep the lifetime of its data explicit.
* For a descriptor borrowed from the caller use `descr`. When the API takes
  ownership use `take_descr`, including on errors. Both import a size set
  through `PyDataType_SET_ELSIZE` on a fresh flexible descriptor. Before
  treating subarray axes as storage, call `DType::check_storage`.
* `PyArray_Resize` counts the caller's existing references. Borrow its
  input for the call. Creating an owned reference first can cause a
  false rejection under `refcheck`. [The C resize probe](../tests/capi/resize.c)
  controls the number of owners separately from Python's evaluation stack.
* A client can read fields and advance an iterator through C macros.
  `iter/flatiter.rs`, `iter/broadcast.rs` and `ufunc/abi.rs` describe the
  layouts. On 64-bit CPython their public sizes are 2,632, 816 and 240
  bytes. Use the shared fields for mutable state. Keep any Rust-owned
  buffers referenced from these fields at stable addresses.
* The legacy dtype callbacks live in `capi/legacy.rs` and `capi/elements/`.
  For the modern interface see `capi/modern.rs` and `capi/methods.rs`.
  Keep externally owned state opaque. For example, the random callbacks
  must use the supplied bit generator and lock even for an unfamiliar
  generator.

Build and run [the compiled consumer tests](DOWNSTREAM.md) after changes.
`tests/capi/layout.py` checks the table positions before and after registering
types. It compiles `layout.c` against the wheel headers and against the
headers generated by `tools/vendor_numpy.py`. Extend the C probe for new
cases that Python code cannot exercise. Use separate processes for the
two implementations.

On x86-64 Linux, the [CI memory job](../.github/workflows/ci.yml)
instruments the Rust extension and both copies of the C probe with
AddressSanitizer. Set `CAPI_ASAN=1` only with the Clang runtime preloaded
and the Rust library built with `-Zsanitizer=address -Zexternal-clangrt`.
This covers direct field reads and writes in the C macros. The same job
then runs the compiled wheel checks on the instrumented extension.

## Names

NumPy's own Python files import the native modules by their usual names. The package is
called `rustynumpy` for the side-by-side build. With the Cargo feature
`as-numpy` it is `numpy`, which is what third-party wheels import.
Use the compile-time name throughout the extension.

* `package!()` is the name, `full_name!(".x")` a `&str`, `qualified!(".x")` a C string.
* `imported!(py, "._core._methods", "_mean")` gets something from a Python module of the
  package and remembers it, `imported_from!(py, "math", "gcd")` from another one.

## Policy

Behave like NumPy, odd results and messages included, unless that is unsafe or
undefined. Things that differ on purpose are listed in [DEVIATIONS.md](DEVIATIONS.md).
