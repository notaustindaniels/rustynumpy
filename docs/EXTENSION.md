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
| `datetime/`, `busday.rs` | conversions of dates and times, business days |
| `object_ops.rs` | what the engine may ask of Python objects |
| `testing/` | the native modules that only NumPy's own tests use |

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
  `py`. Class methods come after `class { … }` in `methods!`.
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

## Names

NumPy's own Python files import the native modules by their usual names. The package is
called `rustynumpy`; with the Cargo feature `as-numpy` it is `numpy`, which is how
NumPy's test suite runs against it. Never write the name of the package down:

* `package!()` is the name, `full_name!(".x")` a `&str`, `qualified!(".x")` a C string.
* `imported!(py, "._core._methods", "_mean")` gets something from a Python module of the
  package and remembers it, `imported_from!(py, "math", "gcd")` from another one.

## Policy

Behave like NumPy, odd results and messages included, unless that is unsafe or
undefined. Things that differ on purpose are listed in [DEVIATIONS.md](DEVIATIONS.md).
