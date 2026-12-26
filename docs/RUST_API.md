# The Rust library: how it is made

The crate `rustynumpy` is NumPy for Rust programs. Its [README](../crates/rustynumpy/README.md) is
for those who use it; this page is for those who add functions to it.

Someone who knows NumPy should find every function under its name, call it without reading the
documentation, and get the same numbers, dtypes and error messages. Everything below follows from
that, and from what is usual in Rust.

## Where things are

| | |
| --- | --- |
| `array/` | `Array`, `ArrayView`, `ArrayViewMut` and their elements: the memory model |
| `args/` | what functions accept: arrays, indices, shapes, axes, options, outputs |
| `calls/` | the bridge to the engine, by topic: one safe function for each `unsafe` one of `rustynumpy-core` |
| `ufunc/` | ufuncs, as functions and as objects |
| the other modules | the functions of NumPy by topic, much like its own Python files; the first line of a module names that |

`#![deny(unsafe_code)]` holds everywhere but in `array/`, `element.rs` and `calls/`. A function
that needs something new from the engine gets a new function in `calls/`, which checks whatever
its `// SAFETY:` comment claims, and a line in the table of `calls/tests/`, which calls it with random
arrays of all dtypes and memory layouts. The types and functions of `rustynumpy-core` and of the kernels
never appear in the public interface.

`lib.rs` exports everything that is `pub` in the modules with functions, so only functions of NumPy
and their options may be `pub` there. What other modules of the crate use is `pub(crate)`.

## Three kinds of arrays

* `Array` owns its memory, together with its clones and views. It is the only one whose elements can
  be changed: it copies them first if somebody else has them, too.
* `ArrayView<'a>` can only be read. It shares the ownership, or borrows a slice.
* `ArrayViewMut<'a>` borrows elements for changes, usually a part of an `Array`.

`Array` dereferences to `ArrayView`, as `String` does to `str`: methods that only read are methods of
`ArrayView`.

What a function returns:

* An `Array`, if it is something new.
* An `ArrayView<'a>`, if it may share its memory with the argument, like `reshape` and `diagonal`.
  Such a function takes `impl IntoView<'a>`, others take `impl ArrayLike`.
* `Arrays`, if NumPy returns a tuple or list whose length depends on the data (`nonzero`,
  `meshgrid`), `Arrays<ArrayView<'a>>`, if these are parts of one argument (`split`), and a Rust tuple
  if it always has two. More than two results get a struct with the names that they have in NumPy,
  marked `#[non_exhaustive]` (`SvdResult { u, s, vh }`).
* A Rust number, `bool`, `usize` or `String` only where the result can be nothing else:
  `array_equal`, `ndim`, `shares_memory`. A sum is an `Array`, also a single one: its dtype is only
  known at run time. `item()` converts it.

## Arguments

| in Python | here |
| --- | --- |
| `a`: array_like | `impl ArrayLike`; in the function: `a.asarray()`, or `a.operand()` for a ufunc, so that numbers adapt |
| a value to be stored, `fill_value` | `impl Value`: also a single `bool` |
| a list of arrays | `impl ArrayList`; in the function: `arrays.views()` |
| `*operands` | `impl ArrayList` as well, but `operands.arguments()`: a single array is one operand, not a list of its rows |
| `shape`, `reps`, `n`: ints | `impl IntoShape`, `impl Integer` |
| an integer that can be left out (`k=0`, `decimals=0`) | `impl IntoInteger`: also `()` |
| a number that can be left out (`rcond=None`, `d=1.0`) | `impl IntoFloat`: also `()` |
| `axis`: int, tuple or None | `impl IntoAxes`, if it is no option |
| something for all axes, or for each of them (`bins` of `histogram2d`, `*varargs` of `gradient`) | `impl PerAxis`, as an option: `per_axis` |
| `dtype` | `impl IntoDType` |
| an index | `impl IntoIndex<'i>` |
| one of a few strings (`mode="wrap"`) | an enum, like `ClipMode`; or `&str`, if NumPy has many of them (`method=` of `percentile`, `mode=` of `pad`) |
| a function | `impl FnMut(..)` |

The arguments have NumPy's names and order. Those that Python requires come first. Everything that
is optional is one last argument `options: impl Into<Options>`:

```rust
a.sum(())?;                                      // the defaults
a.sum(0)?;                                       // the first optional argument of the function
a.sum(np::axis(0).keepdims(true))?;              // all others by name
np::linspace(0, 1, np::Linspace::new().num(11).endpoint(false))?;
```

* `()` always works.
* A bare value stands for the first optional argument in Python, whatever it is: the axis of a
  reduction, `n` of `diff`, `bins` of `histogram`, `full_matrices` of `svd`.
* The type is named after the function, in `CamelCase`. Functions with the same options share one
  (`Reduce`, `Var`, `Sort`, `Accumulate`, `Join`); an option that a function of such a group does not
  have is a `TypeError` with the text of Python (`Reduce::only`).
* The macro `options!` in `args/options.rs` defines them. Its documentation has the rules.
* A single optional argument needs no options type if its type has a natural default:
  `impl IntoAxes`, `impl IntoDType`, `impl IntoInteger`, `impl IntoFloat`, `impl Into<Order>`, or an enum with
  `From<()>`: `np::zeros(shape, ())?`, `np::tril(a, 1)?`, `np::convolve(a, v, ConvolveMode::Same)?`. If
  the default of the function is another one, there is an options type: `np::correlate` starts with
  `Valid`.
* Options that hardly anybody uses, since there is another way, are left out: `out`, `subok`, `like`,
  `device`, and what is easy to do afterwards. If nothing remains, the function has no last argument.
* A keyword of Rust gets an underscore: `where_`, `r#type` is never needed.

**An option never changes what a function returns.** Where it does in Python, there are several
functions. If NumPy has names for them, these are used: `np.unique(a, return_counts=True)` is
`np::unique_counts(&a, ())`, `np.linalg.svd(a, compute_uv=False)` is `np::linalg::svdvals(&a)`.
Otherwise the name says what comes in addition: `np::linspace_step`, `np::average_with_weights`.

**A single `bool` is not an array.** In Rust, `a == b` is one `bool`, but whoever knows Python writes it
for an array of them. So `np::sum(a == b, ())` must not compile.

## Results

* The order of the operations is that of NumPy's Python code, which is in `python/rustynumpy`: then
  the dtypes are the same, and the results to the last digit. Read it before you write the function,
  and translate it; do not reconstruct it from the documentation. Shortcuts that only make Python
  faster can go.
* Calculate with arrays, as the Python code does (`&a - &mean`, `np::multiply(..)`), or with
  the functions in `calls/`. Loops over single elements are for functions that need them, and convert the array to
  one of a few dtypes first. Operators panic, so use functions wherever the arguments of the
  caller could make them fail.
* `args::along(axis, item)` is an index for a single axis (`a[..., :-1, :]`), and
  `args::distinct_axes` is `normalize_axis_tuple`.
* A Rust number in a calculation is a Python number: `&a * 2.0` keeps the dtype of `a`. A number that
  is an array of one element in NumPy (`np.float64(2)`, the result of a sum) has to be an `Array` here
  as well, so that it counts for the dtype.
* What NumPy does with subclasses, object arrays, `__array_function__` and the masked array inside of
  ordinary functions does not matter.

## Errors and warnings

* Every public function that can fail returns `np::Result`, has `#[track_caller]`, and gets the location
  of the caller into the error by using `?` on an `engine::Error`. A closure in between loses the
  location. Functions inside of the crate return `engine::Result`.
* The class and the text are those of NumPy: `engine::Error::value("...")`, `type_`, `index`, ... The
  names of parameters in a message stay as they are in Python, unless that would mislead.
* The operators panic, and with them the methods that stand for operators which Rust does not have
  (`equal`, `less`, `pow`, `matmul`, `floor_divide`, `abs`, ...). Nothing else does, except for an
  index in brackets, for `np::array` without memory, and for bugs in the program that no input can
  cause.
* `warnings::warn(kind, text)` reports a warning of NumPy. Programs do not see them unless they ask.

## Documentation

Each function has:

1. A first sentence that begins with the Python signature: `` `np.diff(a, n, axis)`: the differences
   between neighbours. ``
2. An example that is worth reading, with a visible result. It runs as a test.
3. What is different from Python, if anything is.
4. `# Errors`: when it fails, in a sentence.

`#[doc(alias = "...")]` helps to find what has another name. Methods of arrays refer to the function:
``/// `a.clip(...)`, see [`np::clip`](crate::clip).``

## Tests

* `tests/numpy/<module>.rs` compares with NumPy. Python and Rust are next to each other:

  ```rust
  #[test]
  fn differences() {
      let t = test!(differences);
      let a = t.given("a = rng.integers(0, 9, size=(3, 5))");
      t.check("np.diff(a)", np::diff(&a, ()));
      t.check("np.diff(a, 2, axis=0, prepend=1)", np::diff(&a, np::Diff::new().n(2).axis(0).prepend(1)));
      t.fails("np.diff(a, -1)", np::diff(&a, -1));
  }
  ```

  `python tools/expected_values.py <module>`, with NumPy 2.5.3 installed, stores the results; the
  tests themselves need neither. Every function has a test, and every option, the common dtypes
  (integers, `f4`, complex numbers, where they matter also strings and dates), empty arrays, arrays
  without dimensions, NaN, and the errors. `t.warns("...", || ...)` compares the warnings.
* `tests/usage.rs` has programs as people write them. It is about type inference: whatever works there
  has to go on working.
* `src/rejected.rs` has programs that must not compile.
* `tests/memory.rs` tries to break the memory model, also under Miri.
* `src/calls/tests/` calls each function of `calls/` with random arrays. The results are not
  checked, but Miri and the address sanitizer notice whether the engine touches memory that it must
  not. After a change there: `COUNT=20 cargo +nightly miri test -p rustynumpy --lib calls`.

## What is left out

* `matrix`, `bmat`, `char` and other things that NumPy keeps for old programs only.
* What is about Python: `nditer`, `frompyfunc`, `vectorize`, `ctypeslib`, `get_include`, `from_dlpack`,
  object arrays.
* What Rust has already: iterators are there instead of `ndenumerate` and `flatiter`.
