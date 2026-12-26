# The Rust API

The crate `rustynumpy` is NumPy for Rust programs: the same functions, results, dtypes and
error messages as in Python, without Python and without `unsafe`. It is a safe layer on top of
`rustynumpy-core`, plus Rust versions of the functions that NumPy itself writes in Python.

```rust
use rustynumpy as np;
use rustynumpy::prelude::*;

fn main() -> np::Result<()> {
    let a = np::arange(12)?.reshape([3, 4])?;          // int64, like in Python
    let b = np::array([0.5, 1.0, 1.5, 2.0]);
    let c = &a * &b + 1;                                // broadcasting, NEP 50 promotion
    println!("{c}");                                    // [[ 1.   2.   4.   7. ] ...
    println!("{:?}", c.mean(axis(0).keepdims())?);      // array([[ 3. ,  6. , 10. , 15. ]])
    let column = c.get((.., 1))?;                       // a view, no copy
    let last: f64 = c.get((-1, -1))?.item()?;
    let mut d = c.clone();                              // O(1); copied when it is changed
    d.set((.., 0), 0)?;
    d.slice_mut((1.., 2..))?.fill(-1.0)?;
    for (x, y) in d.iter::<f64>()?.zip(column.iter::<f64>()?) { /* ... */ }
    let x = np::linalg::solve(&(np::eye(4, np::float64)? * 2.0), &b)?;
    let mut rng = np::random::default_rng(42);
    let noise = rng.normal(0.0, 1.0, [3, 4])?;
    Ok(())
}
```

## Arrays are values

There is one array type, `NdArray<'a>`, with two names:

* `Array` = `NdArray<'static>`: an array that shares the ownership of its memory.
* `ArrayView<'a>` = `NdArray<'a>`: may also borrow its memory from a Rust slice.

`NdArray` is covariant, so that a function that takes `&ArrayView<'_>` accepts `&Array`. It has
a dynamic dtype and a dynamic number of dimensions, like `np.ndarray`.

Basic indexing, `reshape`, `t()`, `field()` and so on return arrays that share the memory (with
an `Arc`), at no cost. Changing an array through `&mut` never shows in another one: if the memory
is shared, or borrowed, the array gets its own copy first, like with `Arc::make_mut`. This is the
one great difference to Python, where views see changes. In Rust that would be a data race waiting
to happen.

To write into a part of an array, borrow that part: `a.slice_mut(index)?` returns an
`ArrayViewMut<'_>`, which has `fill`, `assign`, `+=`, `sort` and other methods that change
elements. `ArrayViewMut::new(&mut slice, shape)` wraps memory of the caller. Functions with an
`out=` argument accept `&mut Array` and `&mut ArrayViewMut`.

Arrays are `Send + Sync`. Object arrays cannot be created: their elements belong to Python.

## Elements

`Element` is implemented for the Rust types of NumPy's numeric dtypes: `bool`, the integers,
`f16`, `f32`, `f64`, `c64`, `c128`.

* `a.item::<T>()?` converts an array with one element.
* `a.to_vec::<T>()?`, `a.iter::<T>()?` in C order. Both convert if the cast is safe
  (`np.can_cast(a.dtype, T)`), otherwise they return a `TypeError`: use `astype`.
* `a.typed::<T>()?` borrows an aligned array with exactly this dtype as a `TypedView<'_, T>` with
  `view[[i, j]]`, `iter()`, `as_slice()`. `typed_mut` does the same for changes.
* `Array::from(vec)` takes over the memory of a `Vec<T>`. `a.into_vec::<T>()?` gives it back.

The memory of boolean arrays only ever holds 0 and 1: whatever reinterprets bytes checks that.

Strings are `np::array(["a", "bc"])` (dtype `<U2`), and `to_vec::<String>()` reads them.

## Arguments

`impl ArrayLike` accepts arrays, views, references to them, Rust numbers, slices, `Vec`s and
nested Rust arrays.

A Rust number takes the role of a Python number: it adapts to the dtype of the other operands
(NEP 50), whatever its Rust type is. `&float32_array * 2.0` stays `float32`, and
`&int8_array + 300` is an `OverflowError`. A number becomes a real operand with `np::array(x)`.

`impl IntoDType` accepts `np::float32`, `"<M8[ns]"`, a `DType`, and `()` for the default.

`impl IntoShape` accepts `5`, `[2, 3]`, `(2, 3)`, slices, and `()` for no dimensions.

`impl IntoIndex` accepts an integer, a range, `..`, `NewAxis`, `Ellipsis`, an array or list of
integers, a boolean array, and tuples of these. Negative numbers count from the end, as in Python.
`(.., 0)`, `(1..-1, NewAxis)`, `(&mask, 2)`. Ranges with a step are written `s![1..10;2]` or
`s![..;-1]`; the macro also accepts whole indices: `s![.., 0, ..;2]`.

### Optional arguments

The last argument of a function that has keyword arguments in Python is `impl Into<Options>`, where
`()` means the defaults, the most common argument can be given directly, and everything else has a
method:

```rust
a.sum(())?;                                  // np.sum(a)
a.sum(0)?;                                   // np.sum(a, axis=0)
a.sum([0, 2])?;                              // np.sum(a, axis=(0, 2))
a.sum(axis(0).keepdims().dtype(np::float64))?;
a.std(axis(-1).ddof(1))?;
a.max(axis(0).where_(&mask).initial(0))?;
np::argsort(&a, Sort::new().axis(0).stable())?;
```

Each family of functions has one such type: `Reduce` (made by `axis(…)` or `Reduce::new()`),
`Sort`, `Call` (for ufuncs), `Join`, ...

### Ufuncs

Each ufunc is a function, `np::add(&a, &b)?`, and an object in `np::ufunc` that has the rest:

```rust
np::ufunc::ADD.call((&a, &b), Call::new().out(&mut c).where_(&mask))?;
np::ufunc::ADD.reduce(&a, axis(0))?;
np::ufunc::MULTIPLY.outer(&a, &b)?;
np::ufunc::ADD.at(&mut a, &index, 1)?;
```

## Errors

Functions return `np::Result<T>`; `np::Error` has the kind of exception that Python would raise
and NumPy's message. Operators panic with that message, because their traits leave no choice.
Warnings (such as NumPy's `RuntimeWarning: divide by zero`) are off unless the program installs a
handler; `np::errstate(...)` turns them into errors.

## Traits

* `Display` and `Debug` are `str(a)` and `repr(a)`.
* `==` is `np.array_equal`. Elementwise comparisons are functions: `np::equal(&a, &b)?`.
* `+ - * / % & | ^ << >> !`, unary `-`, and their assigning versions work for every combination of
  owned and borrowed arrays and Rust numbers. `/` is a true division and `%` has the sign of the
  divisor, like in Python.
* `for row in &a` goes over the first axis.

## Modules

`rustynumpy` has the names of `numpy`: the functions of `numpy` are in the crate's root,
`np::linalg`, `np::fft`, `np::random`, `np::polynomial`, `np::strings`, `np::ma`, `np::testing`,
`np::lib::{stride_tricks, format}`. `np::core` is the engine.
