# rustynumpy

NumPy for Rust: n-dimensional arrays with the functions, dtypes, results and error messages of
[NumPy](https://numpy.org) 2.5, in safe Rust and without Python.

To use the current development version, add the following to `Cargo.toml` and use Rust 1.101 or newer.

```toml
[dependencies]
rustynumpy = { git = "https://github.com/notaustindaniels/rustynumpy" }
```

```rust
use rustynumpy as np;
use rustynumpy::prelude::*;

fn main() -> np::Result<()> {
    let a = np::arange(12)?.reshape((3, 4))?; // int64, as in Python
    let b = np::array([0.5, 1.0, 1.5, 2.0]);
    let mut c = &a * &b + 1; // broadcasting
    println!("{c}");
    // [[ 1.  2.  4.  7.]
    //  [ 3.  6. 10. 15.]
    //  [ 5. 10. 16. 23.]]

    println!("{:?}", c.mean(np::axis(0).keepdims(true))?);
    // array([[ 3.,  6., 10., 15.]])

    let last: f64 = c.at((-1, -1))?;
    c.set(s![1:, ::2], 0)?; // c[1:, ::2] = 0
    *c.slice_mut((.., 1))? *= last; // c[:, 1] *= last
    c.update(c.greater(100), |large| large - 100)?; // c[c > 100] -= 100
    assert_eq!(c, [[1, 46, 4, 7], [0, 38, 0, 15], [0, 130, 0, 23]]);
    Ok(())
}
```

## Coming from Python

| Python | Rust |
| --- | --- |
| `np.array([[1, 2], [3, 4]])` | `np::array([[1, 2], [3, 4]])` |
| `np.zeros((2, 3))` | `np::zeros((2, 3), ())?` |
| `np.ones(5, dtype=np.float32)` | `np::ones(5, np::float32)?` |
| `np.arange(1, 10, 2)` | `np::arange((1, 10, 2))?` |
| `a[1, 2]` | `a.get((1, 2))?`, or `a.at::<f64>((1, 2))?` for a number |
| `a[1:-1, ::2]` | `a.get(s![1:-1, ::2])?` |
| `a[..., None]` | `a.get(s![..., None])?` |
| `a[a > 0]` | `a.get(a.greater(0))?` |
| `a[[0, 2, 2]]` | `a.get([0, 2, 2])?` |
| `a[i] = x` | `a.set(i, x)?` |
| `a[i] += x` | `*a.slice_mut(i)? += x` |
| `a[mask] *= 0.5` | `a.update(&mask, \|x\| x * 0.5)?` |
| `a[:] = b` | `a.assign(&b)?` |
| `a["x"]` | `a.field("x")?` |
| `a + b`, `a / 2`, `-a`, `~a` | `&a + &b`, `&a / 2`, `-&a`, `!&a` |
| `a ** 2`, `a // 2`, `a @ b` | `a.pow(2)`, `a.floor_divide(2)`, `a.matmul(&b)` |
| `a == b`, `a < b` | `a.equal(&b)`, `a.less(&b)` |
| `np.array_equal(a, b)` | `a == b` |
| `a.T`, `a.shape`, `a.dtype` | `a.t()`, `a.shape()`, `a.dtype()` |
| `rows, columns = a.shape` | `let [rows, columns] = a.dims()?;` |
| `x, y = a` | `let [x, y]: [f64; 2] = a.unpack()?;` |
| `for row in a:` | `for row in &a` |
| `float(a)`, `a.tolist()` | `a.item::<f64>()?`, `a.to_vec::<f64>()?` |
| `if a.any():` | `if a.any(())?.truth()?` |
| `a.sum()`, `a.sum(axis=0)` | `a.sum(())?`, `a.sum(0)?` |
| `a.sum(axis=(0, 1), keepdims=True)` | `a.sum(np::axis([0, 1]).keepdims(true))?` |
| `a.std(ddof=1)` | `a.std(np::Var::new().ddof(1))?` |
| `np.concatenate([a, b], axis=1)` | `np::concatenate([&a, &b], 1)?` |
| `np.where(mask)` | `np::nonzero(&mask)?` |
| `np.add(a, b, where=mask)` | `np::ufunc::ADD.call((&a, &b), np::Call::new().where_(&mask))?` |
| `np.add(a, b, out=c)` | `np::ufunc::ADD.call_into((&a, &b), &mut c, ())?` |
| `np.add.reduce(a)`, `np.add.at(a, i, 1)` | `np::ufunc::ADD.reduce(&a, ())?`, `np::ufunc::ADD.at(&mut a, i, 1)?` |

Four rules explain most of it:

* **`()` means "the default".** Optional arguments of Python come last, as one argument. It is
  `()`, or the value that is given most often (`0` for `axis=0`), or a value like
  `np::axis(0).keepdims(true)` that names the others.
* **Operators panic, functions return a `Result`.** This is so for the methods, too, that stand
  for an operator which Rust does not have: `equal`, `less`, `pow`, `matmul` and so on. The
  messages are those of NumPy.
* **A Rust number is a Python number.** It adapts to the dtype of the array, whatever its Rust
  type is: `&a * 2.0` stays `float32` if `a` is.
* **Parts of arrays are copies as soon as something changes.** They take no time, but a change of
  the array does not show in them, unlike in Python. To write into a part, borrow it with
  `slice_mut`, or use `set` and `update`.

And a few things are easy to miss:

* `1 / 2` is 0 in Rust before any array sees it.
* A single `bool` is not accepted as an array or index: in Python, `a[True]` or `a + (x == y)`
  are mostly mistakes. It can be stored: `mask.set(0, true)?`.
* Warnings like "divide by zero encountered" go nowhere until the program says where to, with
  [`warnings::set_handler`]. [`errstate`] makes errors out of them.
* `np::array([])` does not say what is missing in it; write `np::zeros(0, ())?`.
* Arrays of Python objects do not exist.

## Examples

The folder `examples` has 25 small programs, among them k-means, principal components, a heat
equation, images, calendars and tables. The comment at the top of each is the same program in
Python, and a test compares what both of them print. To run one:

```sh
cargo run --example kmeans
```

## Dtypes

The Rust types of elements have the same names as the dtypes: `np::float32` is `f32`.

| | dtype |
| --- | --- |
| `np::array([1, 2])`, `np::array(1)`, `np::arange(5)?` | `np::int64`, though these are `i32` in Rust |
| `np::array(vec![1, 2])`, `np::array(&slice_of_i32)` | `np::int32`: data keeps its type |
| `np::array(vec![0usize])` | `np::int64` |
| `np::array([0.5])`, `np::zeros(5, ())?` | `np::float64` |
| `np::array([1.0f32])` | `np::float32` |
| `np::array([true])`, `a.equal(&b)` | `np::bool_` |
| `np::array(["one", "two", "three"])` | `"<U5"`: strings of up to 5 characters |
| `np::zeros(3, [("x", "f8"), ("name", "U10")])?` | elements with fields |
| `np::datetime64("2024-02-29", ())?` | `"datetime64[D]"` |

## Features

* `ndarray017`: conversions from and to the arrays of the crate `ndarray` without copying.
* `num-complex04`, `half2`: the types of these crates as elements.
* `regex` enables `np::fromregex`.
* `unstable-engine` exposes the underlying `rustynumpy-core` API, which can change in any release.

## Stability

Until version 1.0, a new minor version may change the interface. What NumPy may change in any of its
versions, may change here, too: how arrays are printed, the texts of messages, and the last digits
of results.

This is a derived work of NumPy, under its licence (BSD 3-Clause). It is not affiliated with or
endorsed by the NumPy project.
