# Golden tests

A generator script calls real NumPy and records arguments and outcome of every call. A Rust
test replays the calls on the port and compares. Expected values never come from our own code.

## Example

`tools/golden/gen_shapes.py` (run with an interpreter that has numpy 2.5.3):

```python
"""Golden cases for transpose and broadcast_to."""

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "shapes")

for dtype in ALL_NUMERIC:
    for x in layouts(sample(dtype, (2, 3), g.rng)):
        g.case("transpose", np.transpose, x)
        g.case("broadcast_to", np.broadcast_to, x, shape=(4, 2, 3))
g.case("broadcast_to", np.broadcast_to, np.zeros((2, 3)), shape=(2, 4))  # an error
g.save()
```

`crates/core/tests/shapes.rs`:

```rust
use rustynumpy_testkit::{Value, golden, unknown};

#[test]
fn shapes() {
    golden!("shapes").layout().run(|case| match case.op() {
        "transpose" => Ok(case.arg(0).array().t().into()),
        "broadcast_to" => {
            case.arg(0).array().broadcast_to(case.kwarg("shape").shape()).map(Value::from)
        }
        other => unknown(other),
    });
}
```

`python tools/golden/gen_shapes.py` writes `crates/core/tests/golden/shapes.jsonl.gz` and prints
the cases, errors and share of the file per op; `--check` only tells whether the file is up to
date. Commit the generator and the file (limit 1 MiB, aim for 500 KiB).
`run_golden!("shapes", |case| ..)` is short for `golden!("shapes").run(..)`.

## Recording

* `g.case(op, fn, *args, **kwargs)` records the result or the exception, and all warnings.
  A lambda is fine as `fn`; whatever the Rust side has to know belongs into the arguments
  or the op name. Exceptions NumPy does not raise (`NameError`, ...) stop the generator.
* `mutates=1` or `mutates=("out",)` names arguments that the call writes to. Writing to
  others is an error. Functions that change the shape or flags of an argument (`resize`)
  have to be wrapped: work on a copy and return it.
* Arrays keep dtype, strides, offset, flags and the *whole* memory block they are views of,
  so pass `x[:4].copy()` rather than a slice of something big. Arguments that share memory
  still do in Rust: `g.case("add", np.add, a[:-1], a[1:], out=a[1:], mutates="out")`.
* An identical case is an error; for random sweeps use `Golden(..., duplicates="skip")`.
* Inputs: `ALL_NUMERIC`, `ALL_DTYPES` and shorter lists, `special(dtype)` (edge values),
  `sample(dtype, shape, rng)`, `layouts(a, only=, skip=)`. `g.rng` is seeded with the topic.
* Padding between fields is uninitialised in NumPy; `case` fills that of the arguments with a
  fixed pattern, so that files are reproducible.
* Subclasses (matrix, masked, record arrays) are refused: return their parts. `longdouble` is
  accepted while all values fit in a `float64`, which is what it is in the port.

## Replaying

* `case.arg(i)`, `case.kwarg("name")`, `case.opt_kwarg(..)`, `case.kwarg_or("axis", Axis::None,
  Arg::axis)` lead to an `Arg` with getters: `array opt_array arrays array_like operand index bool
  isize usize i64 f64 c128 bigint str bytes shape isizes axis dtype casting order items entries
  slice value`; `arg.opt(Arg::f64)` turns `None` into `None`. A getter that does not fit fails
  the case with a message. `operand`, `index` and `slice` give the types of the core crate.
* Return `Value::from(..)` of an array, number, string, dtype, `Vec`, tuple, `()`; also
  `Value::named` (namedtuple), `Value::dict`, `Value::bytes`.
* **Compared by default:** dtype (including the type number, so `long` is not `longlong`), shape,
  all bits (NaNs are equal, -0.0 is not 0.0, padding is ignored), error type and message,
  warnings in order, the memory of *all* arguments after the call, gaps included. Every
  argument has to be read with a getter (or `case.ignore_arg(name, reason)`); `has_kwarg`,
  `is_array` and the like do not count.
* **On request:** `.layout()` or `.layout_if(|case| ..)` adds strides, the writeable flag, and
  whether the result is a view of an argument, and of which part.
* NumPy scalars match 0-d arrays; Rust `bool`, `i64`, `f64` and `c128` match both the Python type and
  the NumPy scalar. Tuples and lists are not told apart. A `KeyError` message includes the quotes.
* `.ulp(n)` or `.tolerance(|case| match case.op() { "sin" => Tol::Ulp(1), _ => Tol::Exact })`; also
  `Tol::Close { rtol, atol }` and `Tol::Norm(t)` (relative to the largest element). Use the
  smallest bound that holds and say why in a comment.
* `.ignore_message(op, reason)` compares only the exception type.
* Elements of object arrays are the values of the default object runtime (`None`, `bool`, `int`,
  `float`, `complex`, `str`, `bytes`, `tuple`, `list`, dates, times, dtypes, NumPy scalars and
  arrays) and are compared by their `repr`. Others, such as dictionaries, fail with "not supported yet".
* An argument that is a single object, a list for example, is best recorded as an array of objects with
  one element: `Nested::from_object` makes of the element what `np.array` would.

## Debugging

A report lists the first mismatches with the case number:

```text
shapes: 2 of 213 cases failed (transpose 2/106)
  #12 transpose(int8[2, 3][3, 0, -7, 1, 0, 90] strides [1, 2])
      1 of 6 elements differ, first at [2, 0] expected -7, got 0
```

`GOLDEN_CASE=12 cargo test -p rustynumpy-core --test shapes -- --nocapture` runs one case and shows
everything; `GOLDEN_FILTER=trans` runs the ops containing that text.

## Kernels without arrays

Use `golden.write_records` with `golden.raw(values)` in the generator, and `golden_records!("topic")`,
`raw::vec::<f64>(&record["x"])`, `raw::one`, `raw::bytes`, `Ulp` and `Checker` in the test.

The harness is tested by `crates/testkit/tests/selftest*.rs` and `tools/golden/test_golden.py`.

## Random calls from Python

Golden tests compare the Rust crates with recorded results. `tools/fuzz/run.py` compares the finished Python
package with the installed NumPy, call by call:

```sh
python tools/fuzz/run.py --count 20000              # any function, ufunc, method, operator, index, dtype, ...
python tools/fuzz/run.py --only searchsorted        # names that contain a text
python tools/fuzz/run.py --seed 7 --all-cpu-features
```

`cases.py` makes lines of Python from the signatures of NumPy's functions, with arguments chosen by the names of
the parameters; many of the calls are wrong on purpose. Two processes execute them, and results (type, dtype, shape,
flags, strides, elements), errors, warnings and changed arguments have to be the same. The report groups the differences
by function and kind and shows the shortest case of each group. To try a case by hand, start Python in `tools/fuzz` and
paste it after `from prelude import *`. A seed always gives the same cases. If a function needs arguments that fit
together, add a method `call_<name>` to `Cases`; if a difference is intended, add it to `KNOWN` in `run.py` with the
reason. `--self` compares NumPy with itself and has to find nothing.
