# F0-kit: the golden test harness for arrays  (tools/golden/golden.py, crates/testkit/src/)

Everyone who ports array functions will use this to replay real NumPy calls, so it must be complete, pleasant and strict. `golden.py` (raw kernel records) and `testkit::raw` exist; keep them working and add the array level.

Python side (golden.py):
* `g = Golden(crate, topic)`; `g.case(op, fn, *args, **kwargs)` runs `fn(*args, **kwargs)` on real NumPy and records op name, encoded arguments, and the outcome: result, or exception (class name, message), and all warnings raised (category name, message) in order; `g.save()`.
  `g.case(..., mutates=(0, "out"))` also records those arguments after the call. Arguments are encoded before the call.
* Array encoding keeps everything visible to the callee: dtype (NumPy `descr`/type string incl. byte order, datetime units, structured dtypes with offsets/titles/itemsize/align, subarrays, `S`/`U`/`V` sizes, StringDType with na_object and coerce, object arrays of ints (any size)/floats/complex/str/bytes/bool/None/nested lists), shape, strides, offset
  into the base buffer, the base buffer's bytes, writeable flag. Two arguments that share memory stay shared (same buffer id), so overlapping in/out cases can be tested.
* Scalars: Python bool/int (any size)/float (exact, inf/nan)/complex/str/bytes/None/slice/Ellipsis/newaxis/tuple/list, NumPy scalars (as 0-d with a "scalar" mark), dtype objects and scalar types, NumPy's `_NoValue`.
* Results: arrays (dtype, shape, C-order bytes, C/F contiguity and strides order so that memory layout can be checked, "scalar" mark), scalars, None, str, tuples/lists/namedtuples/dicts of these.
* Input generators everyone needs: `ALL_NUMERIC`, `ALL_DTYPES`; `layouts(a)` yields the same values as C-ordered, Fortran, strided (gaps), reversed, transposed, unaligned, byte-swapped, broadcast (0 strides), read-only variants; `special(dtype)` interesting values; `sample(dtype, shape, rng)`.
* Reproducible output, a size report, and a check that no case is silently identical to another one.

Rust side (testkit):
* `Case` with `op()`, `arg(i)`, `kwarg("axis")`, typed getters that give clear panics: `.array()`, `.operand()` (array or weak scalar), `.isize()`, `.opt_isize()`, `.axis()`, `.f64()`, `.bool()`, `.str()`, `.shape()`, `.dtype()`, `.casting()`, `.order()`, `.index()`..., defaulting helpers (`kwarg_or`).
* `run_golden!("topic", |case| match case.op() { "add" => np_add(..).map(Value::from), other => unknown(other) })` : the closure returns Result<Outcome>; compares with the record: arrays (dtype, shape, bits; all NaNs equal; layout when asked), scalars, tuples, None; errors by kind *and* message; warnings captured through `rustynumpy_core::warnings` by category and message;
  mutated arguments. Reports every mismatch compactly (op, arguments abbreviated, first differing index with both values, both dtypes/shapes), counts, and fails if nothing ran or an op is unknown.
  Options: `.ulp(n)` or a per-op closure for tolerances, `.ignore_message(op)` (must give a reason string), filter by environment variable `GOLDEN_FILTER=op substring` and `GOLDEN_CASE=<number>` to debug one case with full details.
* Object arrays need the object runtime (package F-object, later): decode them through `rustynumpy_core::object` as far as it exists and return a clear "not supported yet" for the rest.
The core API is being extended in parallel (error kinds, Operand, Index); use only `NdArray`, `DType`, `Scalar`, `Error`, `warnings` as they are now, through public methods, in one small adapter module, so that changes are easy to follow. If something you need is missing in core, add it in core with a test and report it.
Prove it with `tools/golden/gen_testkit_selftest.py` + `crates/testkit/tests/selftest.rs`: round trip of every encodable value, array layouts reproduced exactly (compare strides, flags, shared memory), and tests that the comparator *fails* for each kind of difference (dtype, shape, one bit, sign of zero, error kind, message, missing warning, extra warning, memory layout).
Write `docs/TESTING.md`: a one-page guide with a complete small example (generator + Rust test).
