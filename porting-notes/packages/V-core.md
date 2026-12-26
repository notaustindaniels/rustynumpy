# V-core: speed of the core loops, copies and creation functions  (crates/core)

First comparison of all statements of `tools/bench` with NumPy (26 Dec, `$S/bench0.txt`, one thread): geometric mean 1.22 of NumPy's time. Vector mathematics and sorting have packages of their own (V-exp, V-trig, V-sort), short calls from Python too (V-calls). Yours is everything else inside the core.
Start with a new run of the comparison on the merged state (`tools/bench/README` or the head of `tools/bench/run.py`), look for every statement slower than 1.3x, and find the reason with a profiler (`perf record`, or `valgrind --tool=callgrind` if there is no `perf`), never by guessing. Known so far:
* **Copies between different memory orders** (`NdArray::assign` from C order to a transposed array: 64^3 c16 1600 us, NumPy 290 us; fft over the first axis, `transpose().copy()`, `stack(axis=1)` 2.9x, `pad` 1.7x): NumPy orders the axes of a copy by the strides of the
  *destination* alone (`PyArray_AssignArray`, `raw_array_assign_array`, `PyArray_PrepareTwoRawArrayIter`: read it), our `LoopNest` with `NestOrder::Any` lets C order win when both disagree. Check overlap handling before you change the order. Think about blocking for large transposed copies: NumPy has none, so it is a chance to be faster.
* `reshape` 3.8x, `a[:, 3]` 3.1x, `frombuffer` 3.7x, structured field 3.6x: probably the creation of the view object (see V-calls), but check the core part (`Dims` copies, `Arc` counts, flags).
* sum of 10 numbers 2.4x, `np.dot` of 1000 numbers 1.8x, `linalg.norm` 3.6x: set-up cost of a reduction and of a call into BLAS.
* `divmod`, `remainder`, `floor_divide` of i8 2.1x: NumPy divides by an invariant scalar with a multiplication (`npyv_divisor`) and with vectors on AVX-512; look at `loops_modulo` and `loops_arithmetic.dispatch.c.src`.
* fancy indexing with few indices 2x, `lexsort` 1.6x, object addition 1.9x, StringDType addition 1.6x, `strings.upper` 1.7x.
* `searchsorted` belongs to V-sort.
* `crates/lib` (measured by its authors on a busy machine): `unique` of f8 31 ms against 7 ms for 10^6 numbers and with index, inverse and counts 129 against 55; `isin(kind="sort")` 164 against 46; `Vectorize` 3x slower per call; `busday_offset` 2.4x; `add.reduce` of a single element 3.3x.
  The sorted ones profit from V-sort first (argsort), so measure again after it.
* Threads: nothing in the ufuncs uses more than one thread in NumPy either; leave it so. BLAS uses threads for large products: measure `matmul`, `dot`, `gemv`, `syrk` for small shapes (2x2 to 32x32), too, where the set-up counts.
Target: no statement of `tools/bench` slower than 1.3x unless you explain why; no statement slower than before. All golden tests stay exact at all CPU levels.
