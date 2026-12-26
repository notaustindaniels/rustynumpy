# V-sort: sorting with AVX2 and AVX-512  (crates/math/src/sorting/)

`np.sort`, `np.argsort`, `np.partition` and `np.argpartition` of numbers. NumPy uses the library x86-simd-sort on CPUs with AVX2 and AVX-512 (`_core/src/npysort/x86_simd_*.dispatch.cpp`, `x86-simd-sort/` below
`$S/ref/numpy-2.5.3/numpy/_core/src/npysort/`; Highway's VQSort only on ARM and others). 1,000,000 random numbers, NumPy / port in ms: sort f8 6.4 / 13, f4 6.3 / 12.6 (axis -1), i8 3.0 / 5.5, i4 1.45 / 4.5; partition f8 1.6 / 11.8;
100,000 numbers: argsort f8 2.7 / 17, argsort i8 2.8 / 6.0.
The crate has portable ports of NumPy's algorithms, a quicksort of its own with AVX-512 for i32 and i64 (`avx512.rs`, also used for floats through an order-preserving mapping), and a radix sort for small integers and 32 bit numbers.

* Port x86-simd-sort to Rust with `std::arch` (stable since Rust 1.89): the partition with `compressstoreu` (AVX2: permutation tables), pivot selection, the bitonic networks for up to 128 or 256 items, NaN handling, `argsort`
  (`xss-common-argsort.h`), `select` (partition) and `argselect`, for 16 bit (AVX512_ICL, AVX512_SPR), 32 and 64 bit types, for AVX-512 and AVX2 as NumPy's dispatch files choose them. The licence is BSD-3-Clause: keep its notice
  (LICENSES/ and the head of the files).
* **Same results as NumPy on the same CPU.** For `argsort` and `partition` the order of equal items, and the arrangement on both sides of `kth`, show the algorithm. If the port follows the library exactly (the pivots are
  not random: check `get_pivot`), the results become identical to those of NumPy with all CPU features; prove it with golden records made without `NPY_DISABLE_CPU_FEATURES` (one set for AVX-512, one with
  `NPY_DISABLE_CPU_FEATURES="AVX512F ..."` for AVX2). At `RUSTYNUMPY_CPU=base` and `v2` everything stays as it is, identical to NumPy's portable code.
* Then decide by measurement which of the existing fast paths remain (radix sort of 8 and 16 bit numbers is faster than NumPy; keep what wins if the result cannot be told apart).
* `searchsorted` of i8 keys is 1.3 to 2x slower than NumPy's: look at `search.rs` (branches, prefetching of sorted keys).
* All `unsafe` with its reason; every partition loop proves its bounds in comments and asserts lengths at the entry. Fuzz: all types, lengths 0..600 and random larger ones, few distinct values, sorted, reversed, organ pipes, NaNs of both signs, infinities, both zeros;
  the result is a permutation of the input and ordered; a guard page or canary around the buffers.
* Tests of the existing files under `crates/math/tests/k_sort/` stay green at all CPU levels (`--profile fastrel`, `RUSTYNUMPY_CPU=base|v2|v3|v4`).

Target: at most 1.3x the time of NumPy with all CPU features for 1000 to 1,000,000 numbers, and no loss for 1 to 16 numbers.
