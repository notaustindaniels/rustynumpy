# K-sort: sorting kernels  (crates/math/src/sorting/)

Port `_core/src/npysort/*.{cpp,hpp,h}`, `_core/src/common/numpy_tag.h` (the comparison rules) and `npy_sort.h.src`, for 2.5.3 (it has descending
sorts and new sort loops: read the source).
* `trait SortKey: Copy + 'static { fn lt(a: Self, b: Self) -> bool; }` for u8 (also used for bool), i8..u64, f16, f32, f64 (NaN last), c64, c128
  (lexicographic with NumPy's NaN rules), and newtypes for datetime/timedelta (`i64`, NaT last). `gt`/descending as NumPy defines it (where NaN/NaT go when
  descending!).
* Kernels, each as plain and "arg" version: quicksort (introsort as NumPy's generic code, median of 3, insertion sort below 16, heapsort at the depth
  limit), heapsort, timsort, mergesort, radixsort (8/16-bit and wherever NumPy uses it), introselect with the pivot cache (partition with several kth,
  including the dumb_select small-k path and NaN handling for the maximum), binary search left/right with and without sorter (`binsearch.cpp`, including its
  optimisation that keeps the last bounds for sorted keys).
  Signatures on slices or raw pointers, e.g. `pub fn quicksort<T: SortKey>(v: &mut [T], descending: bool)`, `pub fn argsort_quick<T: SortKey>(v: &[T], idx: &mut [i64], descending: bool)`,
  `pub unsafe fn searchsorted<T: SortKey>(side, arr: *const u8, arr_step: isize, n: usize, keys: *const u8, key_step: isize, m: usize, out: *mut u8, out_step: isize)`.
  Arg-sort ties must come out in exactly NumPy's order for its portable code (NPY_DISABLE_CPU_FEATURES, set by golden.py, disables the x86-simd-sort versions).
* Generic versions for items of any size with a fallible comparison (strings, void, objects): `generic::{quicksort, mergesort, timsort, heapsort, aquicksort, ..., introselect, binsearch}` taking
  a pointer, item size, count and `cmp: &mut dyn FnMut(*const u8, *const u8) -> Result<Ordering, E>` (generic E). The comparison may run arbitrary foreign code and may even modify the
  array: use only raw pointers and stay memory safe whatever it returns (inconsistent orders included); stop at the first error, leaving the data a
  permutation of the input. Also fixed-width string versions (`string_tag`, `unicode_tag` compare bytes / code points): fast paths with a length parameter.
* A dispatcher description: which algorithm `kind=` 'quicksort'/'heapsort'/'mergesort'/'stable' selects per type (radix for 16-bit and smaller, timsort otherwise), as functions
  `sort_kernel::<T>(kind, descending)`; W-sort will call them.
* Speed: `np.sort` of 1e6 random f64/i64/i32/f32 in real NumPy uses AVX-512/AVX2 quicksort (x86-simd-sort) and is 5-10x faster than introsort. For the *plain* (not arg) sort of
  integers and floats the result does not depend on the algorithm (apart from -0.0/0.0 and NaN payload order: check what matters), so provide a faster path: LSD/MSD radix sort for
  large arrays or a branchless/vectorised quicksort, whichever measures best with fastrel, and document the measurement. Same for partition if cheap.
Tests: golden records from real NumPy for sort/argsort/partition/argpartition/searchsorted: every kind, type, sizes 0..200 and 1000, 10^4; random, sorted, reversed, constant, few distinct
values, organ pipe, sawtooth, median-of-3 killer (np.random not needed; test_multiarray.py's TestMethods.test_sort*, test__median_of_medians, test_partition* have patterns), NaN/NaT/-0.0 mixed in; descending. Property tests with an inconsistent
and a failing comparison for the generic versions, under `cargo +nightly miri test` for a small subset if miri is installed.
