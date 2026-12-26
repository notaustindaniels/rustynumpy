# K-sort: notes of its authors

use rustynumpy_math::sorting::{self, generic, string, ...};
Items are contiguous, aligned, native byte order (searches take any step and alignment).

SortKind { Quick, Heap, Stable }   // Heap == Quick in NumPy 2.5; "mergesort" == Stable
Algorithm { Introsort, Timsort, Radixsort };  Side { Left, Right }
Datetime(pub i64), Timedelta(pub i64)  // NAT = i64::MIN
OutOfMemory -> MemoryError
SorterOutOfRange -> ValueError "Sorter index out of range."
ArgSearchError<E> { Compare(E), SorterOutOfRange }

What np.sort/np.argsort use:
  sort_kernel::<T>(kind, descending) -> fn(&mut [T]) -> Result<(), OutOfMemory>
  argsort_kernel::<T>(kind, descending) -> fn(&[T], &mut [i64]) -> Result<(), OutOfMemory>
  algorithm::<T>(kind) -> Algorithm
Fill idx with 0..n first to get NumPy's result. Bad indices panic.

Single algorithms (exact NumPy tie order):
  quicksort, heapsort (v, descending); aquicksort, aheapsort (v, idx, descending)
  mergesort, timsort, radixsort (v, descending) -> Result<(), OutOfMemory>
  amergesort, atimsort, aradixsort (v, idx, descending) -> Result<..>
  (radix: integers only)

Partition:
  partition(v, kths: &[usize]); argpartition(v, idx, kths)
  introselect(v, kth, Option<&mut Pivots>); aintroselect(v, idx, kth, Option<&mut Pivots>)
  Caller wraps negative kths and SORTS them first, as NumPy does. kth >= n panics.
  Use a new Pivots per lane. Datetime/Timedelta are fully sorted, as in NumPy.

Search (raw pointers, steps in bytes, out is i64):
  unsafe searchsorted::<T>(side, arr, arr_step, n, keys, key_step, m, out, out_step)
  unsafe argsearchsorted::<T>(side, arr, arr_step, n, keys, key_step, m,
      sorter, sorter_step, out, out_step) -> Result<(), SorterOutOfRange>

string::  C = Bytes (S) or Ucs4 (U, native order); item_size in bytes
  unsafe sort_kernel::<C>(kind) -> fn(data, n, item_size, descending) -> Result
  unsafe argsort_kernel::<C>(kind) -> fn(data, idx, n, item_size, descending) -> Result
  quicksort::<C> ... atimsort::<C> with the same arguments
  searchsorted::<C>(side, item_size, ...), argsearchsorted::<C>(side, item_size, ...)
  np.partition of strings = string::quicksort / aquicksort

generic::  cmp: FnMut(*const u8, *const u8) -> Result<Ordering, E>, E: From<OutOfMemory>
  unsafe sort(kind, data, n, item_size, cmp); argsort(kind, data, idx, n, item_size, cmp)
  quicksort, heapsort, mergesort, timsort (data, n, item_size, cmp)
  aquicksort, aheapsort, amergesort, atimsort (data, idx, n, item_size, cmp)
  introselect(data, n, item_size, kth, pivots, cmp); aintroselect(data, idx, n, ...)
  binsearch(side, arr, arr_step, n, keys, key_step, m, out, out_step, cmp, cmp_keys)
  argbinsearch(..., m, sorter, sorter_step, out, out_step, cmp, cmp_keys)
  Ascending only: NumPy has no descending sort here (TypeError "no current sort
  function meets the requirements"; StringDType: RuntimeError "unsupported sort kind").
  StringDType: Stable = generic::mergesort. lexsort = atimsort.
  np.partition of objects/void = generic::quicksort / aquicksort.

Notes for callers:
- cmp may be handed a pointer to a copy of an item (16-byte aligned).
- Sort object references in private memory: if cmp changes the array, an old copy of an
  item may be written back.
- To use generic:: with core's error type, core needs `impl From<OutOfMemory> for Error`.
- HALF_compare (float16 fields of structured items) puts NaN first, unlike the sort.

Known gaps (missing):
- Order of NaNs with different payloads in the plain default sort (sort_kernel Quick): they keep their input order when the fast path runs, while NumPy's order depends on its algorithm. The golden tests of the default sort therefore treat all NaNs as equal. quicksort() itself matches NumPy exactly.
- With AVX-512, NumPy's vectorised plain sort is about 2 to 2.6 times faster than ours for 32-bit and 64-bit numbers. There is no AVX2 or NEON version, so such CPUs use the 'without vectors' path.
- argsort, partition and argpartition have no vector versions, because their results show the algorithm. They reproduce NumPy's portable results, not the tie and arrangement order NumPy gives on an AVX-512 or AVX2 machine with its CPU features enabled. NumPy's vectorised versions are roughly 2 to 20 times faster.
- NumPy has no introselect for opaque items, so generic::introselect is checked against the golden-tested introselect for i64 numbers, not against a NumPy record.

Changed later:
`RadixKey` is now an `unsafe trait`: implementing it outside this module needs `unsafe impl`; calling `radixsort`/`aradixsort` is unchanged. `partition` and `argpartition` now also panic on an out-of-range kth for Datetime and Timedelta. `SortKey` types must have an alignment of at most 16 bytes (compile-time check). No signatures changed.

Known gaps (remaining):
- argsort, partition and argpartition reproduce NumPy's portable tie and arrangement order, not the one NumPy gives on an AVX2 or AVX-512 machine with its CPU features enabled. The package text asks for the portable order. Results are equally valid but not identical to a default NumPy on such CPUs.
- Default (non-stable) `sort_kernel` keeps NaNs with different payloads in input order where the fast path runs; NumPy's order depends on its algorithm. `quicksort()` itself matches NumPy's portable code bit for bit.
- Speed, from the engineer's table and not re-measured by me: with AVX-512, NumPy's plain sort is about 2 to 2.6 times faster for 32-bit and 64-bit numbers. There is no AVX2 or NEON version; such CPUs use radix sort or the standard library's sort.
- Speed, measured by me on a loaded machine with 200000 items against portable NumPy: sorting U10 strings is slower (46 ms against 34 ms) and f8 timsort is slower (22 ms against 17 ms; `sort_kernel` only needs it when both 0.0 and -0.0 occur or for nearly sorted data). S10 sorts, f8 argsort, partition, searchsorted and complex sort are faster than portable NumPy.
- The AVX-512 code cannot run under Miri. It was checked with AddressSanitizer instead, which found nothing.
- Miri did not finish for `select::generic_selection` and `select::unordered_selections`: the first was still running after about 13 minutes of CPU time and I stopped it. The generic introselect is covered under Miri by the bad-comparison tests, which passed.
- generic::introselect has no NumPy counterpart and is only checked against the golden-tested numeric introselect.
- The test `sorts_strings` is slow in debug builds (over a minute on the loaded machine).
