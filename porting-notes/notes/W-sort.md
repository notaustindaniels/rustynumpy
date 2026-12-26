# W-sort: notes of its authors

use rustynumpy_core::sorting::*;   // the methods are on NdArray

enum SortKind { Quicksort (default), Heapsort, Mergesort, Stable }   // FromStr with NumPy's rules ("q", "merge", ...)
enum SelectKind { Introselect }                                      // FromStr
enum SearchSide { Left (default), Right }                            // FromStr
struct SortOpts { kind: Option<SortKind>, order: Option<Vec<String>>, stable: Option<bool>, descending: Option<bool>, .. }
struct PartitionOpts { kind: SelectKind, order: Option<Vec<String>>, .. }
struct SearchsortedOpts { side: SearchSide, sorter: Option<NdArray>, .. }
  // all are Default; build them with `..Default::default()`

Free functions return new arrays:
  sort(&a, axis) -> Result<NdArray>
  sort_with(&a, axis, &SortOpts) -> Result<NdArray>
  argsort(&a, axis), argsort_with(&a, axis, &SortOpts) -> Result<NdArray>            // int64
  partition(&a, kth, axis), partition_with(&a, kth, axis, &PartitionOpts) -> Result<NdArray>
  argpartition(&a, kth, axis), argpartition_with(&a, kth, axis, &PartitionOpts) -> Result<NdArray>
  searchsorted(&a, v), searchsorted_with(&a, v, &SearchsortedOpts) -> Result<NdArray>  // 0-d for a scalar key
  lexsort(&[A], axis) -> Result<NdArray>    // A: Borrow<NdArray>; the last key is the primary one
  sort_complex(&a) -> Result<NdArray>

Methods:
  a.sort(axis), a.sort_with(axis, &opts) -> Result<()>                        // in place
  a.partition(kth, axis), a.partition_with(kth, axis, &opts) -> Result<()>    // in place
  a.argsort(axis), a.argsort_with(axis, &opts)
  a.argpartition(kth, axis), a.argpartition_with(kth, axis, &opts)
  a.searchsorted(v), a.searchsorted_with(v, &opts)

Conventions:
* axis: impl Into<Axis> and always explicit. -1 is NumPy's default for sort/argsort/partition/argpartition/lexsort;
  `None` sorts the flattened array in the free functions, argsort and argpartition. In-place sort and partition refuse it
  with the TypeError of a.sort(axis=None).
* kth and v: impl IntoArray (number, list, Vec, &NdArray, ...).
* kind together with stable or descending is the same error as in NumPy.
* argsort, partition and argpartition arrange equal elements like NumPy's portable code (ARCHITECTURE section 11).
* For the Python layer: pass kind/side strings through `parse()`, which gives NumPy's messages.
* rustynumpy_math::sorting::OutOfMemory converts into core's Error (MemoryError with an empty message).

Known gaps (missing):
- Speed target of 1.3x is not met for plain f8/f4 sorts, or for argsort, when NumPy may use its AVX-512 code. np.sort of 1e6 random numbers against NumPy with all CPU features: f8 about 1.7-2x slower, f4 about 2.3-2.4x slower, i8 about equal; default argsort about 1.5-4x slower. Against NumPy without its AVX2/AVX-512 code the target is met. The cause is the kernels in crates/math/src/sorting (known gap of K-sort), which I did not change. A vector argsort would also change the documented order of equal elements.
- searchsorted of integers is slower than NumPy: 1e6 i8 keys in 1e6 numbers take about 110 ms (release) against 48-85 ms. Floats are about equal. The kernel is in crates/math; the package sets no target for it.
- searchsorted whose arguments first need a conversion of dates (also byte-swapped ones), to objects, or between str and StringDType returns NotImplementedError or a casting TypeError until W-datetime, F-object and W-vstring are merged. These cases are recorded in the golden file sorting_casts and run as late tests. The same holds for sort_complex of objects and StringDType.
- lexsort of StringDType on the layouts where NumPy crashes cannot be compared with NumPy; it is checked only by a hand-written test.
- partition(kth=None) has no golden case, because the replay cannot pass None as an array argument.
- User dtypes cannot be recorded by the golden framework; their error messages were taken from NumPy's source, not from a run.

Changed later:
No change of signatures. Only the behaviour listed under fixed changed: lexsort checks the axis before the keys, and searchsorted reports a bad sorter before an error of a comparison.

Known gaps (remaining):
- Speed target of 1.3x not met against NumPy with AVX-512 (release build, noisy shared machine). sort of 1e6 random numbers: f8 10.7 vs 5.5 ms (1.9x), f4 7.0 vs 3.4 (2.1x), i8 9.4 vs 6.0 (1.6x), i4 6.1 vs 3.0 (2.0x); 1000 numbers about 1.9-2.7x; short lanes of 4-32 numbers about 1.05-2.4x. The likely next step is a better sorting network for up to 16 vectors (sort columns, then merge), not started. Against NumPy without vector instructions sort is 5 to 30 times faster.
- argsort is 3.6-7x and partition 5-10x slower than NumPy with AVX-512, but at most about as slow as NumPy's portable code. This follows from the documented decision (ARCHITECTURE section 11) to arrange equal elements like the portable code.
- Slower than the target in my earlier release benchmark: U12 strings 1.55x, lexsort with 2 keys 1.5x, sort of shape (1e5, 2) 1.3x. The last was measured before short lanes got vector instructions. The StringDType sort was 1.8-2.3x for long strings before it stopped cloning; neither was measured again.
- searchsorted that has to convert dates (also byte-swapped ones), other types to objects, or StringDType first raises a casting TypeError until W-datetime, F-object and W-vstring are merged. Three tests are ignored for these packages (search_with_conversion_of_dates, objects, conversions_of_variable_strings) and still fail when run now.
- Deliberate difference that ARCHITECTURE section 11 does not list yet: argsort(axis=None) of a StringDType array that is not C-contiguous. NumPy reads the text of its flattened copy from the memory of the original array and returns wrong indices, e.g. for ['d'*17,'a'*17,'c'*17,'b'*17] reshaped to (2,2) and transposed it gives [1,3,2,0] instead of [2,3,1,0]. The port returns the right order; the random generator leaves such calls out.
- Structures with subarrays of objects are not compared with NumPy, because NumPy orders them by the addresses of the objects.
- After a failed comparison of structures with objects, the search with a sorter treats all later comparisons as equal, while NumPy may still compare their other fields. This could only change which of two errors is reported; not tested.
- The AVX-512 code cannot run under Miri. It was checked by reading and by the k_sort tests and the fuzz on a CPU with AVX-512. Miri was not repeated after the last change to searchsorted with a sorter.
