# F-ops: notes of its authors

use rustynumpy_core::dtype_ops::*;

// Raw functions. All accept any byte order and alignment.
type CompareFn = unsafe fn(&DType, a: *const u8, b: *const u8) -> Result<Ordering>;
type NonzeroFn = unsafe fn(&DType, *const u8) -> Result<bool>;
type ArgFn = unsafe fn(&DType, p: *const u8, stride: isize, n: usize) -> Result<usize>; // n > 0
struct DTypeOps { compare, nonzero, argmax, argmin: Option<..> }  // None = dtype lacks it
fn dtype_ops(&DType) -> DTypeOps
// Void has no argmax/argmin: raise not_ordered().

// Order, exactly as np.sort (NaN/NaT last)
fn sort_order(&DType) -> Option<SortOrder<'_>>      // Copy; fetch once, use in the loop
fn require_order(&DType) -> Result<SortOrder<'_>>   // error: no_compare()
unsafe SortOrder::compare(a, b) -> Result<Ordering>
unsafe SortOrder::is_less(a, b) -> Result<bool>
// Errors must be propagated: objects can raise; StringDType with an NA that is neither text nor
// nan-like gives ValueError "Cannot compare null that is not a nan-like value".
// The order need not be consistent (a nan-like missing string is Greater than everything,
// itself included; objects say what they like): sort algorithms must not panic on that.

// Equality as `==` on arrays (NaN != NaN, structs equal if all fields are)
unsafe fn elements_equal(&DType, a, b) -> Result<bool>

// Truth
unsafe fn is_true(&DType, p) -> Result<bool>
fn truth_value(&NdArray) -> Result<bool>   // bool(arr), NumPy's ValueErrors for size != 1
unsafe fn first_nonzero(&DType, p, stride, n) -> Result<Option<usize>>
unsafe fn any_nonzero(&DType, p, stride, n) -> Result<bool>
unsafe fn count_nonzero_run(&DType, p, stride, n) -> Result<usize>
// The last three use vector loops for contiguous numbers and bool; n may be 0.

// Error constructors with NumPy's texts (all TypeError except the last)
no_compare()             "type does not have compare function"  (sort, argsort, partition)
no_compare_item(i)       "item {i} type does not have compare function"  (lexsort)
no_search()              "compare not supported for type"  (searchsorted)
no_sort_function(), no_argsort_function()  "no current [arg]sort function meets the requirements"
not_ordered()            "data type not ordered"  (argmax/argmin)
empty_sequence("argmax") ValueError "attempt to get argmax of an empty sequence"

// User dtypes: UserDType::ops() gets native elements only; swapped ones are converted first
// through the dtype's own cast. A missing nonzero means "any byte is not 0".

// New in ObjectRuntime (object/mod.rs), default true:
fn null_is_none(&self) -> bool
// The Python runtime MUST return false: there null is a slot without an object, which argmax
// skips and compare puts last, while None raises TypeError when compared.

// Golden tools: tools/golden/arrfuncs.py: compare_all(a), compare(a, i, j), nonzero_all(a),
// arg(a, minimum) call NumPy's own element functions.

Known gaps (missing):
- elements_equal for user dtypes uses the dtype's compare, because NumPy's `==` is a np.equal loop that this module cannot reach; a user dtype without compare gives a TypeError.
- Subarrays of StringDType inside structs differ from NumPy on purpose: they compare by text, and an empty string in them is false. NumPy looks at the raw arena bytes, which are arbitrary for long strings.
- Not a gap, but surprising: half precision FIELDS of structs sort NaN first, while plain half arrays sort NaN last. This is what NumPy 2.5.3 does (HALF_compare) and golden cases cover it.
- NumPy's own Python tests (test_multiarray.py, test_item_selection.py) were not run: they need the Python extension. The value lists of the TestArgmax/TestArgmin combination tests are in the golden cases.
- Array-level np.sort, np.lexsort and np.nonzero of this crate were not tested, as they do not exist here yet. np.argsort(kind='stable'), np.searchsorted and np.nonzero results of NumPy are checked through a test-only insertion sort and scan.
- The golden data has no structs with longdouble fields (the encoder does not support them) and no lexsort results, only its error text.
- no_sort_function() and no_argsort_function() are taken from the source; no golden case provokes them.
- Two blemishes in the history, not rewritten because rebasing is forbidden: merge commit 8d39ebe lacks the two trailer lines, and 5df78ae contains a test file that does not compile (fixed in the next commit, 233305f).

Changed later:
None in signatures. Documented contract added: operations provided by a registered dtype (DTypeOps) receive native-endian elements that may be unaligned.

Known gaps (remaining):
- The 272 recorded object cases pass only with the test runtime that compares like Python (dtype_ops_runtime.rs). With the default runtime, element_operations_on_objects stays ignored ('late: needs F-object'), because comparison and truth of objects are not implemented there yet.
- The Python runtime must override ObjectRuntime::null_is_none with false, and must guard bool(a) for an array that contains itself (NumPy raises RecursionError). truth_value has no depth limit, so an unguarded extension would overflow the stack.
- elements_equal for registered dtypes uses the dtype's compare (TypeError if there is none), because np.equal loops cannot be reached from this module.
- Subarrays whose base struct has gaps are compared with the gap bytes, like NumPy on contiguous data. For strided arrays NumPy sorts a copy whose gaps are not copied, so its order there is arbitrary (one case gave another order when repeated). All 6 argsort differences in the first fuzz run involve such dtypes; I replayed 4 of them in NumPy.
- elements_equal of bool bytes other than 0 and 1 says 204 == 204 is true. NumPy says false for 2 broadcast elements and true for 40, so there is no single answer to copy.
- StringDType inside subarrays differs from NumPy on purpose for strings over 15 bytes (text instead of arena bytes), and an empty string there is always false.
- Speed: argmax/argmin of contiguous float32 at 1e4 elements take about 2.7 us against NumPy's 1.6 us, U8 about 30 us against 20 us, S8 16.5 us against 15.1 us. That is within the target of half of NumPy's speed; the other dtypes measured were faster than NumPy. Timed once on the shared machine.
- Swapped registered dtypes look up the cast for every comparison; sorting them should convert the array to native order first, as NumPy does.
- Not covered: struct fields of longdouble (the recorder cannot encode them), np.lexsort results, NumPy's own Python tests (need the extension), and structs with overlapping fields. I left the last out of the fuzz because NumPy itself crashed with heap corruption on such arrays.
- For F-cast: NumPy 2.5.3 does not swap bytes in astype from '>M8' or '>m8' without a unit to native ([1, 2] becomes [2**56, 2**57]), while assignment b[...] = a does swap (checked for M8). Not touched here.
