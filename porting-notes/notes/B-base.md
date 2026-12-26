# B-base: notes of its authors

Crate rustynumpy_lib; modules setops, functions, apply, type_check, scimath.
Convention: f(x) uses NumPy's defaults; f_with(x, &Opts{.., ..Default::default()}) takes the options. Arguments are array-likes/operands (&NdArray, numbers); plain Rust numbers are weak like Python numbers. All return Result; error kinds and texts are NumPy's.

setops
  unique(x) -> NdArray
  unique_with(x, &UniqueOpts{return_index, return_inverse, return_counts, axis, equal_nan, sorted}) -> UniqueResult{values, index, inverse, counts} (the last three are Option)
  unique_all, unique_counts, unique_inverse, unique_values: the first three return their own result structs
  isin / isin_with(.., &IsinOpts{assume_unique, invert, kind: Option<IsinKind>}); IsinKind::{Sort, Table}, also from text (FromStr)
  intersect1d / intersect1d_with(.., &Intersect1dOpts{assume_unique, return_indices}) -> Intersect1dResult{values, indices: Option<(a, b)>}
  setxor1d, setdiff1d (+ _with, &SetOpts{assume_unique}); union1d(a, b)
  ediff1d / ediff1d_with(.., &Ediff1dOpts{to_end, to_begin})

functions
  diff / diff_with(.., &DiffOpts{n, axis, prepend, append})
  gradient / gradient_with(.., &GradientOpts{varargs, axis, edge_order}) -> Vec<NdArray>, one per axis
  trapezoid / _with(&TrapezoidOpts{x, dx, axis});  unwrap / _with(&UnwrapOpts{discont, axis, period})
  piecewise(x, condlist, &[Piece]); Piece::value(v), Piece::func(closure)
  select / select_with(.., &SelectOpts{default})
  angle / angle_with(.., &AngleOpts{deg});  sinc(x);  i0(x)
  bartlett(m), blackman(m), hamming(m), hanning(m), kaiser(m, beta)
  fix, isposinf, isneginf (+ _with, &OutOpts{out})

apply
  apply_along_axis(func, axis: isize, arr): func gets a 1-d array, returns Result<impl IntoArray>
  apply_over_axes(func, a, axes)
  Vectorize::new(|args: &[Operand]| ...); Vectorize::with_opts(f, &VectorizeOpts)?; Vectorize::with_kwargs: f also gets &Kwargs
  VectorizeOpts{otypes: Option<Otypes>, doc, excluded: Vec<Excluded>, cache, signature: Option<String>}
  Otypes::{Codes("dl"), DTypes(vec)} ("dl".into() works); Excluded::{Position(i), Name(s)}; Kwargs = [(String, Operand)]
  .call(&[Operand]) -> NdArray: only for one result
  .call_with(&[Operand], &Kwargs) -> Vec<NdArray>: one array per result
  A closure that returns a tuple (or Nested::Tuple) has several results.
  Without otypes and cache, the function is called once more for the first element, like NumPy.

type_check
  iscomplex(x), isreal(x)
  nan_to_num / _with(&NanToNumOpts{copy, nan, posinf, neginf})
  real_if_close / _with(&RealIfCloseOpts{tol})
  asarray_chkfinite / _with(&AsarrayChkfiniteOpts{dtype, order})

scimath: sqrt, log, log2, log10, logn(n, x), power(x, p), arccos, arcsin, arctanh

Known gaps (missing):
- About 3,800 of 38,944 golden cases fail today and are excused as late: 967 need F-object, 2,013 W-datetime, 637 W-strings, 199 W-vstring. This covers object arrays in most functions, datetime64/timedelta64 loops and casts, and string comparisons (including isin, set operations and sorted unique with return_* or axis on strings). They are unverified until those packages are merged.
- The late filter decides by call text and error text. It already hid one bug of mine (real_if_close), so failures that remain after a late package is merged should be treated as bugs in B-base first.
- Calls whose long double results need 80-bit digits are left out of the golden data: long double is a double in this port.
- trapezoid with complex x: the exact comparison only holds without fused operations (tested with RUSTYNUMPY_CPU=v2), because core multiplies complex numbers with FMA where the CPU has it. Such last-bit differences are excused in the normal run.
- unique(StringDType(na_object=..), equal_nan=False, sorted=False): the order depends on memory addresses in NumPy, so it is not reproduced or tested.
- Vectorize returns the error "wrong number of outputs from pyfunc" where NumPy silently leaves None/NaN in the remaining elements.
- Vectorize passes structured elements as 0-d arrays instead of tuples, turns arrays inside object results into lists, and cannot tell NumPy scalars from Python bool/str.
- Deliberate difference, asks for a line in ARCHITECTURE section 11: byte-swapped complex input to unique and set operations finds the numbers that are equal; NumPy hashes the swapped bytes and gives wrong results.
- Deliberate difference, asks for a line in ARCHITECTURE section 11: gradient of byte-swapped datetimes converts to native order first; NumPy reads the raw bytes as native.
- Signalling NaN in a complex not_equal does not give the warning NumPy gives (loop in core).
- Core gap found, not fixed: umath::greater (and similar) of two plain Rust integers returns NotImplementedError until F-object. real_if_close no longer depends on it.
- Slower than NumPy in one measurement on a loaded machine: unique of float64 (about 4x), isin with kind sort (about 3.5x), unique of int64 with all outputs (about 2.3x), vectorize (about 3x). Not optimised further, except vectorize.

Changed later:
None in signatures. Behaviour: vectorize takes Python numbers and text out of object arrays before it calls the function; calls that need more memory than there is return a MemoryError.

Known gaps (remaining):
- 3,445 of 40,614 golden cases still fail for lack of other packages and are excused by a filter on call and error text (crates/lib/tests/lib_base/late.rs): 1,211 F-object, 2,044 W-datetime, 190 W-vstring. In a throw-away merge with the unreviewed builds of F-object and W-datetime, all but 3 of the object cases and 7 of the datetime cases passed; those 7 need casts to StringDType. The StringDType cases (about 190) are unconfirmed
- The 3 object cases: a function given to vectorize(otypes='O') that returns an array needs core's assign_element (crates/core/src/index/mod.rs) to store arrays as elements. Whoever merges F-object with W-index should connect it to ObjectRuntime::from_array
- vectorize returns the error 'wrong number of outputs from pyfunc' where NumPy silently leaves None or NaN in the rest
- vectorize passes structured elements as arrays without axes instead of tuples, and cannot tell a NumPy scalar from an array without axes, or NumPy's bool and str from Python's
- unique(StringDType(na_object), equal_nan=False, sorted=False): the order of missing values is not NumPy's, which changes from run to run
- Please add lines to section 11 of docs/ARCHITECTURE.md (not added by me): byte-swapped complex arrays in unique and the set operations give right results; gradient of byte-swapped datetime64 gives right results; vectorize reports a wrong number of outputs; NumPy crashes when it joins datetime/timedelta arrays of different units with out-of-range values (concatenate with axis=None, union1d), and what the port does there is not tested
- Speed against NumPy on a loaded machine with AVX-512, 1e6 elements: unique of float64 2.3x slower (NumPy's AVX-512 sort; 1.6x with few distinct values), vectorize of an identity function 1.9x slower. The other 22 calls measured are at most 1.2x NumPy's time, most of them faster
- Products of complex numbers (trapezoid with complex x, unwrap, gradient) are compared exactly only with RUSTYNUMPY_CPU=v2; 80-bit long double results are not recorded
- A signalling NaN in complex not_equal gives no warning (core)
- umath::greater of two plain Rust integers returned NotImplementedError until F-object according to the engineer; I did not check it again
- bin/accept and bin/fuzz were not run. The only change that Python code can reach is the faster == and != of structured arrays in core, checked with core's compare tests
