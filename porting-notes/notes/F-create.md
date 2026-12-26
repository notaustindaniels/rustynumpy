# F-create: notes of its authors

All in rustynumpy_core::create unless noted. Option structs implement Default; their last field is hidden, so write `..Default::default()`.
trait IntoArray: bool, i8..u64, isize/usize (int64), f16, f32, f64, c64, c128, &str/String/char (U), &CStr (S), Scalar, PyInt, objects, NdArray/&NdArray, slices/arrays/Vecs of these, tuples, Nested. By hand: Nested::List(vec![1i64.into_nested(), 2.5.into_nested()])
  Values convert to a given dtype like Python objects (OverflowError if an int does not fit); arrays are cast without checks.
array(v) / array_with(v, &ArrayOpts { dtype, copy: Option<bool> = Some(true), order = K, ndmin, ndmax })
asarray(v) / asarray_with(v, &AsarrayOpts { dtype, order, copy: None }); asanyarray(_with) is the same
ascontiguousarray(_with), asfortranarray(_with): AsContiguousOpts { dtype }
copy(v), copy_order(v, order)
require(v, &[Requirement]) / require_with(v, reqs, &AsContiguousOpts); Requirement: FromStr takes NumPy's names
zeros/ones/empty(shape, dtype), *_order(shape, dtype, order)    (empty is zero-filled)
full(shape, value) / full_with(shape, value, &FullOpts { dtype, order })
zeros_like/ones_like/empty_like(&a), full_like(&a, value); *_with(.., &LikeOpts { dtype, order = K, shape })
arange(start, stop, step) / arange_with(.., &ArangeOpts { dtype }): Into<Operand>, result at least int64
concatenate(&[a, b], axis) / concatenate_with(.., &ConcatenateOpts { out, dtype, casting = SameKind }); axis None flattens; concat(_with) are aliases
concatenate_operands(&[Operand], axis, opts): plain numbers too (only with axis None)
resize(&a, new_shape); fromiter(iter, dtype, count)  (count -1 = all)
copyto(&dst, src) / copyto_with(&dst, src, &CopytoOpts { casting = SameKind, where_: Option<NdArray> })
NdArray methods:
  astype(dtype), astype_with(dtype, &AstypeOpts { order = K, casting = Unsafe, copy = true }); copy=false returns the same handle when NumPy would
  copy(), copy_order(order), fill(impl IntoArray), to_vec::<T>(), iter::<T>()
  get::<T>(&[usize]), set(&[usize], impl IntoArray), item::<T>(), item_at(&[isize]) -> Scalar (one flat index or a full one), to_scalar()
  tolist() -> NestedList::{List(Vec<_>), Item(Scalar)} with as_list/as_item; tobytes(order)
  assign(&src): unsafe casting, broadcasts, overlap safe except for 1-d views with strides of the same sign but different lengths, as in NumPy
  assign_operand(&Operand): plain numbers must fit
  i(index), set_i(index, impl IntoArray)
Crate internal:
  array::assign_with(&dst, &src, casting, mask: Option<&NdArray>) = PyArray_AssignArray; mask must be bool
  array::require_cast(from, to, casting, is_scalar) -> Result<()>, array::cast_error(from, to, casting, is_scalar) -> Error (words the message; it lives in array/assign.rs, not in cast), array::can_cast
  array::{may_overlap, as_type_arg, sized, same_layout}; NdArray::uninit_like / uninit_joined / uninit (unsafe: every element must be written), adapted, converted, converted_with
  create::{store_weak, weak_to_array}: setitem of a WeakScalar; create::{assign_value, assign_element, fill}: setitem of a Nested value
Hook for W-datetime: `datetime_arange(start, stop, step, dtype)` in create/arange.rs is called whenever an argument or the dtype is a time.
Tests that still need other packages: tests/gaps/mod.rs. `now(report)` ignores failures caused by missing casts and ufuncs; `late_tests!` makes one ignored test per missing package. When a package lands, run its late test, then delete its entry there. GOLDEN_DUMP=<dir> writes all failures to files.

Known gaps (missing):
- 11,915 of the 38,667 golden cases (creation_array 3315/8632, creation_filled 1068/3832, concatenate 696/2547, assignment 3755/13986, access 3081/9670) are not verified yet: they fail because casts, object runtime calls or ufuncs of other packages are missing. The normal tests let such failures pass (NotImplementedError, 'Cannot cast ...', missing cast warnings, texts of same_value errors), so a real F-create difference could still show up when the late tests are enabled.
- arange with datetime64/timedelta64: only the hook create/arange.rs::datetime_arange, which returns NotImplementedError (W-datetime, as the package text says).
- Lists, tuples or arrays with dimensions as single elements of object and StringDType arrays give NotImplementedError ('Rust lists cannot become elements of an object array').
- Message for conversions to a dtype class that do not exist: cast::adapt_dtype (F-cast's file) says 'Cannot cast array data from dtype(..) to <class ..>.', NumPy says 'cannot cast dtype .. to <class ..>.' in the recorded astype cases.
- A NumPy string scalar with a bad number: NumPy's message shows np.str_('a'); the text comes from F-cast's string casts and is not checked for this form.
- np.array([1, 2]) of unsuffixed Rust literals is int32, and empty typed Rust lists keep their type (NumPy: float64). The first is in ARCHITECTURE section 11, the second is not.
- astype to a subarray dtype with a result in Fortran order: NumPy writes wrong or undefined values (its bug); the port gives the right ones. These cases are left out of the golden file; a late test checks the port's values.
- longdouble is float64: bytes of longdoubles, casts of them to void, and values that need 80 bits are left out of the golden data.
- concatenate(axis=None) copies inputs that overlap `out` first. Warnings of casts may be issued once per block of a nested list, not once per element. astype(copy=False) between equal StringDTypes returns the same array, where NumPy depends on the identity of the dtype object.

Changed later:
ObjectRuntime has a new method `sequence(items, is_tuple)` with a default that returns NotImplementedError; ValueRuntime implements it. No other public signature changed.

Known gaps (remaining):
- Golden cases that need other packages are still excused by tests/gaps/mod.rs and wait in the ignored late_* tests: objects (F-object), arange and conversions of datetimes (W-datetime), StringDType conversions (W-vstring), subtract/add/true_divide for arange with NumPy scalars (W-arith-a), field indices (W-index). At the last count: access 827, assignment 1271, creation_array 1175, creation_filled 437, concatenate 319, creation_random 123, assignment_random 60, access_random 16. With a temporary stand-in for object scalars, only casts from object still failed in the random topics.
- An array with dimensions as an element of an object array is NotImplementedError, and a 0-d array is stored as its value, not as the array object
- Lists as StringDType elements are NotImplementedError
- np.arange(0, 2**63, 1) is an error; NumPy on x86 returns an empty array because of an undefined C cast
- Pairs of np.bool_ in arange count as integers; NumPy raises for them, but Operand cannot tell them from Python bools. The scalar-math overflow warning of e.g. int8 + int8 in arange is not given
- fromiter takes up to 4096 items from the iterator before it converts the first one, so more items are consumed than in NumPy when a conversion fails
- Concatenating very many tiny arrays (1000 of 3 elements) takes about 160 to 190 us against 50 us in NumPy; time per piece, not quadratic
- Files outside the package changed: operand.rs (empty string), object/mod.rs and object/value.rs (sequence), tests/array/views.rs (test enabled)
