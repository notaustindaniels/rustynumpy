# F-array: notes of its authors

All in rustynumpy_core::array unless noted. Methods are on NdArray; free functions of the same name call them.
Shape:
  reshape(shape: impl IntoNewShape), reshape_order(shape, Order), reshape_with(shape, &ReshapeOpts{order, copy: Option<bool>})
  ravel(), ravel_order(Order), flatten(), flatten_order(Order)
  t(), transpose(impl Into<Axis>), m_t(), swapaxes(isize, isize), squeeze(impl Into<Axis>)
  free: permute_dims, matrix_transpose, moveaxis(a, src, dst), rollaxis(a, axis, start), expand_dims(a, axis), atleast_1d/2d/3d(a)
  set_shape(&mut self, ..), set_strides(&mut self, &[isize]): deprecated in NumPy, so they warn; set_shape_unwarned(&[isize])
  resize_in_place(&mut self, shape, refcheck: bool): changes this handle only; with refcheck=false other handles keep the old block
Views:
  view_dtype(impl IntoDType), set_dtype(..) (warns), set_dtype_unwarned(DType)
  getfield(dtype, offset: isize), setfield(value, dtype, offset), field_view(name or title)
  real(), imag(), set_real(value), set_imag(value)
  byteswap(inplace: bool), newbyteorder(ByteOrder)
Flags:
  ArrayFlags: Display = NumPy's repr, num() -> i32, get(name) -> Result<bool> (KeyError 'Unknown flag'), fnc/forc/farray -> bool, behaved/carray/writeable -> Result<bool> (may warn), ArrayFlags::SCALAR
  set_flags(write, align, uic: Option<bool>), set_flag_by_name(name, bool), set_warn_on_write(bool), set_writeable(bool); isfortran(&a)
  Call require_writeable(what)? before every write: it issues the broadcast_arrays warning
  A view cannot be made writeable while the array owning the memory is read-only
Broadcasting:
  broadcast(&[&[usize]]) -> Result<Dims>: at most 64 operands of 32 dimensions, "shape mismatch: ..." text (class np.broadcast)
  broadcast_operands(&[&[usize]]) -> Result<Dims>: "operands could not be broadcast together with shapes ..." (ufuncs, nditer)
  broadcast_shapes(&[S: AsRef<[usize]>]), broadcast_to(shape) (read-only view), broadcast_arrays(&[A: Borrow<NdArray>]) -> Result<Vec<NdArray>>
  a.broadcast_strides(&shape) -> Option<Strides>
Overlap (array::overlap):
  enum Overlap {No, Yes, TooHard, Overflow, Invalid}; struct Term {a: i64, ub: i64}
  shares_memory(a, b, max_work: Option<isize>) (default exact), may_share_memory(a, b, Option<isize>) (default bounds only)
  solve_may_share_memory(a, b, max_work), solve_may_have_internal_overlap(a, max_work)
  solve_diophantine(terms, b, max_work, require_nontrivial, &mut x), diophantine_simplify(&mut SmallVec<Term>, b)
  arrays_overlap(a, b) = max_work 1; memory_extents(a), byte_bounds(a), offset_bounds(itemsize, shape, strides)
  disjoint(a, a_step, b, b_step, n, itemsize): true if separate or the very same items; kernels may then work on several items at once
Stride tricks (array::stride_tricks):
  as_strided(a, shape, &[isize]), as_strided_with(a, &AsStridedOpts{shape, strides, writeable})
  sliding_window_view(a, window, axis), sliding_window_view_with(a, window, &SlidingWindowOpts{axis, writeable})
Iteration and queries:
  ndindex(shape) -> iterator of Dims; ndenumerate(&a) -> iterator of (Dims, Result<Scalar>)
  ndim, shape, size(a, axis), iterable(&a), isscalar(&Operand), normalize_axis_index, normalize_axis_tuple (re-exported from args)
Storage: foreign memory that holds references must be described with Storage::foreign(..).with_references(&dtype)

Known gaps (missing):
- as_strided is always bounds-checked; NumPy checks only with check_bounds=True (intended, memory safety)
- resize_in_place refuses shapes with a negative length or an overflow behind a zero, such as (0, -1) or (0, 2**62, 8), which NumPy accepts
- resize_in_place replaces only the given handle; in NumPy every name of the same object sees the new shape
- view_dtype to a new StringDType instance succeeds; NumPy raises TypeError because it compares dtype identity, which our dtypes do not have
- isscalar is true only for untyped (weak) numbers in an Operand; NumPy scalars, strings and typed Rust numbers arrive as 0-d arrays and count as arrays
- set_flags does not model Python's base object: dropping the base of a view with uic=False is untested
- real/imag of object arrays call ObjectRuntime::get_attr, which the default runtime does not provide yet (F-object); until then real returns the objects themselves and imag is NotImplemented
- Growing an array with object elements needs the integer 0 as an object and is NotImplemented until F-object
- Copying ravel/flatten/reshape of some structured or object arrays, and setting real/imag of byte-swapped complex arrays, are NotImplemented until F-cast
- The byteswap error for StringDType prints 'StringDType' instead of 'StringDType()' until F-dtype provides the dtype text
- newbyteorder takes ByteOrder; NumPy's order letters ('S', '=', '|') belong to dtype.newbyteorder (F-dtype)
- Views of several fields at once (a[['x','y']]) are not included; left to F-dtype/W-index

Changed later:
NdArray::newbyteorder now takes the order as text (`&str`, e.g. "<", ">", "S", "="), like dtype.newbyteorder, instead of ByteOrder. No other public signature changed.

Known gaps (remaining):
- real/imag of object arrays, imag of structures with objects, and growing object arrays by resize need F-object: test parts_of_objects is ignored for it (18 of 20 cases fail today).
- views_with_casts (needs F-cast) and views_of_strings_without_length (needs F-create and F-cast) are ignored. Both passed in an uncommitted trial merge with the branches of F-create and F-cast as they were then; remove the ignores after those merges.
- Merging F-create conflicts in the `pub use access::...` lines of crates/core/src/array/mod.rs: keep both sides, but drop the old `pub use access::Iter;`.
- copy(order='K') still has other strides than NumPy for some axes of length one or zero stride. F-create's branch replaces that code; in the trial merge a 57,279-case run that included copy('K') was clean.
- resize_in_place with an overflowing length behind a zero raises MemoryError, and with a negative length behind a zero ValueError; NumPy accepts both.
- resize_in_place changes only the given handle; other handles keep the old block (by design).
- set_flags(uic=False) does not remember for later calls that NumPy has dropped the base; only the single call is modelled.
- Newly allocated arrays whose items have size 0 (V0, empty structures) report both contiguity flags; NumPy reports only one of them unless it is a view. This can also decide whether ravel copies.
- as_strided always checks bounds for arrays that are not empty (intended, for memory safety).
- view_dtype to another StringDType instance succeeds where NumPy raises TypeError; not looked at further.
- byteswap in place on elements that partly overlap each other may swap in another order than NumPy; not tested.
