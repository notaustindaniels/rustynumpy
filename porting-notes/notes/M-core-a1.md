# M-core-a1: notes of its authors

TYPE  rustynumpy_ma::{MaskedArray, Mask, NOMASK, MASKED, MaskedConstant, MaskedValue, MVoid, MaArg, MaskArg}
MaskedArray = data: NdArray + mask: Mask + fill value (known when asked for) + hard_mask + shared_mask
enum Mask { NoMask, Array(NdArray) }: is_nomask, as_array, to_array(&of), any, map(f), shrunk. Bool, or a bool per field for records (never NoMask from a constructor there).
enum MaskedValue { Masked, Value(0-d NdArray), Array(MaskedArray), Record(MVoid) }  #[non_exhaustive]
  Return it from everything that can give `masked`. is_masked, item::<T>() -> Result<Option<T>>, value/array/record -> Option<&_>, into_array, mask, data; From<MaskedArray/MaskedConstant/MVoid>.
ARGUMENTS
data: impl Into<MaArg>: Masked | Array(MaskedArray) | Nested (anything IntoArray) | List | Tuple. Lists with masked parts: MaArg::list([1.5.into(), MaArg::Masked]).
  is_masked_constant, as_masked_array, mask, array_dtype, to_ndarray (data only), to_ndarray_with(&ArrayOpts), to_operand (for ufuncs: Python numbers stay weak)
mask: impl Into<MaskArg>: NoMask | All(bool) | Like(MaArg); bool, lists, arrays, Mask, MASKED convert.
CONSTRUCTORS  MaskedArray::new(d), with_mask(d, m), new_with(d, &MaskedArrayOpts{mask,dtype,copy,ndmin,fill_value,keep_mask,hard_mask,shrink,order}); array::{masked_array, array (hard_mask Some(false)), asarray, asanyarray, copy, getdata} and *_with
SHARING
- Clone copies handles: data, mask and fill value stay shared; attributes set later do not.
- Views (slices, reshape, view, t ...) share data and mask: masking an element there masks it here. If there was no mask, masking makes a new one that others do not see.
- shared_mask() only says "may be shared" (NumPy's _sharedmask: true for results of indexing, not for the array that was indexed). unshare_mask()? gives an own mask. Assignment never unshares by itself.
- set_mask writes in place into an existing mask; set_raw_mask replaces it unchecked (x._mask = m).
- Methods that replace an attribute take &mut self; set_fill_value takes &self and writes into a fill value shared by clones.
WRITING OPERATIONS
let data = <core function on x.data()>; let mask = <mask>;
MaskedArray::wrap(data, mask, &x)?  // fill value and flags as _update_from; NoMask of records becomes all false
x.map(|a| a.repeat(..))?            // same function on data and mask (_arraymethod)
MaskedArray::from_ndarray(data)?    // data.view(MaskedArray), no mask
MaskedArray::finalize(data, &obj)?  // __array_finalize__: mask of obj as view or copy
out.update_from(&other)?            // _update_from
x.into_parts() -> (NdArray, Mask); x.full_mask()? = getmaskarray(x)
0-d results: masked -> MaskedValue::Masked, else MaskedValue::Value(data).
A ufunc result that is the scalar False is nomask in NumPy: check 0-d masks for that.
x._mask |= m: use masks::mask_or or, in the crate, masks::{or_into, or_fields_into}.
masks::check_mask_axis(&mask, axis, keepdims) -> Mask     // mask of a reduction
crate only: masks::{none_like, all_fields, field_names, is_structured, assign_flat, repeat_for_fields}
INDEXING  x.i(idx)? -> MaskedValue; x.index(&[Index])?; x.set_i(idx, value)?; x.set_index(&[Index], value)?; x.set_flat(value)?. idx: as in NdArray::i, or a masked array. value MASKED masks and keeps the data; other values unmask unless the mask is hard.
MVoid: new(data, mask, hard), field(name), get(name|position|names), set, data, mask, dtype, as_array, into_array, filled(v), filled_default()
MASK  mask() -> &Mask, full_mask, set_mask, set_raw_mask, recordmask, set_recordmask (error), harden_mask, soften_mask, hard_mask, unshare_mask, shared_mask, set_shared_mask, shrink_mask
masks:: make_mask(_with MakeMaskOpts), make_mask_none(_with), make_mask_descr, getmask, getmaskarray, is_mask, is_masked, mask_or(_with MaskOrOpts), flatten_mask, replace_dtype_fields
FILL VALUES
x.fill_value()? (0-d array of x's dtype), set_fill_value(v), reset_fill_value(), raw_fill_value() -> Option (None: never asked for), set_raw_fill_value(Option), filled(v)?, filled_default()? (Python's x.filled()) -> NdArray; without masked elements both return the data itself, not a copy
array:: default_fill_value(obj) -> Operand, minimum_fill_value/maximum_fill_value(obj) -> Option<Operand>, check_fill_value(Option<&MaArg>, &DType) -> 0-d array, get_fill_value, common_fill_value, set_fill_value, filled, filled_default, recursive_filled(&a, &mask, &fill)
SHAPE  view(_with MaViewOpts), set_dtype(_unwarned), set_shape, copy(_order), astype(_with), reshape(_order/_with), ravel(_order), resize (always ValueError), t, transpose, m_t, swapaxes, squeeze, flatten(_order), repeat, diagonal(_with), compressed -> NdArray, count(axis)/count_with(axis, &MaCountOpts{keepdims}) -> NdArray
TEST HELPERS
tools/golden/ma_scenario.py: S(op, *args, on=, to=, **kw) steps on registers, R("x"), DATA, MASK, L(..), T(..), MASKED, NOMASK; add operations to OPS.
crates/ma/tests/scenario/mod.rs replays them: add a match arm per operation; run(..), value(..), mask(..) are reusable.

Known gaps (missing):
- Lists that fail part way: `x[1:3] = [7, masked]` on an integer array raises MaskError as in NumPy, but NumPy has already written the 7; here nothing is written. The generators avoid this case (masked comes first).
- A list with masked values that is assigned to one element (scalar index) is an error in both, tested. Plain nested lists given to the constructor are converted once here and twice in NumPy when they hold masked items next to values that overflow a smaller float dtype: the repeated 'overflow encountered in cast' warning is not reproduced.
- mask_or(masked, [.., masked]): NumPy converts the list twice and so warns twice, here it warns once. Left out of the golden cases.
- mask_or(x, x) with the same masked array returns that masked array itself in NumPy; here it is a Mask. Left out of the golden cases.
- Hard masks: a Python list of bools (or np.True_) as index takes another path in NumPy than a bool array (or Python's True). Rust cannot tell them apart: bool arrays follow NumPy's array path, 0-d bools follow Python's True. Left out of the golden cases.
- common_fill_value, get_fill_value and default_fill_value of an argument do not store the default fill value in the caller's array when it was never asked for, as arguments are clones. Visible only through raw_fill_value.
- Two masks for 0-d data in the constructor: NumPy leaves a scalar np.True_ as mask, which cannot be changed later; here the mask is a normal 0-d array. Left out of the random scenarios.
- Fields of dtype V in default/minimum/maximum fill values of records: NumPy returns bytes of an object's address, here they are zero. Please add a line to section 11 of docs/ARCHITECTURE.md.
- flatten_mask of text recurses without end in NumPy; not covered by the golden cases.
- x.flat as an iterator (MaskedIterator) is not ported; only assignment, set_flat. It was not in the package text.
- Left to M-core-a2 as planned, without stubs: text output, MVoid text/iter/len/tolist, masked_* constructors, fix_invalid, tolist, tobytes, toflex/fromflex, printing options.
