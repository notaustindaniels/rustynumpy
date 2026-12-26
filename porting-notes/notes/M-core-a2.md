# M-core-a2: notes of its authors

use rustynumpy_ma::array::*; most functions take impl Into<MaArg> (arrays, NdArray, numbers, lists, MASKED, Nested)
Options: foo_with(.., &FooOpts); opts structs implement Default and have a hidden __more field.

Constructors:
  masked_where(cond: impl Into<MaskArg>, a) -> Result<MaskedArray>; masked_where_with(cond, a, &CopyOpts{copy})
  MaskedArray::mask_where(&mut self, cond) -> Result<()>   // masked_where(cond, x, copy=False) when x itself must change
  masked_equal|masked_not_equal|masked_greater|masked_greater_equal|masked_less|masked_less_equal(x, value); each with _with(.., &CopyOpts)
  masked_inside(x, v1, v2), masked_outside(x, v1, v2); _with(.., &CopyOpts)
  masked_values(x, value); masked_values_with(.., &MaskedValuesOpts{rtol, atol, copy, shrink})
  masked_object(x, value); masked_object_with(.., &MaskedObjectOpts{copy, shrink})
  masked_invalid(a); masked_invalid_with(a, &CopyOpts)
  fix_invalid(a); fix_invalid_with(a, &FixInvalidOpts{mask, copy, fill_value})
  array/masked_array/asarray/asanyarray/copy/getdata as in M-core-a1

Text:
  MaskedArray::to_str(), to_repr(), format(spec) -> Result<String>
  to_str_with / to_repr_with(&MaTextOpts{class_name, print_width, ..})
  MVoid::to_str(), MVoid::format(spec); MaskedConstant::format(spec)
  MASKED_PRINT_OPTION: display() -> String, set_display(text), enabled() -> bool, enable(bool)
    (global state: tests that change it must run one at a time, see option_lock() in crates/ma/tests/scenario)

Export:
  MaskedArray::tolist() -> Result<MaList>; tolist_filled(fill); MaList::items()
  tobytes(order), tobytes_filled(fill, order) -> Result<Vec<u8>>
  tofile() -> always the NotImplemented error of NumPy
  toflex() / torecords() -> Result<NdArray> with fields _data and _mask; fromflex(&NdArray) -> Result<MaskedArray>
  flatten_structured_array(a) -> Result<MaskedValue>; ids(&a) -> (usize, Option<usize>)

Flat iterator:
  MaskedArray::flat() -> Result<MaskedIterator>; MaskedIterator::get(index), set(index, value), base()

Conventions:
  An element is a MaskedValue: a value, MASKED, a record (MVoid) or an array.
  asanyarray(MASKED) is an array here; Python returns the constant itself.
  A MaskError has ErrorKind::Mask. masks::MASK_TYPE is np.ma.MaskType.
  masked_inside/masked_outside/masked_values do not make the argument itself remember its default fill value; results have the same values.

Core additions (doc(hidden) helpers): printing item_str / item_repr, the text of one element as Python prints it.

Tests for further operations: add an op to tools/golden/ma_scenario.py and to crates/ma/tests/scenario/mod.rs, then a topic line in crates/ma/tests/masked_array.rs.

Known gaps (missing):
- Python layer only, not ported here: pickling and deepcopy (__getstate__, __reduce__, _mareconstruct), _optinfo, baseclass/subclass handling, __array_finalize__ and __array_wrap__.
- ACTION when F-object is merged: crates/ma stops compiling until arms for Nested::Object are added. fill.rs `entries`: `Nested::Object(_, content) => entries(content),`; fill.rs `python_str::text`: `Nested::Object(_, content) => text(content, repr)?,`; masks.rs `repeat_for_fields`: `Nested::Object(_, content) => return repeat_for_fields(*content, dtype),`; arg.rs `is_none`: also true for `MaArg::Nested(Nested::Object(o, _))` if `o.as_raw().is_null()`. Tested in a trial merge.
- masked_where(copy=False) does not add a mask to a caller's array that has none; MaskedArray::mask_where does this.
- masked_inside, masked_outside and masked_values do not make their argument remember its default fill value (NumPy does); fill_value() gives the same value.
- asanyarray(MASKED) gives a 0-d array, not the constant.
- `masked` stored as an object in a record or object array has no counterpart: its value 0.0 is stored. Not covered by golden cases.
- Python lists of bools or floats as index of x.flat (error 'boolean indices for iterators are not supported because ...') belong to the Python layer.
- Legacy 1.13 text of 0-d np.record elements with subarray fields, and the dtype name of longdouble in repr, are not verified against NumPy.
- Plain arrays or NumPy scalars of other dtypes in a tuple for a datetime/timedelta field are accepted by core where NumPy raises (matter of core/W-datetime).
- For section 11 of docs/ARCHITECTURE.md (NumPy bugs not reproduced): indexing an exhausted flat iterator with True reads past the end in NumPy (here IndexError); a 0-d StringDType array with a short string assigned to itself by a[None] = a or a[()] = a becomes empty in NumPy (here it keeps the string); bytes between fields after `filled` are uninitialised in NumPy, so tobytes of such dtypes is not compared.
