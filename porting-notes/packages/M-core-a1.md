# M-core-a1: masked arrays, the type, first part  (crates/ma/src/{lib,array,masks}.rs)

This is the first of two parts. Two others start as soon as you report: M-core-b (operations and reductions, functions.rs) and M-core-a2 (the rest of the type). So what counts is a sound type with a complete, documented basic interface, soon.
Yours is everything the operations need:
* `MaskedArray`, `Mask::{NoMask, Array}`, `masked`, the constructor with all options (data, mask, dtype, copy, ndmin, fill_value, keep_mask, hard_mask, shrink, order), views and sharing (`_sharedmask`, `unshare_mask`, `__setmask__`, hard masks), structured masks
  (`make_mask_descr`), access to data and mask, `filled`, `compressed`, `count` (with axis and keepdims), get and set item with all index forms, fill values (`default_fill_value`, `minimum/maximum_fill_value`, `_check_fill_value`, `set_fill_value`), dtype and shape
  changes that apply to the mask, `reshape ravel resize(error) view astype copy transpose`.
* Mask functions: `make_mask make_mask_none getmask getmaskarray getdata mask_or is_masked flatten_mask nomask`.
* The result type of operations that can give `masked`, a masked array or a plain value (`__getitem__`, reductions): define it here, with conversions, because every operation returns it.
Left to M-core-a2: text output, `MVoid`, the `masked_*` constructors and `fix_invalid`, `tolist`, `tobytes`, `toflex/fromflex`, printing options. Leave no stubs for them.
Commit and report when this works and is tested with golden scenarios (sequences of operations on one masked array in NumPy: data, mask, fill value and flags after every step). In the report's `api`, describe the type, the sharing rules and the helper functions
for authors of operations in detail. The full text of the package follows for orientation.

# M-core-a: masked arrays, the type  (crates/ma/src/{lib,array,masks}.rs)

Names: `names.py M-core-a`. Source: `ma/core.py` (class MaskedArray, mvoid, MaskedConstant, mask functions, fill values, `masked_*` constructors, printing).
* `MaskedArray { data: NdArray, mask: Mask, fill_value, hard_mask, shared_mask, .. }` with `Mask::{NoMask, Array(NdArray)}`. Semantics of sharing: views share data and mask (`_sharedmask`, `unshare_mask`, `__setmask__`, `keep_mask`, `shrink_mask`), `nomask` is a distinct state, `masked` is a singleton value (enum or static), hard masks refuse unmasking, structured masks (`make_mask_descr`, nested bool dtypes, `recordmask`), record elements (`MVoid`).
* Get/set item with all index forms through `NdArray::index`/`set_index` including assignment of `masked`; `filled`, `compressed`, `count`, `set_fill_value` with per-dtype defaults (`default_fill_value`, `minimum/maximum_fill_value`, `_check_fill_value` errors "Cannot set fill value of string with array of dtype ..."), dtype and shape changes that apply to the mask, `reshape ravel resize(error) view astype copy transpose`, `tolist`, `tobytes`, `toflex/fromflex`.
* Text: `str`, `repr` in the current format and the legacy one, `masked_print_option`, structured elements, summarised arrays, exact.
* `masked_where/equal/values/inside/invalid/object...`, `fix_invalid`, `mask_or`, `make_mask`, `flatten_mask`, `getdata`, `getmaskarray`. The operator machinery (`_MaskedUnaryOperation` ...) is M-core-b's: leave hooks and call them from `Add` etc. when they exist.
* Write `docs/` comments as for other public types: a user of the Rust crate must find the constructor, the mask access and `filled` immediately.
Golden: scenario scripts (sequences of operations on one masked array in NumPy, recorded data+mask+fill_value+flags after every step). Tests to mine: ma/tests/test_core.py (TestMaskedArray, TestMaskedView, TestFillingValues, TestMaskedFields, TestMaskedObjectArray, TestMaskedConstant, TestMaskedWhereAliases, printing), test_regression.py.
