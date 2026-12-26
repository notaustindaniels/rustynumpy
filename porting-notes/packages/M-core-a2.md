# M-core-a2: masked arrays, the type, second part  (crates/ma/src/{array,masks,print,constructors}.rs)

The first part (M-core-a1: type, constructor, masks, indexing, fill values) is written; the setup command puts you on it. Another engineer writes the operations at the same time (M-core-b: functions.rs), so keep the existing interface and add to it.
Yours is what the first part left: `str` and `repr` in the current and the legacy format, `masked_print_option`, structured elements, summarised arrays; `MVoid`; `masked_where masked_equal masked_values masked_inside masked_outside masked_invalid masked_object
masked_not_equal masked_greater masked_less ...`, `fix_invalid`; `tolist tobytes tofile(error) toflex fromflex torecords`; and everything else that `names.py M-core-a` lists and that is not there yet (check the list name by name: both parts together must be complete).
`masked_*` need comparisons: use the core ufuncs on the data as `ma/core.py` does. Then go through ma/tests/test_core.py (TestMaskedArray, TestMaskedView, TestFillingValues, TestMaskedFields, TestMaskedObjectArray, TestMaskedConstant, TestMaskedWhereAliases, printing)
and test_regression.py for behaviour that neither part covers. The full text of the package follows.

# M-core-a: masked arrays, the type  (crates/ma/src/{lib,array,masks}.rs)

Names: `names.py M-core-a`. Source: `ma/core.py` (class MaskedArray, mvoid, MaskedConstant, mask functions, fill values, `masked_*` constructors, printing).
* `MaskedArray { data: NdArray, mask: Mask, fill_value, hard_mask, shared_mask, .. }` with `Mask::{NoMask, Array(NdArray)}`. Semantics of sharing: views share data and mask (`_sharedmask`, `unshare_mask`, `__setmask__`, `keep_mask`, `shrink_mask`), `nomask` is a distinct state, `masked` is a singleton value (enum or static), hard masks refuse unmasking, structured masks (`make_mask_descr`, nested bool dtypes, `recordmask`), record elements (`MVoid`).
* Get/set item with all index forms through `NdArray::index`/`set_index` including assignment of `masked`; `filled`, `compressed`, `count`, `set_fill_value` with per-dtype defaults (`default_fill_value`, `minimum/maximum_fill_value`, `_check_fill_value` errors "Cannot set fill value of string with array of dtype ..."), dtype and shape changes that apply to the mask, `reshape ravel resize(error) view astype copy transpose`, `tolist`, `tobytes`, `toflex/fromflex`.
* Text: `str`, `repr` in the current format and the legacy one, `masked_print_option`, structured elements, summarised arrays, exact.
* `masked_where/equal/values/inside/invalid/object...`, `fix_invalid`, `mask_or`, `make_mask`, `flatten_mask`, `getdata`, `getmaskarray`. The operator machinery (`_MaskedUnaryOperation` ...) is M-core-b's: leave hooks and call them from `Add` etc. when they exist.
* Write `docs/` comments as for other public types: a user of the Rust crate must find the constructor, the mask access and `filled` immediately.
Golden: scenario scripts (sequences of operations on one masked array in NumPy, recorded data+mask+fill_value+flags after every step). Tests to mine: ma/tests/test_core.py (TestMaskedArray, TestMaskedView, TestFillingValues, TestMaskedFields, TestMaskedObjectArray, TestMaskedConstant, TestMaskedWhereAliases, printing), test_regression.py.
