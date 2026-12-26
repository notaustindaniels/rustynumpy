# W-index: notes of its authors

INDEXING (core::index)
  a.index(&[Index]) -> Result<NdArray>;  a.set_index(&[Index], value: impl IntoArray) -> Result<()>
  a.i(impl IntoIndex), a.set_i(impl IntoIndex, value): the same with s![...], tuples, arrays, ranges
  Index::{Int, Slice, NewAxis, Ellipsis, Bool, Array(NdArray), Field(String), Fields(Vec<String>)}
  A view for basic indexes and fields, a new writeable array otherwise. Array(bool array) is a mask.
  An array assigned to an element of an object array gives NotImplementedError (needs the Python layer).

UFUNC.AT
  UFunc::at(&self, a: &NdArray, indices: impl IntoIndex, b: impl IntoArray) -> Result<()>
  UFunc::at_unary(&self, a: &NdArray, indices: impl IntoIndex) -> Result<()>
  UFunc::at_with(&self, a: &NdArray, indices: &[Index], b: Option<&NdArray>) -> Result<()>

ITEM SELECTION (core::index::funcs; every *Opts has Default)
  take(a, indices, axis: impl Into<Axis>);  take_with(.., &TakeOpts { out, mode })
  compress(condition, a, axis);  compress_with(.., &CompressOpts { out })
  extract(condition, arr)
  put(&a, ind, v);  put_with(.., &PutOpts { mode });  putmask(&a, mask, values);  place(&arr, mask, vals)
  choose(a, choices: impl Into<Sequence>);  choose_with(.., &ChooseOpts { out, mode })
  repeat(a, repeats, axis)
  nonzero(a) -> Vec<NdArray>;  flatnonzero(a);  argwhere(a)
  count_nonzero(a) -> usize;  count_nonzero_with(a, &CountNonzeroOpts { axis, keepdims }) -> NdArray
  where_(condition, x, y) -> NdArray   (x, y: impl Into<Operand>, so plain numbers are weak)
  where_with(condition, &WhereOpts { x: Option<Operand>, y }) -> Where::{Array(NdArray), Positions(Vec<NdArray>)}
  diagonal(a), diagonal_with(a, &DiagonalOpts { offset, axis1, axis2 }): read-only views
  ravel_multi_index(multi_index: impl Into<Sequence>, dims)
  ravel_multi_index_with(.., &RavelMultiIndexOpts { mode: ClipModes, order })
  unravel_index(indices, shape) -> Vec<NdArray>;  unravel_index_order(indices, shape, order)

METHODS of NdArray
  take, take_with, put, put_with, choose, compress, compress_with, nonzero, repeat, diagonal,
  diagonal_mut(&DiagonalOpts): writeable view of the same memory

TYPES
  ClipMode::{Raise (default), Wrap, Clip}: FromStr with NumPy's messages for bad strings
  ClipModes::{All(ClipMode), Each(Vec<ClipMode>)}: one mode, or one per axis
  Sequence::{Array(NdArray), List(Vec<Operand>)}: argument that NumPy takes as an array or a sequence;
    From for NdArray, &NdArray, Vec, slices and arrays of Into<Operand>

CONVENTIONS
  Functions that write (put, putmask, place, set_index, at) take &NdArray and return Result<()>.
  With `out` the returned array is a handle to `out`.
  Scalars are arrays without dimensions; only count_nonzero(a) returns a usize.

FOR OTHER CORE MODULES (pub(crate))
  index::advanced::kernels: Mover (gather, scatter), Element::select and with_element! (choice without
    branches for 1, 2, 4, 8, 16 bytes), take_line, put_line, checked(i, n)
  UFunc::bind_at, ufunc::Bound, ufunc::buffer (BufferedNest), create::number_for

TESTS
  crates/core/tests/indexing, one #[ignore = "late: needs X"] test per missing package.
  tools/golden/random_index.py: random index expressions and arrays for other generators.

Known gaps (missing):
- Arrays as elements of object arrays (`a[0] = array` for dtype object) give NotImplementedError; this needs the Python layer.
- ravel_multi_index with empty lists: `Operand` cannot tell an empty list from an empty float array, so the message is 'only int indices permitted' instead of the longer one about an empty sequence. The Python layer must handle it.
- Errors about a bad `mode` string come from `ClipMode::from_str`, so they are raised before other argument checks.
- Differs on purpose: `ufunc.at` on a read-only array raises 'assignment destination is read-only'; NumPy writes to it.
- Differs on purpose: `ufunc.at` with a 2-d index into a 1-d array and a 1-d second operand broadcasts; NumPy reads past the end of the operand.
- Differs on purpose: `ufunc.at` with a second operand of more dimensions than the result always raises 'array is not broadcastable to correct shape'; NumPy may give a reshape error.
- Differs on purpose: `a[mask] = v` copies a value, or a mask that is not `a` itself, when it overlaps with `a`; NumPy reads elements that it has already overwritten.
- Differs on purpose: `place` of StringDType elements onto themselves keeps the strings; NumPy loses them.
- Differs on purpose: `repeat` whose result size overflows returns an error; NumPy crashes for some sizes.
- Differs on purpose: `take(mode='wrap')` with positions near 2**63 returns at once; NumPy loops practically forever.
- Differs on purpose: `choose` with an `out` that is not contiguous gives the right result.
- Differs on purpose: values that do not fit an index result with transposed dimensions give a broadcast error where NumPy has a bug with the number of dimensions.
- RuntimeError of nonzero when the truth of objects changes during the call is implemented but has no test, because it needs Python objects.
- `a.flat[...]` is not part of this package (W-nditer).

Changed later:
No signatures of the package changed. ravel_multi_index now returns a ValueError for a length in `dims` above isize::MAX. Index results, where, ravel_multi_index and ufunc.at whose broadcast shape is too large now give NumPy's 'iterator is too large' instead of panicking or giving another message.

Known gaps (remaining):
- An array as an element of an object array (`a[0] = array`, dtype object) gives NotImplementedError; needs the Python layer.
- Cases for objects, datetimes, strings and StringDType stay ignored as 'late: needs ...' until F-object, W-datetime, W-strings and W-vstring arrive (7 tests in `indexing`, 1 in `index_runtime`).
- The Python methods take, put, repeat, nonzero, compress, diagonal and trace are still stubs in crates/python (select.rs, calculation.rs). I relabelled their test lines from W-index to Y3; the W-index lines for a[...] pass and now count.
- ravel_multi_index with an empty list gives 'only int indices permitted' instead of NumPy's longer message; core cannot tell an empty list from an empty float array.
- A bad `mode` string is reported before other argument errors, because ClipMode::from_str runs first.
- Strings with code points above 0x10FFFF: NumPy raises SystemError when it makes a scalar of one; core returns the element. This belongs to the Python layer.
- nonzero on 1e6 elements of shape (n/2, 2) measured 7.8 ms (bool) and 9.7 ms (int64); NumPy measured 6.8 to 13.1 ms and 7.7 to 16.5 ms in three noisy runs, so it can be somewhat slower than NumPy. The named targets on 1e6 elements were met in the earlier reviewer's release benchmark. I did not find the final figures for the small-array cases and did not run the benchmark again after my changes to ufunc.at.
- docs/ARCHITECTURE.md section 11 still needs lines for the deliberate differences in the engineer's report (read-only arrays, operands that NumPy reads past the end of, overlapping masks, place on StringDType, repeat overflow, take wrap near 2**63, choose with a non-contiguous out), and two more: ravel_multi_index refuses negative lengths in `dims`; an integer power.at that needs a buffer leaves the element unchanged for a negative exponent, where NumPy copies an unwritten buffer.
