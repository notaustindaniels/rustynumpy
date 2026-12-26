//! Indexing: `arr[index]`, `arr[index] = value` and the functions around it.
//!
//! A host parses its index objects into [`IndexItem`]s and classifies them with
//! an [`IndexBuilder`], which reports mistakes that do not depend on the
//! contents of the array. [`Index::select`] then checks integers and slices, and
//! says what is left to do: read or write one element, use a view, or go
//! through a boolean array or index arrays. [`get`] and [`set`] do all of it at
//! once. [`field`], [`fields`] and [`item`] are the parts of `arr["name"]`,
//! `arr[["a", "b"]]` and iteration over an array.
//!
//! [`MapIter`] visits what an index selects, which is what `ufunc.at` needs.
//! [`FlatIter`] treats an array as if it had one dimension (`arr.flat`) or was
//! broadcast to another shape (`np.broadcast`).
//!
//! [`take`], [`put`], [`putmask`], [`place`], [`compress`], [`repeat`],
//! [`choose`], [`nonzero`], [`diagonal`], [`ravel_multi_index`] and
//! [`unravel_index`] are the NumPy functions of these names. They take an
//! [`Argument`] where NumPy accepts anything that it can turn into an array,
//! because it matters when that happens.
//!
//! Functions here never touch host objects unless the arrays hold some
//! (`dtype.needs_api()`), so a host may release its interpreter lock around them
//! otherwise.
//!
//! Ported from `mapping.c`, the `mapiter` functions of
//! `lowlevel_strided_loops.c.src`, the indexing functions of `item_selection.c`
//! and `compiled_base.c`, and the subscript functions and the neighborhood
//! iterator of `iterators.c`.

mod argument;
mod boolean;
mod choose;
mod copy;
mod fancy;
mod flat;
mod indices;
mod mapiter;
mod multi_index;
mod neighborhood;
mod nonzero;
mod prepare;
mod put;
mod subscript;
mod take;
#[cfg(test)]
mod testing;
mod view;
mod walk;

pub use argument::Argument;
pub use boolean::Masked;
pub use choose::choose;
pub use flat::{FlatElements, FlatIter, FlatSelection, broadcast, flat_item_error, set_flat};
pub use mapiter::{IndexedRun, MapIter, Run};
pub use multi_index::{empty_sequence_error, ravel_multi_index, unravel_index};
pub use neighborhood::{Center, Neighborhood, Padding};
pub use nonzero::{nonzero, nonzero_column};
pub use prepare::{Index, IndexBuilder, IndexItem, Indexed, LateSlice};
pub use put::{place, put, putmask};
pub use subscript::{Fancy, Selection, Subscript, get, set};
pub use take::{compress, repeat, take};
pub use view::{diagonal, element, field, fields, item, slice_indices};

use crate::dtype::{DType, TypeNum};
use crate::flags::bit_flags;
use crate::overlap::{Overlap, solve_may_share_memory};
use crate::raw::RawArray;

bit_flags! {
    /// The kinds of entries an index consists of (`mapping.h`).
    IndexKind: u32 {
        INTEGER = 1;
        NEWAXIS = 2;
        SLICE = 4;
        ELLIPSIS = 8;
        /// Index arrays, including those made from booleans.
        FANCY = 16;
        /// A single boolean array of the same shape as the indexed array.
        BOOL = 32;
        /// An integer given as a 0-d array, which makes the result a copy.
        SCALAR_ARRAY = 64;
    }
}

/// The largest number of arrays that NumPy's functions take (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

/// The product of dimensions, or `None` if it does not fit
/// (`PyArray_OverflowMultiplyList`). An empty axis only helps if it comes before
/// the product gets too large.
fn size_in_order(shape: &[isize]) -> Option<isize> {
    let mut size = 1isize;
    for &dim in shape {
        if dim == 0 {
            return Some(0);
        }
        size = size.checked_mul(dim)?;
    }
    Some(size)
}

/// The dtype of new arrays for elements of `dtype`: empty strings get room for
/// one character (`PyArray_NewFromDescr`).
fn dtype_of_new(dtype: &DType) -> DType {
    match dtype.num() {
        TypeNum::String if dtype.itemsize() == 0 => dtype.with_itemsize(1),
        TypeNum::Unicode if dtype.itemsize() == 0 => dtype.with_itemsize(4),
        _ => dtype.clone(),
    }
}

/// Whether writing to one array may change the other, going by a quick check
/// that errs on the safe side.
fn shares_memory(a: &RawArray, b: &RawArray) -> bool {
    solve_may_share_memory(a, b, 1) != Overlap::No
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use crate::alloc::Allocated;
    use crate::flags::ClipMode;

    /// There are no arrays of empty strings except for views, so whatever is
    /// selected from one has the dtype `S1` or `U1`.
    #[test]
    fn empty_strings_get_room_for_one_character() {
        for (dtype, new_dtype) in [("S0", "S1"), ("U0", "U1")] {
            let memory = [1u8; 8];
            let shape = [2, 2];
            let strings = RawArray::contiguous(
                memory.as_ptr().cast_mut(),
                &shape,
                dtype.parse().unwrap(),
                false,
            );
            let indices = view(&[0isize, -1, 1], &[3]);
            let mask = view(&[true, true, false, true], &shape);
            let get = |items| match subscript(&strings, items).unwrap() {
                Subscript::New(result) => result,
                other => panic!("{other:?}"),
            };
            let mut flat = FlatIter::new(&strings).unwrap();
            let mut flat_get = |item| {
                let mut index = IndexBuilder::with_target(1, Indexed::FlatIter).unwrap();
                let shape = [flat.size()];
                // SAFETY: valid arrays.
                let result = unsafe {
                    index.push(item, &shape).unwrap();
                    flat.get(index.finish(&shape).unwrap()).unwrap()
                };
                match result {
                    Subscript::New(result) => result,
                    other => panic!("{other:?}"),
                }
            };
            let of = |array: &RawArray| IndexItem::Array(array.clone());
            // SAFETY: valid arrays.
            let functions = unsafe {
                [
                    take(&strings, &indices, None, None, ClipMode::Raise)
                        .unwrap()
                        .unwrap(),
                    take(&strings, &indices, Some(0), None, ClipMode::Clip)
                        .unwrap()
                        .unwrap(),
                    repeat(&strings, view(&[3isize, 1], &[2]), Some(0)).unwrap(),
                    choose(
                        &indices.index_axis(0, 0),
                        std::slice::from_ref(&strings),
                        &strings.dtype,
                        None,
                        ClipMode::Raise,
                    )
                    .unwrap()
                    .unwrap(),
                ]
            };
            let subscripts = [
                get(vec![of(&indices)]),
                get(vec![of(&indices), of(&indices)]),
                get(vec![of(&mask)]),
                get(vec![of(&indices.index_axis(0, 0))]),
                flat_get(all()),
                flat_get(of(&indices)),
            ];
            let shapes = [
                &[3][..],
                &[3, 2],
                &[4, 2],
                &[2, 2],
                &[3, 2],
                &[3],
                &[3],
                &[2],
                &[4],
                &[3],
            ];
            let results: Vec<Allocated> = functions.into_iter().chain(subscripts).collect();
            assert_eq!(results.len(), shapes.len());
            for (result, shape) in results.iter().zip(shapes) {
                assert_eq!(&result.shape[..], shape);
                assert_eq!(result.dtype, new_dtype.parse().unwrap());
                // The first bytes of the elements, which may all be in the same place.
                let bytes = DType::of::<u8>();
                let bytes = RawArray::new(result.data, shape, &result.strides, bytes, false);
                assert!(values::<u8>(&bytes).iter().all(|&byte| byte == 0));
            }
        }
    }
}
