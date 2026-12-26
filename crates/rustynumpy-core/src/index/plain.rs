//! A short cut for small arrays that are indexed with a single other array.

use super::copy::{Mover, with_mover};
use super::fancy::holds_intp;
use super::indices::{Axis, Line};
use super::subscript::copy_along_axis;
use crate::alloc::Allocated;
use crate::error::Result;
use crate::flags::{ArrayFlags, Order};
use crate::raw::View;
use smallvec::SmallVec;

/// `array[indices]` for an array with one axis, and another one with integers that can be used
/// as they are, or with as many booleans. `None` for all others: they need an
/// [`Index`](super::Index), with which the result would be the same here, too.
///
/// This makes a list of the indices for which an array of booleans is true, so it should not be
/// a long one.
///
/// # Safety
/// Both arrays must be readable. Arrays holding objects require the host's interpreter lock.
pub unsafe fn get_plain(array: &View<'_>, indices: &View<'_>) -> Result<Option<Allocated>> {
    let line = |view: &View<'_>| match (view.shape, view.strides) {
        (&[len], &[stride]) => {
            let data = view.data;
            Some((len, Line { data, stride }))
        }
        _ => None,
    };
    let (Some((len, items)), Some((mut count, mut chosen))) = (line(array), line(indices)) else {
        return Ok(None);
    };
    let dtype = array.dtype;
    if dtype.itemsize() == 0 {
        return Ok(None);
    }
    let positions: SmallVec<[isize; 32]>;
    if indices.dtype.num().is_bool() {
        if count != len {
            return Ok(None);
        }
        // SAFETY: the caller vouches for the elements.
        let is_true = |i: &isize| unsafe { chosen.item(*i).read() } != 0;
        positions = (0..count).filter(is_true).collect();
        count = positions.len() as isize;
        chosen = Line {
            data: positions.as_ptr().cast_mut().cast(),
            stride: size_of::<isize>() as isize,
        };
    } else if !holds_intp(indices.dtype, indices.flags.contains(ArrayFlags::ALIGNED)) {
        return Ok(None);
    }
    let out = Allocated::uninit(&[count], dtype.clone(), Order::C)?;
    let mover = Mover::new(dtype, dtype, false, true)?;
    let to = Line {
        data: out.data,
        stride: dtype.itemsize() as isize,
    };
    let axis = Axis {
        items,
        len,
        number: Some(0),
    };
    // SAFETY: the caller vouches for the arrays, and there is room for one element per index.
    unsafe {
        with_mover!(&mover, item => {
            copy_along_axis::<_, false>(item, chosen, count as usize, axis, to)
        })?;
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::super::{IndexItem, Subscript};
    use super::*;
    use crate::dtype::DType;
    use crate::raw::RawArray;

    /// Compares the short cut with the general way, and returns whether it was possible.
    #[track_caller]
    fn check(array: &RawArray, indices: &RawArray) -> bool {
        // SAFETY: tests pass valid arrays.
        let short = unsafe { get_plain(&array.into(), &indices.into()) };
        let general = subscript(array, vec![IndexItem::Array(indices.clone())]);
        let bytes = |array: &Allocated| {
            // SAFETY: new arrays are contiguous.
            unsafe { std::slice::from_raw_parts(array.data, array.nbytes()) }.to_vec()
        };
        match (short, general) {
            (Ok(None), _) => false,
            (Ok(Some(short)), Ok(Subscript::New(general))) => {
                assert_eq!(short.dtype, general.dtype);
                assert_eq!(short.shape, general.shape);
                assert_eq!(short.strides, general.strides);
                assert_eq!(bytes(&short), bytes(&general));
                true
            }
            (Err(short), Err(general)) => {
                assert_eq!(short.message(), general.message());
                true
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn same_results_as_the_general_way() {
        let numbers = arange(&[12]);
        let backwards = |array: &RawArray, step: isize| {
            let last = array.data.wrapping_offset(array.nbytes() as isize);
            let size = array.itemsize() as isize;
            let len = array.shape[0] / step;
            let first = last.wrapping_offset(-size);
            RawArray::new(first, &[len], &[-step * size], array.dtype.clone(), false)
        };
        let indices = [
            view(&[0isize, 3, -1, 1, 1], &[5]),
            view(&[0isize; 0], &[0]),
            view(&[2isize, 12], &[2]),
            view(&[2isize, -13], &[2]),
        ];
        let mask = [
            true, false, true, true, false, false, false, false, true, false, true, true,
        ];
        let mask = view(Box::leak(Box::new(mask)), &[12]);
        let half = RawArray::new(mask.data, &[6], &[2], mask.dtype.clone(), false);
        for dtype in [
            "?", "i1", "<i2", ">i4", "<f8", "c16", "S3", "V5", "U2", "M8[s]",
        ] {
            let dtype: DType = dtype.parse().unwrap();
            let array = Allocated::zeros(&[12], dtype.clone(), Order::C).unwrap();
            for i in 0..array.nbytes() {
                // SAFETY: within the array.
                unsafe { array.data.add(i).write((i * 7 % 2) as u8) };
            }
            for index in &indices {
                assert!(check(&array, index));
                assert!(check(&backwards(&array, 2), index));
                assert!(check(&array, &backwards(index, 1)));
            }
            assert!(check(&array, &mask));
            assert!(check(&array, &backwards(&mask, 1)));
            assert!(check(&backwards(&array, 2), &half));
        }
        assert!(check(&zeros(&[0]), &view(&[true; 0], &[0])));
        let mut found = 0;
        // Dtypes with parts that need a loop of their own.
        for dtype in ["i4, S2, <f4", "u1, >i8"] {
            let fields: Vec<_> = dtype
                .split(", ")
                .enumerate()
                .map(|(i, part)| (format!("f{i}"), part.parse::<DType>().unwrap()))
                .collect();
            let dtype = DType::structured(fields, true).unwrap();
            let array = Allocated::zeros(&[12], dtype, Order::C).unwrap();
            found += check(&array, &indices[0]) as usize + check(&array, &mask) as usize;
        }
        assert_eq!(found, 4);

        // Other indices, of which some are errors.
        assert!(!check(&numbers, &half));
        assert!(!check(&numbers, &view(&[1i32, 2], &[2])));
        assert!(!check(&numbers, &view(&[1u64, 2], &[2])));
        assert!(!check(&numbers, &view(&[1.0, 2.0], &[2])));
        assert!(!check(&numbers, &view(&[0isize, 1], &[2, 1])));
        assert!(!check(&numbers, &view(&[1isize], &[])));
        assert!(!check(&arange(&[3, 4]), &indices[0]));
        let bytes = view(&[0u8; 17], &[17]).data;
        let misaligned = RawArray::new(
            bytes.wrapping_add(1),
            &[2],
            &[8],
            DType::of::<isize>(),
            false,
        );
        assert!(!check(&numbers, &misaligned));
        let empty = RawArray::contiguous(bytes, &[3], "S0".parse().unwrap(), false);
        assert!(!check(&empty, &view(&[0isize, 1], &[2])));
    }
}
