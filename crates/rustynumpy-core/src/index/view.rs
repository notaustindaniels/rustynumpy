//! Indexing without index arrays, which selects a view of the array's memory
//! (`get_item_pointer`, `get_view_from_index`, `array_item` and
//! `_get_field_view` in `mapping.c`, `PyArray_Diagonal` in `item_selection.c`).

use super::prepare::{Entry, Index};
use crate::dims::{Dims, MAXDIMS, c_strides, normalize_index};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::ArrayFlags;
use crate::raw::{RawArray, View};

/// The address of the element at `index`, which must have an entry for every
/// axis. Negative entries count from the end.
pub fn element(array: &RawArray, index: &[isize]) -> Result<*mut u8> {
    debug_assert_eq!(index.len(), array.ndim());
    let mut data = array.data;
    for (axis, (&i, (&len, &stride))) in index
        .iter()
        .zip(array.shape.iter().zip(&array.strides))
        .enumerate()
    {
        data = data.wrapping_offset(normalize_index(i, len, Some(axis))? * stride);
    }
    Ok(data)
}

/// Evaluates `start:stop:step` for an axis of length `len`: the first position
/// and the number of positions (`PySlice_Unpack`, `PySlice_AdjustIndices`).
/// Together with `step` they describe the selected elements.
pub fn slice_indices(
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
    len: isize,
) -> Result<(isize, isize, isize)> {
    let step = step.unwrap_or(1).max(-isize::MAX);
    if step == 0 {
        return Err(Error::value("slice step cannot be zero"));
    }
    let (before, after) = if step < 0 { (-1, len - 1) } else { (0, len) };
    let clamp = |bound: isize| {
        let bound = if bound < 0 { bound + len } else { bound };
        bound.clamp(before, after)
    };
    let start = start.map_or(if step < 0 { after } else { before }, clamp);
    let stop = stop.map_or(if step < 0 { before } else { after }, clamp);
    let count = if step < 0 {
        if stop < start {
            (start - stop - 1) / -step + 1
        } else {
            0
        }
    } else if start < stop {
        (stop - start - 1) / step + 1
    } else {
        0
    };
    // NumPy points empty slices at the start of the axis.
    Ok(if count == 0 {
        (0, 0, 1)
    } else {
        (start, count, step)
    })
}

/// Selects a part of an array, axis by axis.
pub struct Cut<'a> {
    array: View<'a>,
    /// The next axis of the array.
    axis: usize,
    data: *mut u8,
    shape: Dims,
    strides: Dims,
}

impl<'a> Cut<'a> {
    #[inline]
    pub fn new(array: View<'a>) -> Cut<'a> {
        Cut {
            array,
            axis: 0,
            data: array.data,
            shape: Dims::new(),
            strides: Dims::new(),
        }
    }

    /// The number of axes that the part has so far.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// The number of axes that nothing has been selected of yet.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.array.shape.len() - self.axis
    }

    /// The length of the next axis.
    ///
    /// # Panics
    /// If there is none, like the methods that select something.
    #[inline]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> isize {
        self.array.shape[self.axis]
    }

    /// One position of the next axis, which the part does not have.
    #[inline]
    pub fn integer(&mut self, i: isize) -> Result<()> {
        let i = normalize_index(i, self.len(), Some(self.axis))?;
        self.move_by(i);
        self.axis += 1;
        Ok(())
    }

    /// `count` positions of the next axis, as [`slice_indices`] returns them.
    #[inline]
    pub fn slice(&mut self, (start, count, step): (isize, isize, isize)) {
        self.move_by(start);
        self.shape.push(count);
        // The stride is meaningless if there is only one element.
        let stride = self.array.strides[self.axis];
        self.strides.push(stride.wrapping_mul(step));
        self.axis += 1;
    }

    /// The next `count` axes as they are.
    #[inline]
    pub fn keep(&mut self, count: usize) {
        let axes = self.axis..self.axis + count;
        self.shape
            .extend_from_slice(&self.array.shape[axes.clone()]);
        self.strides.extend_from_slice(&self.array.strides[axes]);
        self.axis += count;
    }

    /// A new axis of length 1.
    #[inline]
    pub fn new_axis(&mut self) {
        self.shape.push(1);
        self.strides.push(0);
    }

    /// The position 0 of the next axis, which may have no length.
    fn skip(&mut self) {
        self.axis += 1;
    }

    #[inline]
    fn move_by(&mut self, count: isize) {
        let offset = self.array.strides[self.axis].wrapping_mul(count);
        self.data = self.data.wrapping_offset(offset);
    }

    /// What has been selected, if this was done for all axes.
    #[inline]
    pub fn view(&self) -> View<'_> {
        debug_assert_eq!(self.remaining(), 0);
        let mut view = View {
            data: self.data,
            shape: &self.shape,
            strides: &self.strides,
            dtype: self.array.dtype,
            flags: (self.array.flags).without(ArrayFlags::OWNDATA | ArrayFlags::WRITEBACKIFCOPY),
        };
        view.update_flags();
        view
    }
}

impl From<Cut<'_>> for RawArray {
    fn from(cut: Cut<'_>) -> RawArray {
        let flags = cut.view().flags;
        RawArray {
            data: cut.data,
            shape: cut.shape,
            strides: cut.strides,
            dtype: cut.array.dtype.clone(),
            flags,
        }
    }
}

/// The view selected by the entries that are not index arrays. Axes with index
/// arrays are left out, as if they were at position 0.
pub(super) fn subspace(index: &Index, array: &RawArray) -> Result<RawArray> {
    let mut cut = Cut::new(array.into());
    for entry in &index.entries {
        match entry {
            Entry::Integer(i) => cut.integer(*i)?,
            Entry::Slice(slice) => cut.slice(slice.evaluate(cut.len())?),
            Entry::Ellipsis(count) => cut.keep(*count),
            Entry::NewAxis => cut.new_axis(),
            Entry::Bool { .. } => {}
            Entry::Fancy { .. } => cut.skip(),
        }
    }
    Ok(cut.into())
}

/// `array[i]` through the sequence protocol of the host, which has already added
/// the length to negative positions. The result is a view with one dimension less,
/// or without any dimensions for an element of a 1-d array.
pub fn item(array: View<'_>, i: isize) -> Result<Cut<'_>> {
    let Some(&len) = array.shape.first() else {
        return Err(Error::index("too many indices for array"));
    };
    let mut cut = Cut::new(array);
    // What is still negative is an error. Report the number that was asked for.
    cut.integer(if i < 0 { i.wrapping_sub(len) } else { i })?;
    cut.keep(cut.remaining());
    Ok(cut)
}

/// The field `name` of a structured array. If its dtype is a sub-array, the
/// view has its dimensions, too.
pub fn field(array: &RawArray, name: &str) -> Result<RawArray> {
    let field = array
        .dtype
        .field(name)
        .ok_or_else(|| Error::value(format!("no field of name {name}")))?;
    let (dtype, inner): (&DType, &[isize]) = match field.dtype.subarray_info() {
        Some((base, shape)) => (base, shape),
        None => (&field.dtype, &[]),
    };
    let mut shape = array.shape.clone();
    shape.extend_from_slice(inner);
    if shape.len() > MAXDIMS {
        return Err(Error::value(format!(
            "number of dimensions must be within [0, {MAXDIMS}]"
        )));
    }
    let mut strides = array.strides.clone();
    strides.extend(c_strides(inner, dtype.itemsize() as isize));
    Ok(RawArray::new(
        array.data.wrapping_add(field.offset),
        &shape,
        &strides,
        dtype.clone(),
        array.is_writeable(),
    ))
}

/// Several fields of a structured array, which stay where they are.
pub fn fields<S: AsRef<str>>(array: &RawArray, names: &[S]) -> Result<RawArray> {
    let dtype = array.dtype.select_fields(names)?;
    Ok(RawArray::new(
        array.data,
        &array.shape,
        &array.strides,
        dtype,
        array.is_writeable(),
    ))
}

/// The elements whose positions along two axes differ by `offset`, as a read-only
/// view with the diagonal as its last axis.
pub fn diagonal(array: &RawArray, offset: isize, axis1: isize, axis2: isize) -> Result<RawArray> {
    let ndim = array.ndim();
    if ndim < 2 {
        return Err(Error::value(
            "diag requires an array of at least two dimensions",
        ));
    }
    let adjust = |axis: isize, name: &'static str| {
        let adjusted = if axis < 0 { axis + ndim as isize } else { axis };
        if (0..ndim as isize).contains(&adjusted) {
            Ok(adjusted as usize)
        } else {
            Err(Error::axis_with_prefix(axis, ndim, Some(name.into())))
        }
    };
    let (axis1, axis2) = (adjust(axis1, "axis1")?, adjust(axis2, "axis2")?);
    if axis1 == axis2 {
        return Err(Error::value("axis1 and axis2 cannot be the same"));
    }
    let (stride1, stride2) = (array.strides[axis1], array.strides[axis2]);
    let (mut len1, mut len2) = (array.shape[axis1], array.shape[axis2]);
    let skip = isize::try_from(offset.unsigned_abs()).unwrap_or(isize::MAX);
    let skip_stride = if offset >= 0 {
        len2 -= skip;
        stride2
    } else {
        len1 -= skip;
        stride1
    };
    let len = len1.min(len2);
    let data = if len < 0 {
        array.data
    } else {
        array.data.wrapping_offset(skip.wrapping_mul(skip_stride))
    };
    let others = |values: &[isize], last: isize| -> Dims {
        (0..ndim)
            .filter(|&axis| axis != axis1 && axis != axis2)
            .map(|axis| values[axis])
            .chain([last])
            .collect()
    };
    Ok(RawArray::new(
        data,
        &others(&array.shape, len.max(0)),
        &others(&array.strides, stride1.wrapping_add(stride2)),
        array.dtype.clone(),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn slices_select_what_python_does() {
        // Every combination, compared with a direct reading of the definition.
        let bounds = [
            None,
            Some(-7),
            Some(-3),
            Some(-1),
            Some(0),
            Some(1),
            Some(2),
            Some(5),
            Some(9),
        ];
        for len in 0..6isize {
            for start in bounds {
                for stop in bounds {
                    for step in [-7isize, -2, -1, 1, 2, 3, 7] {
                        let resolve =
                            |bound: Option<isize>, default: isize, low: isize, high: isize| {
                                match bound {
                                    None => default,
                                    Some(b) => (if b < 0 { b + len } else { b }).clamp(low, high),
                                }
                            };
                        let mut expected = vec![];
                        if step > 0 {
                            let (mut i, stop) =
                                (resolve(start, 0, 0, len), resolve(stop, len, 0, len));
                            while i < stop {
                                expected.push(i);
                                i += step;
                            }
                        } else {
                            let (mut i, stop) = (
                                resolve(start, len - 1, -1, len - 1),
                                resolve(stop, -1, -1, len - 1),
                            );
                            while i > stop {
                                expected.push(i);
                                i += step;
                            }
                        }
                        let (first, count, step) =
                            slice_indices(start, stop, Some(step), len).unwrap();
                        let found: Vec<isize> = (0..count).map(|i| first + i * step).collect();
                        assert_eq!(found, expected, "{start:?}:{stop:?}:{step} of {len}");
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_slices() {
        let (min, max) = (isize::MIN, isize::MAX);
        assert_eq!(
            slice_indices(Some(max), Some(min), Some(min), 5).unwrap(),
            (4, 1, -max)
        );
        assert_eq!(
            slice_indices(Some(min), Some(max), Some(max), 5).unwrap(),
            (0, 1, max)
        );
        assert_eq!(
            slice_indices(Some(min), Some(max), Some(1), max).unwrap(),
            (0, max, 1)
        );
        assert_eq!(
            slice_indices(None, None, Some(0), 5).unwrap_err().message(),
            "slice step cannot be zero"
        );
    }

    #[test]
    fn items_of_a_sequence() {
        let item = |array: &RawArray, i| super::item(array.into(), i).map(RawArray::from);
        let array = arange(&[3, 4]);
        // Python has added the length already.
        for i in [2, -1] {
            let row = item(&array, if i < 0 { i + 3 } else { i }).unwrap();
            assert_array(&row, &[4], &[8], [8, 9, 10, 11]);
        }
        let element = item(&item(&array, 1).unwrap(), 2).unwrap();
        assert_array(&element, &[], &[], [6]);
        let error = |i| message(item(&array, i)).1;
        assert_eq!(error(3), "index 3 is out of bounds for axis 0 with size 3");
        assert_eq!(
            error(-4 + 3),
            "index -4 is out of bounds for axis 0 with size 3"
        );
        assert_eq!(message(item(&element, 0)).1, "too many indices for array");
    }

    #[test]
    fn parts_of_an_array() {
        let array = arange(&[2, 3, 4]);
        let mut cut = Cut::new((&*array).into());
        assert_eq!((cut.remaining(), cut.len()), (3, 2));
        cut.integer(-1).unwrap();
        cut.new_axis();
        cut.keep(1);
        cut.slice(slice_indices(None, None, Some(-3), cut.len()).unwrap());
        assert_eq!(cut.remaining(), 0);
        let expected = [15, 12, 19, 16, 23, 20];
        assert_array(&cut.into(), &[1, 3, 2], &[0, 32, -24], expected);

        let mut cut = Cut::new((&*array).into());
        let error = message(cut.integer(2)).1;
        assert_eq!(error, "index 2 is out of bounds for axis 0 with size 2");
        cut.keep(3);
        assert!(cut.view().flags.contains(ArrayFlags::C_CONTIGUOUS));
        assert!(!cut.view().flags.contains(ArrayFlags::OWNDATA));
        assert_eq!(cut.view().data, array.data);
    }

    #[test]
    fn fields_are_views() {
        let block = DType::subarray(DType::of::<f32>(), &[2, 3]).unwrap();
        let members = [
            ("a", DType::of::<i32>()),
            ("b", block),
            ("c", "S3".parse().unwrap()),
            ("d", DType::of::<i16>()),
        ];
        let dtype = DType::structured(members, false).unwrap();
        let array = RawArray::contiguous(64 as *mut u8, &[2, 2], dtype, true);
        let a = field(&array, "a").unwrap();
        assert_eq!((&a.shape[..], &a.strides[..]), (&[2, 2][..], &[66, 33][..]));
        assert_eq!((a.data as usize, a.dtype), (64, DType::of::<i32>()));
        // The dimensions of sub-arrays come last.
        let b = field(&array, "b").unwrap();
        assert_eq!(b.shape[..], [2, 2, 2, 3]);
        assert_eq!(b.strides[..], [66, 33, 12, 4]);
        assert_eq!((b.data as usize, b.dtype), (68, DType::of::<f32>()));
        assert_eq!(
            message(field(&array, "x")),
            (ErrorKind::Value, "no field of name x".into())
        );
        let both = fields(&array, &["c", "a"]).unwrap();
        assert_eq!(both.strides[..], [66, 33]);
        assert_eq!(
            format!("{:?}", both.dtype),
            "dtype({'names': ['c', 'a'], 'formats': ['S3', '<i4'], 'offsets': [28, 0], 'itemsize': 33})"
        );
        assert_eq!(
            message(fields(&array, &["c", "c"])),
            (ErrorKind::Value, "duplicate field of name 'c'".into())
        );
        assert_eq!(
            message(fields(&array, &["c", "x"])),
            (ErrorKind::Key, "x".into())
        );
    }

    #[test]
    fn diagonals() {
        // np.arange(24).reshape(2, 3, 4).diagonal(offset, axis1, axis2)
        let array = arange(&[2, 3, 4]);
        let check =
            |(offset, axis1, axis2), shape: &[isize], strides: &[isize], expected: &[i64]| {
                let view = diagonal(&array, offset, axis1, axis2).unwrap();
                assert!(!view.is_writeable());
                assert_array(&view, shape, strides, expected.iter().copied());
            };
        let expected = [0, 16, 1, 17, 2, 18, 3, 19];
        check((0, 0, 1), &[4, 2], &[8, 128], &expected);
        check((1, 1, 2), &[2, 3], &[96, 40], &[1, 6, 11, 13, 18, 23]);
        check((-1, 2, 0), &[3, 2], &[32, 104], &[1, 14, 5, 18, 9, 22]);
        for offset in [9, -9, isize::MAX, isize::MIN] {
            check((offset, 1, 2), &[2, 0], &[96, 40], &[]);
        }
        let error = |axis1, axis2| message(diagonal(&array, 0, axis1, axis2));
        assert_eq!(
            error(1, -2),
            (
                ErrorKind::Value,
                "axis1 and axis2 cannot be the same".into()
            )
        );
        assert_eq!(
            error(3, 0),
            (
                ErrorKind::Axis,
                "axis1: axis 3 is out of bounds for array of dimension 3".into()
            )
        );
        assert_eq!(
            error(0, -4).1,
            "axis2: axis -4 is out of bounds for array of dimension 3"
        );
        assert_eq!(
            message(diagonal(&arange(&[3]), 0, 0, 1)).1,
            "diag requires an array of at least two dimensions"
        );
    }

    #[test]
    fn full_integer_indices() {
        let array = RawArray::contiguous(64 as *mut u8, &[2, 3], DType::of::<f64>(), true);
        assert_eq!(element(&array, &[-1, 1]).unwrap() as usize, 64 + 32);
        let error = element(&array, &[0, -4]).unwrap_err();
        assert_eq!(
            error.message(),
            "index -4 is out of bounds for axis 1 with size 3"
        );
    }
}
