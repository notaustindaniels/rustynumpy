//! Shapes and strides, and the overflow-checked arithmetic on them.

use crate::error::{Error, Result};
use smallvec::SmallVec;

/// A shape, a strides vector, or a list of axes. Signed like `npy_intp`.
pub type Dims = SmallVec<[isize; 4]>;

/// Copies a shape or strides. `clone` would do it number by number.
#[inline]
pub fn copy_dims(dims: &Dims) -> Dims {
    if dims.spilled() {
        return Dims::from_slice(dims);
    }
    // SAFETY: Up to four numbers are stored in the vector itself. Then it owns
    // nothing else, and can be copied like an array.
    unsafe { std::ptr::read(dims) }
}

/// The largest number of dimensions an array may have (`NPY_MAXDIMS`).
pub const MAXDIMS: usize = 64;

/// Fails if an array has more dimensions than `arr.flat` and `np.broadcast` support, and all
/// functions that go through arrays with the same iterators in NumPy, like `sort` and `dot`
/// (`NPY_MAXDIMS_LEGACY_ITERS`).
pub fn check_flat_ndim(ndim: usize) -> Result<()> {
    const MAXDIMS_FLAT: usize = 32;
    if ndim > MAXDIMS_FLAT {
        return Err(Error::runtime(format!(
            "this function only supports up to {MAXDIMS_FLAT} dimensions but the array has {ndim}."
        )));
    }
    Ok(())
}

/// Product of `dims`, or `None` when it does not fit in `isize`
/// (`PyArray_OverflowMultiplyList`). An empty list gives 1.
pub fn checked_product(dims: &[isize]) -> Option<isize> {
    // A zero anywhere makes the result zero, however large the other factors.
    if dims.contains(&0) {
        return Some(0);
    }
    dims.iter().try_fold(1isize, |acc, &d| acc.checked_mul(d))
}

/// Product of `dims` for shapes already known to be valid. Arrays whose elements have no
/// bytes may have more elements than fit, which NumPy does not notice either.
#[inline]
pub fn product(dims: &[isize]) -> isize {
    dims.iter()
        .fold(1, |product, &dim| product.wrapping_mul(dim))
}

/// Strides of a C-contiguous array, computed the way NumPy does: dimensions of
/// length 0 or 1 count as 1, so the strides stay usable after a resize.
pub fn c_strides(shape: &[isize], itemsize: isize) -> Dims {
    let mut strides: Dims = SmallVec::from_elem(0, shape.len());
    let mut stride = itemsize;
    for (s, &dim) in strides.iter_mut().zip(shape).rev() {
        *s = stride;
        stride = stride.wrapping_mul(dim.max(1));
    }
    strides
}

/// Strides of a Fortran-contiguous array.
pub fn f_strides(shape: &[isize], itemsize: isize) -> Dims {
    let mut stride = itemsize;
    shape
        .iter()
        .map(|&dim| {
            let s = stride;
            stride = stride.wrapping_mul(dim.max(1));
            s
        })
        .collect()
}

/// Resolves a possibly negative axis (`check_and_adjust_axis`).
pub fn normalize_axis(axis: isize, ndim: usize) -> Result<usize> {
    let n = ndim as isize;
    if axis < -n || axis >= n {
        return Err(Error::axis(axis, ndim));
    }
    Ok(if axis < 0 { axis + n } else { axis } as usize)
}

/// Resolves a possibly negative index (`check_and_adjust_index`), with NumPy's
/// two wordings depending on whether the axis is known.
#[inline]
pub fn normalize_index(index: isize, len: isize, axis: Option<usize>) -> Result<isize> {
    if index < -len || index >= len {
        return Err(index_out_of_bounds(index, len, axis));
    }
    Ok(if index < 0 { index + len } else { index })
}

#[cold]
pub fn index_out_of_bounds(index: isize, len: isize, axis: Option<usize>) -> Error {
    Error::index(match axis {
        Some(axis) => format!("index {index} is out of bounds for axis {axis} with size {len}"),
        None => format!("index {index} is out of bounds for size {len}"),
    })
}

/// Formats a shape for error messages: `()`, `(3,)`, `(2,3)`. Negative lengths
/// stand for new axes; leading ones are left out (`convert_shape_to_string`).
pub fn shape_string(shape: &[isize]) -> String {
    let Some(first) = shape.iter().position(|&dim| dim >= 0) else {
        return "()".to_owned();
    };
    let mut s = String::from("(");
    for (i, dim) in shape[first..].iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if *dim < 0 {
            s.push_str("newaxis");
        } else {
            s.push_str(&dim.to_string());
        }
    }
    // This goes by all axes, not by those shown: `(newaxis, 3)` gives `(3)`.
    s.push_str(if shape.len() == 1 { ",)" } else { ")" });
    s
}

/// Formats a shape like `str` does with a tuple: `()`, `(3,)`, `(2, 3)`.
pub(crate) fn python_tuple(shape: &[isize]) -> String {
    let dims: Vec<String> = shape.iter().map(isize::to_string).collect();
    match &dims[..] {
        [dim] => format!("({dim},)"),
        dims => format!("({})", dims.join(", ")),
    }
}

/// Broadcasts shapes against each other.
pub fn broadcast_shapes(shapes: &[&[isize]]) -> Result<Dims> {
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out: Dims = SmallVec::from_elem(1, ndim);
    for shape in shapes {
        for (o, &dim) in out.iter_mut().rev().zip(shape.iter().rev()) {
            if dim != 1 && *o != dim {
                if *o != 1 {
                    let all: Vec<String> = shapes.iter().map(|s| shape_string(s)).collect();
                    return Err(Error::value(format!(
                        "operands could not be broadcast together with shapes {} ",
                        all.join(" ")
                    )));
                }
                *o = dim;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_match_numpy() {
        assert_eq!(c_strides(&[2, 3, 4], 8).as_slice(), [96, 32, 8]);
        assert_eq!(f_strides(&[2, 3, 4], 8).as_slice(), [8, 16, 48]);
        assert_eq!(c_strides(&[2, 0, 4], 8).as_slice(), [32, 32, 8]);
        assert!(c_strides(&[], 8).is_empty());
    }

    #[test]
    fn shapes_in_messages() {
        assert_eq!(shape_string(&[]), "()");
        assert_eq!(shape_string(&[3]), "(3,)");
        assert_eq!(shape_string(&[2, 3]), "(2,3)");
        assert_eq!(shape_string(&[-1, -1]), "()");
        assert_eq!(shape_string(&[-1, 3]), "(3)");
        assert_eq!(shape_string(&[-1, 3, -1, 2]), "(3,newaxis,2)");
    }

    #[test]
    fn products_detect_overflow() {
        assert_eq!(checked_product(&[isize::MAX, 2]), None);
        assert_eq!(checked_product(&[isize::MAX, 2, 0]), Some(0));
        assert_eq!(checked_product(&[]), Some(1));
    }

    #[test]
    fn broadcasting() {
        assert_eq!(
            broadcast_shapes(&[&[3, 1], &[4]]).unwrap().as_slice(),
            [3, 4]
        );
        assert_eq!(broadcast_shapes(&[&[0], &[1]]).unwrap().as_slice(), [0]);
        assert!(broadcast_shapes(&[&[3], &[4]]).is_err());
    }
}
