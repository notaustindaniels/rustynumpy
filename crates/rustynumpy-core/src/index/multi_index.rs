//! Converting between indices along each axis and positions in C or Fortran order
//! (`arr_ravel_multi_index` and `arr_unravel_index` in `compiled_base.c`).

use super::argument::{Input, Layout, convert};
use super::indices::INTP;
use super::nonzero::walk_strides;
use super::walk::{Operand, Walk, compatible_strides, keep_order};
use super::{MAXARGS, size_in_order};
use crate::alloc::Allocated;
use crate::dims::{Dims, broadcast_shapes};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, ClipMode, Order};
use crate::raw::{RawArray, broadcast_strides};
use smallvec::SmallVec;
use std::borrow::Borrow;

/// Number of indices that are converted together.
const BLOCK: usize = 128;

/// The error for an empty list where an array of integers is expected.
pub fn empty_sequence_error() -> Error {
    Error::type_(
        "indices must be integral: the provided empty sequence was inferred as float. Wrap it with \
         'np.array(indices, dtype=np.intp)'",
    )
}

/// `astype_anyint`
fn check_integers(array: &RawArray) -> Result<()> {
    let num = array.dtype.num();
    if num.is_integer() || num.is_bool() {
        Ok(())
    } else {
        Err(Error::type_("only int indices permitted"))
    }
}

fn order_error() -> Error {
    Error::value("only 'C' or 'F' order is permitted")
}

/// Positions in an array of shape `dims`, whose elements are numbered in the given
/// order, from arrays with the indices along each axis. These broadcast together.
/// `mode` says for each axis what happens to indices that are out of bounds;
/// negative ones are.
///
/// The index arrays are requested one after the other, after `dims` was checked.
///
/// # Safety
/// The index arrays must be readable.
pub unsafe fn ravel_multi_index<A: Borrow<RawArray>>(
    indices: impl IntoIterator<Item = Result<A>, IntoIter: ExactSizeIterator>,
    dims: &[isize],
    mode: impl Fn(usize) -> ClipMode,
    order: Order,
) -> Result<Allocated> {
    if dims.len() + 1 > MAXARGS {
        return Err(Error::value(
            "too many dimensions passed to ravel_multi_index",
        ));
    }
    let factors = position_strides(dims, order)?;
    let indices = indices.into_iter();
    if indices.len() != dims.len() {
        return Err(Error::value(format!(
            "parameter multi_index must be a sequence of length {}",
            dims.len()
        )));
    }
    let indices = indices
        .map(|array| {
            let array = array?;
            check_integers(array.borrow())?;
            Ok(array)
        })
        .collect::<Result<SmallVec<[A; 4]>>>()?;
    let shape = {
        let shapes = indices.iter().map(|array| &array.borrow().shape[..]);
        broadcast_shapes(&shapes.collect::<SmallVec<[&[isize]; 4]>>())?
    };
    if size_in_order(&shape).is_none() {
        return Err(Error::value("iterator is too large"));
    }
    let stretch = |array: &RawArray, strides: &[isize]| {
        broadcast_strides(&shape, &array.shape, strides, "input array")
    };
    let keys = indices
        .iter()
        .map(|array| stretch(array.borrow(), &walk_strides(array.borrow())))
        .collect::<Result<SmallVec<[Dims; 4]>>>()?;
    let perm = keep_order(shape.len(), keys.iter().map(|key| &key[..]));
    let strides = compatible_strides(&perm, &shape, INTP);
    let out = Allocated::with_strides(&shape, &strides, DType::intp(), false)?;
    if out.size() == 0 {
        return Ok(out);
    }
    if dims.contains(&0) {
        return Err(Error::value(
            "cannot unravel if shape has zero entries (is empty).",
        ));
    }
    let arrays = indices
        .into_iter()
        // SAFETY: forwarded.
        .map(|array| unsafe { convert(array, &DType::intp(), Casting::SameKind, Layout::Any) })
        .collect::<Result<SmallVec<[Input<A>; 4]>>>()?;
    let strides = arrays
        .iter()
        .map(|array| stretch(array, &array.strides))
        .collect::<Result<SmallVec<[Dims; 4]>>>()?;
    let mut walk = {
        let operands = arrays
            .iter()
            .zip(&strides)
            .map(|(array, strides)| (array.data, &strides[..]))
            .chain([(out.data, &out.strides[..])]);
        let operands: SmallVec<[Operand; 4]> = operands.collect();
        Walk::new(&shape, &perm, |_| false, &operands)
    };
    loop {
        let (ptrs, strides, n) = walk.run();
        let mut start = 0;
        while start < n {
            let mut positions = [0isize; BLOCK];
            let positions = &mut positions[..BLOCK.min(n - start)];
            let skip = start as isize;
            for (axis, (&dim, &factor)) in dims.iter().zip(&factors).enumerate() {
                let stride = strides[axis];
                // SAFETY: within the index array.
                unsafe {
                    let first = ptrs[axis].offset(skip * stride);
                    add_positions(first, stride, dim, factor, mode(axis), positions)?;
                }
            }
            let stride = strides[dims.len()];
            // SAFETY: within the result.
            unsafe {
                let first = ptrs[dims.len()].offset(skip * stride);
                for (i, &position) in positions.iter().enumerate() {
                    first
                        .offset(i as isize * stride)
                        .cast::<isize>()
                        .write(position);
                }
            }
            start += positions.len();
        }
        if !walk.advance() {
            return Ok(out);
        }
    }
}

/// How many positions one step along each axis is worth.
fn position_strides(dims: &[isize], order: Order) -> Result<Dims> {
    let mut strides = Dims::from_elem(0, dims.len());
    let mut size = 1isize;
    let mut add_axis = |axis: usize| {
        strides[axis] = size;
        size = size.checked_mul(dims[axis])?;
        Some(())
    };
    let axes = 0..dims.len();
    let fits = match order {
        Order::C => axes.rev().try_for_each(&mut add_axis),
        Order::F => axes.into_iter().try_for_each(&mut add_axis),
        Order::Any | Order::Keep => return Err(order_error()),
    };
    if fits.is_none() {
        return Err(Error::value(
            "invalid dims: array size defined by dims is larger than the maximum possible size.",
        ));
    }
    Ok(strides)
}

/// Adds the contribution of one axis to some positions (`ravel_multi_index_loop`).
/// Like NumPy, this makes something up for negative dimensions.
///
/// # Safety
/// The indices must be readable.
#[inline]
unsafe fn add_positions(
    indices: *const u8,
    stride: isize,
    dim: isize,
    factor: isize,
    mode: ClipMode,
    positions: &mut [isize],
) -> Result<()> {
    let indices = (0..).map(|i: isize| {
        // SAFETY: forwarded; there are as many indices as positions.
        unsafe { indices.offset(i * stride).cast::<isize>().read_unaligned() }
    });
    let items = positions.iter_mut().zip(indices);
    let add = |position: &mut isize, index: isize| {
        *position = position.wrapping_add(index.wrapping_mul(factor));
    };
    match mode {
        ClipMode::Raise => {
            // Bad indices make one of these negative.
            let mut signs = dim;
            for (position, index) in items {
                signs |= index | dim.wrapping_sub(1).wrapping_sub(index);
                add(position, index);
            }
            if signs < 0 {
                return Err(Error::value("invalid entry in coordinates array"));
            }
        }
        ClipMode::Wrap => items.for_each(|(position, index)| add(position, wrap(index, dim))),
        ClipMode::Clip => items.for_each(|(position, index)| {
            let index = if index < 0 {
                0
            } else if index >= dim {
                dim.wrapping_sub(1)
            } else {
                index
            };
            add(position, index);
        }),
    }
    Ok(())
}

#[inline]
fn wrap(index: isize, dim: isize) -> isize {
    if index < 0 {
        let index = index.wrapping_add(dim);
        if index < 0 {
            let rest = index.wrapping_rem(dim);
            return if rest == 0 { 0 } else { rest.wrapping_add(dim) };
        }
        index
    } else if index >= dim {
        let index = index.wrapping_sub(dim);
        if index >= dim {
            index.wrapping_rem(dim)
        } else {
            index
        }
    } else {
        index
    }
}

/// The indices along each axis of an array of the given shape for positions in
/// it, counted in the given order.
///
/// The result has the dimensions of `indices` and one more at the end for the axes
/// of `shape`. NumPy returns a tuple of its parts, each a view:
/// `result.index_axis(result.ndim() - 1, axis)`.
///
/// The indices are requested after `shape` was checked.
///
/// # Safety
/// The indices must be readable.
pub unsafe fn unravel_index<A: Borrow<RawArray>>(
    indices: impl FnOnce() -> Result<A>,
    shape: &[isize],
    order: Order,
) -> Result<Allocated> {
    // A size of -1 is NumPy's sign of an overflow, even if it is the product.
    let size = size_in_order(shape)
        .filter(|&size| size != -1)
        .ok_or_else(|| {
            Error::value(
                "dimensions are too large; arrays and shapes with a total size greater than 'intp' are not \
                 supported.",
            )
        })?;
    let indices = indices()?;
    check_integers(indices.borrow())?;
    let ndim = indices.borrow().ndim();
    let naxes = shape.len();
    let perm = keep_order(ndim, [&walk_strides(indices.borrow())[..]].into_iter());
    let mut out_shape = indices.borrow().shape.clone();
    let mut out_strides = compatible_strides(&perm, &out_shape, naxes as isize * INTP);
    out_shape.push(naxes as isize);
    out_strides.push(INTP);
    let mut out = Allocated::with_strides(&out_shape, &out_strides, DType::intp(), false)?;
    if !matches!(order, Order::C | Order::F) {
        return Err(order_error());
    }
    // SAFETY: forwarded.
    let indices = unsafe { convert(indices, &DType::intp(), Casting::SameKind, Layout::Any)? };
    // The strides of the parts are visible even if there are no elements.
    out.set_layout(&out_shape, &out_strides);
    let mut walk = Walk::new(
        &indices.shape,
        &perm,
        |_| false,
        &[(indices.data, &indices.strides)],
    );
    if !walk.is_empty() {
        let mut to = out.data.cast::<isize>();
        loop {
            let (ptrs, strides, n) = walk.run();
            for i in 0..n as isize {
                // SAFETY: within the indices, and there is one item for each axis
                // and index in the result, in the order of iteration.
                unsafe {
                    let index = ptrs[0].offset(i * strides[0]).cast::<isize>();
                    let mut rest = index.read_unaligned();
                    if rest < 0 || rest >= size {
                        return Err(Error::value(format!(
                            "index {rest} is out of bounds for array with size {size}"
                        )));
                    }
                    // There is an element, so no dimension is 0.
                    let mut split = |axis: usize| {
                        let dim = shape[axis];
                        let next = rest / dim;
                        to.add(axis).write(rest - next * dim);
                        rest = next;
                    };
                    match order {
                        Order::C => (0..naxes).rev().for_each(&mut split),
                        _ => (0..naxes).for_each(&mut split),
                    }
                    to = to.add(naxes);
                }
            }
            if !walk.advance() {
                break;
            }
        }
    }
    if naxes == 0 && ndim != 0 {
        return Err(Error::value(
            "multiple indices are not supported for 0d arrays",
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::error::ErrorKind;
    use ClipMode::{Clip, Raise, Wrap};

    /// `np.ravel_multi_index(indices, dims, mode, order)`
    fn ravel(
        indices: &[RawArray],
        dims: &[isize],
        modes: &[ClipMode],
        order: Order,
    ) -> Result<Allocated> {
        // SAFETY: valid arrays.
        unsafe { ravel_multi_index(indices.iter().map(Ok), dims, |axis| modes[axis], order) }
    }

    fn list(values: &'static [isize]) -> RawArray {
        view(values, &[values.len() as isize])
    }

    #[test]
    fn positions_from_indices() {
        let raise = &[Raise; 2];
        let indices = [list(&[3, 6, 6]), view(&[4u8, 5, 1], &[3])];
        let result = ravel(&indices, &[7, 6], raise, Order::C).unwrap();
        assert_array(&result, &[3], &[8], [22, 41, 37]);
        let result = ravel(&indices, &[7, 6], raise, Order::F).unwrap();
        assert_array(&result, &[3], &[8], [31, 41, 13]);
        let indices = [list(&[3, 1, 4]), list(&[4, 5, 1])];
        let result = ravel(&indices, &[4, 4], &[Clip, Wrap], Order::C).unwrap();
        assert_array(&result, &[3], &[8], [12, 5, 13]);
        let result = ravel(&[list(&[-9, -8, -4, -1, 4, 9])], &[4], &[Wrap], Order::C);
        assert_array(&result.unwrap(), &[6], &[8], [3, 0, 0, 3, 0, 1]);
        let indices = [view(&[1isize, 2], &[2, 1]), list(&[0, 1, 2])];
        let result = ravel(&indices, &[3, 3], raise, Order::C).unwrap();
        assert_array(&result, &[2, 3], &[24, 8], [3, 4, 5, 6, 7, 8]);
        // np.ravel_multi_index((), ())
        let result = ravel(&[], &[], &[], Order::C).unwrap();
        assert_array(&result, &[], &[], [0]);
    }

    #[test]
    fn results_have_the_memory_layout_of_the_indices() {
        let fortran = view(&[0isize, 1, 2, 0, 1, 2], &[3, 2]).transpose(&[1, 0]);
        let result = ravel(&[fortran], &[3], &[Raise], Order::C).unwrap();
        assert_array(&result, &[2, 3], &[8, 16], [0, 2, 1, 1, 0, 2]);
        // Not their direction.
        let reversed = arange(&[3]);
        let reversed_view = RawArray::new(
            reversed.data.wrapping_add(16),
            &[3],
            &[-8],
            reversed.dtype.clone(),
            false,
        );
        let result = ravel(&[reversed_view], &[3], &[Raise], Order::C).unwrap();
        assert_array(&result, &[3], &[8], [2, 1, 0]);
    }

    /// Dimensions below zero make no sense, but NumPy accepts them.
    #[test]
    fn negative_dimensions() {
        let ravel = |dims: &[isize], mode| {
            let result = ravel(&[list(&[1]), list(&[0])], dims, &[mode; 2], Order::C);
            values::<i64>(&result.unwrap())
        };
        assert_eq!(ravel(&[-3, 1], Wrap), [1]);
        assert_eq!(ravel(&[-3, 1], Clip), [-4]);
        assert_eq!(ravel(&[3, -1], Clip), [-3]);
    }

    #[test]
    fn ravel_errors() {
        let error = |indices: &[RawArray], dims: &[isize], order| {
            let (kind, message) = message(ravel(indices, dims, &[Raise; 64], order));
            let expected = if message == "only int indices permitted" {
                ErrorKind::Type
            } else {
                ErrorKind::Value
            };
            assert_eq!(kind, expected);
            message
        };
        let (zero, one) = (|| list(&[0]), || list(&[1]));
        for bad in [6, -1] {
            assert_eq!(
                error(&[one(), view(&[bad], &[1])], &[7, 6], Order::C),
                "invalid entry in coordinates array"
            );
        }
        assert_eq!(
            error(&[view(&[1.0], &[1]), one()], &[7, 6], Order::C),
            "only int indices permitted"
        );
        assert_eq!(
            error(&[one()], &[7, 6], Order::C),
            "parameter multi_index must be a sequence of length 2"
        );
        assert_eq!(
            error(&[one(), one()], &[1 << 62, 6], Order::C),
            "invalid dims: array size defined by dims is larger than the maximum possible size."
        );
        assert_eq!(
            error(&[one(), one()], &[7, 6], Order::Any),
            "only 'C' or 'F' order is permitted"
        );
        assert_eq!(
            error(&[zero(), one()], &[0, 6], Order::C),
            "cannot unravel if shape has zero entries (is empty)."
        );
        assert_eq!(
            error(&[list(&[1, 2]), list(&[1, 2, 3])], &[7, 6], Order::C),
            "operands could not be broadcast together with shapes (2,) (3,) "
        );
        assert_eq!(
            error(&vec![zero(); 64], &[1; 64], Order::C),
            "too many dimensions passed to ravel_multi_index"
        );
        // Without any indices it does not matter that there are no elements.
        assert!(ravel(&[list(&[]), list(&[])], &[0, 6], &[Raise; 2], Order::C).is_ok());
    }

    /// `np.unravel_index(indices, shape, order)`
    fn unravel(indices: &RawArray, shape: &[isize], order: Order) -> Result<Allocated> {
        // SAFETY: valid arrays.
        unsafe { unravel_index(|| Ok(indices), shape, order) }
    }

    /// Checks the arrays with the indices along each axis.
    #[track_caller]
    fn assert_parts(result: Allocated, shape: &[isize], strides: &[isize], parts: &[&[i64]]) {
        let axis = result.ndim() - 1;
        assert_eq!(result.shape[axis], parts.len() as isize);
        for (i, part) in parts.iter().enumerate() {
            let array = result.index_axis(axis, i as isize);
            assert_array(&array, shape, strides, part.iter().copied());
        }
    }

    #[test]
    fn indices_from_positions() {
        let positions = list(&[22, 41, 37]);
        let result = unravel(&positions, &[7, 6], Order::C).unwrap();
        assert_parts(result, &[3], &[16], &[&[3, 6, 6], &[4, 5, 1]]);
        let result = unravel(&positions, &[7, 6], Order::F).unwrap();
        assert_parts(result, &[3], &[16], &[&[1, 6, 2], &[3, 5, 5]]);
        let result = unravel(&view(&[1u8, 2, 3, 4], &[2, 2]), &[2, 3], Order::C).unwrap();
        let parts: [&[i64]; 2] = [&[0, 0, 1, 1], &[1, 2, 0, 1]];
        assert_parts(result, &[2, 2], &[32, 16], &parts);
        // np.unravel_index(np.arange(6).reshape(2, 3, order='F'), (2, 3))
        let fortran = arange(&[3, 2]);
        let result = unravel(&fortran.transpose(&[1, 0]), &[2, 3], Order::C).unwrap();
        let parts: [&[i64]; 2] = [&[0, 0, 1, 0, 1, 1], &[0, 2, 1, 1, 0, 2]];
        assert_parts(result, &[2, 3], &[16, 32], &parts);
        let result = unravel(&list(&[]), &[3, 4], Order::C).unwrap();
        assert_parts(result, &[0], &[16], &[&[], &[]]);
        let zero = view(&[0isize], &[]);
        assert_eq!(unravel(&zero, &[], Order::C).unwrap().shape[..], [0]);
        let one = view(&[1isize], &[]);
        let result = unravel(&one, &[-2, -3], Order::C).unwrap();
        assert_parts(result, &[], &[], &[&[0], &[1]]);
    }

    #[test]
    fn unravel_errors() {
        let error =
            |indices: &RawArray, shape: &[isize], order| message(unravel(indices, shape, order)).1;
        let one = list(&[1]);
        for shape in [&[1 << 62, 6][..], &[-1]] {
            assert_eq!(
                error(&one, shape, Order::C),
                "dimensions are too large; arrays and shapes with a total size greater than 'intp' are not \
                 supported."
            );
        }
        for (position, name) in [(12, "12"), (-1, "-1")] {
            assert_eq!(
                error(&view(&[position], &[1]), &[3, 4], Order::C),
                format!("index {name} is out of bounds for array with size 12")
            );
        }
        assert_eq!(
            error(&list(&[0]), &[], Order::C),
            "multiple indices are not supported for 0d arrays"
        );
        assert_eq!(
            error(&view(&[1.0], &[1]), &[3, 4], Order::C),
            "only int indices permitted"
        );
        assert_eq!(
            error(&one, &[3, 4], Order::Keep),
            "only 'C' or 'F' order is permitted"
        );
    }
}
