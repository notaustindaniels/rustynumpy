//! Products of vectors and matrices of floating point numbers (`cblasfuncs.c`).

use crate::alloc::Allocated;
use crate::error::Result;
use crate::flags::Order;
use crate::linalg_kernels::{Scalar, blas};
use crate::loops::{gemm, gemv, gram, matrix_operand, vector_product, without_stray_flags};
use crate::raw::{RawArray, StridedLoop, strides_for};
use crate::transfer::to_new;

/// The kinds of arrays that NumPy tells apart (`_select_matrix_shape`). Arrays without
/// elements can be of any kind.
#[derive(Clone, Copy, PartialEq)]
enum Shape {
    /// A single element.
    Scalar,
    /// A vector, or a matrix with one column.
    Column,
    /// A matrix with one row.
    Row,
    Matrix,
}

impl Shape {
    fn of(array: &RawArray) -> Shape {
        match array.shape[..] {
            [] | [..=1] | [..=1, 1] => Shape::Scalar,
            [_] | [_, 1] => Shape::Column,
            [..=1, _] => Shape::Row,
            _ => Shape::Matrix,
        }
    }
}

/// Whether an array counts as a single number, by which all elements of the other one are
/// multiplied.
pub(super) fn is_single_number(array: &RawArray) -> bool {
    Shape::of(array) == Shape::Scalar
}

/// Whether NumPy passes an array to BLAS as it is (`_bad_strides`). The functions of BLAS
/// could take negative strides, too, but they round differently if the elements are not next
/// to each other, as they are in a copy.
fn suits_blas(array: &RawArray) -> bool {
    let size = array.itemsize() as isize;
    let is_usable = |(&stride, &len): (&isize, &isize)| {
        stride % size == 0 && (stride > 0 || stride == 0 && len <= 1)
    };
    array.data.addr().is_multiple_of(array.itemsize())
        && array.strides.iter().zip(&array.shape).all(is_usable)
}

/// The array itself if `is_usable` is set, and otherwise a copy.
///
/// # Safety
/// The array must be readable.
unsafe fn or_copy<'a>(
    array: &'a RawArray,
    is_usable: bool,
    order: Order,
    copy: &'a mut Option<Allocated>,
) -> Result<&'a RawArray> {
    if is_usable {
        return Ok(array);
    }
    // SAFETY: forwarded from the caller.
    Ok(copy
        .insert(unsafe { to_new(array, &array.dtype, order)? })
        .raw())
}

/// `cblas_matrixproduct`
///
/// # Safety
/// See [`dot_into`](super::dot_into). The arrays have elements of type `T`, and at most
/// two axes.
pub(super) unsafe fn product<T: Scalar>(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    let (mut copy_a, mut copy_b, mut copy_of_matrix) = (None, None, None);
    // SAFETY: forwarded from the caller.
    let (a, b) = unsafe {
        (
            or_copy(a, suits_blas(a), Order::Any, &mut copy_a)?,
            or_copy(b, suits_blas(b), Order::Any, &mut copy_b)?,
        )
    };
    let is_one_segment = |matrix: &RawArray| matrix.is_c_contiguous() || matrix.is_f_contiguous();
    let size = size_of::<T>() as isize;
    let count = out.size();
    let to = out.data;
    if count == 0 || a.size() == 0 || b.size() == 0 {
        // SAFETY: as above.
        unsafe { to.write_bytes(0, count * size as usize) };
        return Ok(());
    }

    let kinds = (Shape::of(a), Shape::of(b));
    // SAFETY: guaranteed by the caller: the arrays are readable, their shapes belong
    // together, and the elements of the output are distinct and not part of an operand.
    unsafe {
        match kinds {
            (Shape::Scalar, _) => multiply_by::<T>(b, a.data.cast::<T>().read(), out),
            (_, Shape::Scalar) => multiply_by::<T>(a, b.data.cast::<T>().read(), out),
            (Shape::Column | Shape::Row, Shape::Column) => {
                let (n, last) = (b.shape[0] as usize, a.ndim() - 1);
                let (sa, sb) = (a.strides[last] / size, b.strides[0] / size);
                let sum = vector_product::<T>(n, a.data.cast(), sa, b.data.cast(), sb, false);
                to.cast::<T>().write(sum);
            }
            (Shape::Matrix, Shape::Column) => {
                let a = or_copy(a, is_one_segment(a), Order::C, &mut copy_of_matrix)?;
                let &[m, n] = a.shape.first_chunk().expect("a matrix");
                let &[rs, cs] = a.strides.first_chunk().expect("a matrix");
                gemv::<T>(a.data, rs, cs, b.data, b.strides[0], to, size, m, n);
            }
            (Shape::Column | Shape::Row, Shape::Matrix) => {
                let b = or_copy(b, is_one_segment(b), Order::C, &mut copy_of_matrix)?;
                let &[n, p] = b.shape.first_chunk().expect("a matrix");
                let &[rs, cs] = b.strides.first_chunk().expect("a matrix");
                let step = *a.strides.last().expect("at least one axis");
                gemv::<T>(b.data, cs, rs, a.data, step, to, size, p, n);
            }
            // Two matrices, or a column times a row.
            _ => {
                let &[m, n] = a.shape.first_chunk().expect("a matrix");
                let &[_, p] = b.shape.first_chunk().expect("a matrix");
                let &[rs_a, cs_a] = a.strides.first_chunk().expect("a matrix");
                let &[rs_b, cs_b] = b.strides.first_chunk().expect("a matrix");
                let left = matrix_operand::<T>(a.data, rs_a, cs_a);
                if a.data == b.data && m == p && (rs_a, cs_a) == (cs_b, rs_b) {
                    // A matrix times its transpose, which is exactly symmetric.
                    gram::<T>(left, to, p * size, size, m, n);
                } else {
                    let right = matrix_operand::<T>(b.data, rs_b, cs_b);
                    gemm::<T>(left, right, to, p * size, size, m, n, p);
                }
            }
        }
    }
    Ok(())
}

/// Multiplies all elements of `array` by one number.
///
/// # Safety
/// As for [`product`]; `out` has as many elements as `array`.
unsafe fn multiply_by<T: Scalar>(array: &RawArray, factor: T, out: &RawArray) {
    let size = size_of::<T>();
    let count = out.size();
    let to = out.data.cast::<T>();
    if count == 1 {
        // SAFETY: guaranteed by the caller.
        return unsafe { to.write(factor * array.data.cast::<T>().read()) };
    }
    // Like the function of BLAS, this gives zeros if the factor is zero, whatever the
    // elements are.
    let strides = strides_for(&array.shape, size, Order::C);
    let elements = StridedLoop::new(
        &array.shape,
        [(out.data, &strides), (array.data, &array.strides)],
    );
    // SAFETY: guaranteed by the caller.
    unsafe {
        out.data.write_bytes(0, count * size);
        without_stray_flags::<T, _>(
            || {
                elements
                    .for_each(|[to, from], [step, stride], n| {
                        let (step, stride) = (step / size as isize, stride / size as isize);
                        blas::axpy::<T>(n, factor, from.cast(), stride, to.cast(), step, false);
                        Ok(())
                    })
                    .expect("cannot fail")
            },
            |_| {
                std::slice::from_raw_parts(to, count)
                    .iter()
                    .any(|value| value.has_nan())
            },
        )
    }
}
