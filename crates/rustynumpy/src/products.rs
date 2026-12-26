//! Products of arrays: `np.dot`, `np.inner`, `np.vdot` and `np.correlate`
//! (`multiarraymodule.c`, `cblasfuncs.c`, `vdot.c`).
//!
//! The operands of all functions here are arrays of one dtype, aligned and in native byte
//! order. Functions whose name ends in `_into` write to an array of the caller, which has
//! the shape that belongs to the operation, is C-contiguous and overlaps none of them.

mod blas;
mod correlate;
#[cfg(test)]
mod tests;

pub use correlate::{Correlation, correlate, reverse};

use crate::alloc::Allocated;
use crate::dims::{Dims, MAXDIMS, shape_string};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::{Casting, Order};
use crate::loops;
use crate::math::{Complex, Float, c64, c128};
use crate::raw::{RawArray, StridedLoop};
use crate::refs;
use crate::transfer::check_scalar_cast;
use crate::ufunc::exec::{CallArgs, Input, prepare};
use crate::ufunc::{Kernel, LoopFn, registry};

/// The shape of `dot(a, b)` for arrays of these shapes.
///
/// The last axis of `a` goes with the last but one of `b`, or with its only one. If one of
/// the arrays has no axes, all elements of the other one are multiplied by its element.
pub fn dot_shape(a: &[isize], b: &[isize]) -> Result<Dims> {
    let Some((&terms, outer)) = a.split_last() else {
        return Ok(Dims::from_slice(b));
    };
    if b.is_empty() {
        return Ok(Dims::from_slice(a));
    }
    let axis = b.len().saturating_sub(2);
    if b[axis] != terms {
        return Err(not_aligned(a, a.len() - 1, b, axis));
    }
    let mut shape = Dims::from_slice(outer);
    shape.extend_from_slice(&b[..axis]);
    if b.len() > 1 {
        shape.push(b[axis + 1]);
    }
    if shape.len() > MAXDIMS {
        return Err(Error::value("dot: too many dimensions in result"));
    }
    Ok(shape)
}

/// `dot_alignment_error`
#[cold]
fn not_aligned(a: &[isize], i: usize, b: &[isize], j: usize) -> Error {
    Error::value(format!(
        "shapes {} and {} not aligned: {} (dim {i}) != {} (dim {j})",
        shape_string(a),
        shape_string(b),
        a[i],
        b[j]
    ))
}

/// Whether `dot(a, b)` is a call of the ufunc `multiply`. This is the case if one of the
/// arrays has no axes, unless BLAS knows the type. Then the dtype of the result, and
/// which types are allowed at all, are up to the ufunc.
pub fn is_multiplication(a: &RawArray, b: &RawArray) -> bool {
    (a.ndim() == 0 || b.ndim() == 0) && !uses_blas(a, b)
}

fn uses_blas(a: &RawArray, b: &RawArray) -> bool {
    use TypeNum::*;
    a.ndim() <= 2
        && b.ndim() <= 2
        && matches!(a.dtype.num(), Float | Double | CFloat | CDouble)
}

/// `dot(a, b)` as a new array.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn dot(a: &RawArray, b: &RawArray) -> Result<Allocated> {
    if is_multiplication(a, b) {
        let multiply = registry::get("multiply").expect("a built-in ufunc");
        let inputs = [Input::Array(a), Input::Array(b)];
        // SAFETY: forwarded from the caller.
        let outputs = unsafe { prepare(multiply, &CallArgs::new(&inputs))?.run()? };
        return Ok(outputs
            .into_iter()
            .next()
            .flatten()
            .expect("a new array, since none was given"));
    }
    let shape = dot_shape(&a.shape, &b.shape)?;
    let out = Allocated::zeros(&shape, a.dtype.clone(), Order::C)?;
    // SAFETY: as above, and the output is new.
    unsafe { dot_into(a, b, &out)? };
    Ok(out)
}

/// Writes `dot(a, b)` to `out`, which has the shape given by [`dot_shape`]. Not for the
/// arrays for which [`is_multiplication`] is true.
///
/// # Safety
/// The arrays must be valid for reading and writing respectively, and as described for
/// [this module](self). The elements of `out` are valid or zeroed.
pub unsafe fn dot_into(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    debug_assert!(!is_multiplication(a, b) && out.is_c_contiguous());
    errstate::checked("dot", true, || {
        // SAFETY: forwarded from the caller.
        unsafe {
            if !uses_blas(a, b) {
                return row_by_column(a, b, out);
            }
            match a.dtype.num() {
                TypeNum::Float => blas::product::<f32>(a, b, out),
                TypeNum::Double => blas::product::<f64>(a, b, out),
                TypeNum::CFloat => blas::product::<c64>(a, b, out),
                _ => blas::product::<c128>(a, b, out),
            }
        }
    })
}

/// The inner loop of `matmul` for a type, if it computes the same as [`loops::dot`]
/// for each element of the result. It is faster, because it goes through both matrices in
/// the order in which their elements are stored.
fn matrix_loop(num: TypeNum) -> Option<Kernel> {
    if num.is_object() {
        // It treats missing objects differently.
        return None;
    }
    let code = num.char() as char;
    match loops::get("matmul", &format!("{code}{code}->{code}")) {
        Some(LoopFn::Kernel(kernel)) => Some(kernel),
        _ => None,
    }
}

/// The product of arrays with any number of axes, which are stacks of matrices
/// (`PyArray_MatrixProduct2`).
///
/// # Safety
/// See [`dot_into`]. Both arrays have axes.
unsafe fn row_by_column(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    let num = out.dtype.num();
    if a.size() == 0 && b.size() == 0 && !num.is_object() {
        // Where NumPy fills the output with `False`, which not all types allow, before it
        // looks for a loop.
        check_scalar_cast(&DType::boolean(), &out.dtype, Casting::Safe)?;
    }
    let Some(dot) = loops::dot(num) else {
        return Err(Error::value("dot not available for this type"));
    };
    let size = out.itemsize() as isize;
    // Rows of `a`, and columns of `b`. A vector is a matrix with just one of them.
    let last = a.ndim() - 1;
    let (outer_a, m, row_step) = match last.checked_sub(1) {
        Some(axis) => (axis, a.shape[axis], a.strides[axis]),
        None => (0, 1, 0),
    };
    let axis = b.ndim().saturating_sub(2);
    let (p, column_step) = match b.ndim() {
        1 => (1, 0),
        _ => (b.shape[axis + 1], b.strides[axis + 1]),
    };
    let (terms, sa, sb) = (a.shape[last], a.strides[last], b.strides[axis]);
    if terms == 0 {
        // SAFETY: guaranteed by the caller. The output is contiguous.
        return unsafe {
            refs::clear(out);
            out.data.write_bytes(0, out.nbytes());
            refs::zero_fill(out)
        };
    }
    let matrices_b: isize = b.shape[..axis].iter().product();
    let row_size = matrices_b * p * size;
    let matrix_loop = match m * p {
        1 => None,
        _ => matrix_loop(num),
    };

    let mut rows = out.data;
    StridedLoop::new_c_order(&a.shape[..outer_a], [(a.data, &a.strides[..outer_a])]).for_each(
        |[a], [step], n| {
            for i in 0..n as isize {
                let a = a.wrapping_offset(i * step);
                let mut to = rows;
                StridedLoop::new_c_order(&b.shape[..axis], [(b.data, &b.strides[..axis])])
                    .for_each(|[b], [step], n| {
                        for j in 0..n as isize {
                            let b = b.wrapping_offset(j * step);
                            // SAFETY: forwarded from the caller. The pointers and steps are
                            // those of matrices that are part of the arrays.
                            unsafe {
                                if let Some(multiply) = matrix_loop {
                                    let steps = [0, 0, 0, row_step, sa, sb, column_step, row_size, size];
                                    multiply(&[a, b, to], &[1, m, terms, p], &steps);
                                } else {
                                    for (i, j) in (0..m).flat_map(|i| (0..p).map(move |j| (i, j))) {
                                        dot(
                                            a.wrapping_offset(i * row_step),
                                            sa,
                                            b.wrapping_offset(j * column_step),
                                            sb,
                                            to.wrapping_offset(i * row_size + j * size),
                                            terms as usize,
                                        )?;
                                    }
                                }
                            }
                            to = to.wrapping_offset(p * size);
                        }
                        Ok(())
                    })?;
                rows = rows.wrapping_offset(m * row_size);
            }
            Ok(())
        },
    )
}

/// The array with its last two axes exchanged. `inner(a, b)` is `dot(a, transposed(b))`,
/// if both have axes.
pub fn with_columns_as_rows(b: &RawArray) -> RawArray {
    let mut axes: smallvec::SmallVec<[usize; 4]> = (0..b.ndim()).collect();
    if let [.., last_but_one, last] = &mut axes[..] {
        std::mem::swap(last_but_one, last);
    }
    b.transpose(&axes)
}

/// `inner(a, b)` as a new array: the sums of products over the last axes of both
/// (`PyArray_InnerProduct`).
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn inner(a: &RawArray, b: &RawArray) -> Result<Allocated> {
    // SAFETY: forwarded from the caller.
    unsafe {
        if a.ndim() == 0 {
            return dot(a, b);
        }
        dot(a, &with_columns_as_rows(b))
    }
}

/// `vdot(a, b)` for vectors as a new array without axes: the inner product of the
/// conjugate of `a` with `b`.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn vdot(a: &RawArray, b: &RawArray) -> Result<Allocated> {
    let out = Allocated::zeros(&[], a.dtype.clone(), Order::C)?;
    // SAFETY: forwarded from the caller, and the output is new.
    unsafe { vdot_into(a, b, &out)? };
    Ok(out)
}

/// Writes `vdot(a, b)` of two vectors to the first element of `out` (`array_vdot`).
///
/// # Safety
/// See [`dot_into`].
pub unsafe fn vdot_into(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    if a.shape != b.shape {
        return Err(Error::value("vectors have different lengths"));
    }
    let (n, sa, sb) = (a.shape[0] as usize, a.strides[0], b.strides[0]);
    // BLAS takes only strides like these.
    let size = a.itemsize() as isize;
    let has_blas_strides = [sa, sb].iter().all(|step| *step > 0 && step % size == 0);
    // SAFETY: forwarded from the caller.
    unsafe {
        match a.dtype.num() {
            TypeNum::CFloat if !has_blas_strides => {
                conjugate_products::<f32>(a.data, sa, b.data, sb, out.data, n)
            }
            TypeNum::CDouble | TypeNum::CLongDouble if !has_blas_strides => {
                conjugate_products::<f64>(a.data, sa, b.data, sb, out.data, n)
            }
            // Unlike the loops of ufuncs, this one does not start with zero.
            TypeNum::Object if n == 0 => refs::clear(out),
            num => {
                let Some(dot) = loops::dotc(num) else {
                    return Err(Error::value("function not available for this data type"));
                };
                return dot(a.data, sa, b.data, sb, out.data, n);
            }
        }
    }
    Ok(())
}

/// `@TYPE@_vdot` without BLAS
///
/// # Safety
/// See [`DotFn`](loops::DotFn).
unsafe fn conjugate_products<T: Float>(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) {
    let mut sum = Complex { re: T::ZERO, im: T::ZERO };
    for i in 0..n as isize {
        // SAFETY: guaranteed by the caller.
        let (a, b) = unsafe {
            (
                a.offset(i * sa).cast::<Complex<T>>().read(),
                b.offset(i * sb).cast::<Complex<T>>().read(),
            )
        };
        sum.re = sum.re + (a.re * b.re + a.im * b.im);
        sum.im = sum.im + (a.re * b.im - a.im * b.re);
    }
    // SAFETY: as above.
    unsafe { out.cast::<Complex<T>>().write(sum) };
}
