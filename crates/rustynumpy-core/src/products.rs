//! Products of arrays: `np.dot`, `np.inner`, `np.vdot` and `np.correlate`
//! (`multiarraymodule.c`, `cblasfuncs.c`, `vdot.c`).
//!
//! [`dot`], [`dot_to`], [`inner`], [`vdot`] and [`correlate`] take any arrays, and convert them to
//! their common dtype. The operands of all other functions here must already be arrays of one dtype,
//! aligned and in native byte order. Functions whose name ends in `_into` write to an array of
//! the caller, which has the shape that belongs to the operation, is C-contiguous and overlaps
//! none of them.

mod blas;
mod correlate;
#[cfg(test)]
mod tests;

pub use correlate::{Correlation, correlate, reverse};

use crate::alloc::Allocated;
use crate::dims::{Dims, MAXDIMS, check_flat_ndim, shape_string};
use crate::dtype::{DType, TypeNum, promote_types};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::{Casting, CopyMode, Order};
use crate::loops;
use crate::math::{Complex, Float, c64, c128};
use crate::overlap::{Overlap, solve_may_share_memory};
use crate::raw::{RawArray, StridedLoop};
use crate::refs;
use crate::select::convert::{Converted, convert};
use crate::shape::reshape;
use crate::transfer::{assign_array, check_scalar_cast};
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

/// Whether BLAS has functions for a type.
fn is_blas_type(num: TypeNum) -> bool {
    use TypeNum::*;
    matches!(num, Float | Double | CFloat | CDouble)
}

/// Whether NumPy's matrix product selects the BLAS path. Besides the
/// kernel, this affects when its C API converts a 0-d array to a scalar.
pub fn uses_blas(a: &RawArray, b: &RawArray) -> bool {
    a.ndim() <= 2 && b.ndim() <= 2 && is_blas_type(a.dtype.num())
}

/// Whether `dot(a, b)` treats `b` as the first operand when it chooses the class of the
/// result. NumPy's code for BLAS swaps the operands if the first one is a single number.
pub fn swaps_operands(a: &RawArray, b: &RawArray) -> bool {
    uses_blas(a, b) && blas::is_single_number(a)
}

/// Both arrays in the form that the functions of this module need, C-contiguous if `contiguous`.
///
/// # Safety
/// The arrays must be readable.
unsafe fn operands<'a>(
    a: &'a RawArray,
    b: &'a RawArray,
    contiguous: bool,
) -> Result<(Converted<'a>, Converted<'a>)> {
    let dtype = promote_types(&a.dtype, &b.dtype)?.to_native();
    // SAFETY: forwarded from the caller.
    unsafe {
        let a = convert(a, &dtype, contiguous)?;
        Ok((a, convert(b, &dtype, contiguous)?))
    }
}

/// Whether two arrays have what the functions that write to one of the caller expect.
fn are_operands(a: &RawArray, b: &RawArray) -> bool {
    a.dtype.equiv(&b.dtype)
        && [a, b]
            .iter()
            .all(|x| x.is_aligned() && !x.dtype.is_swapped())
}

/// `dot(a, b)` as a new array.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn dot(a: &RawArray, b: &RawArray) -> Result<Allocated> {
    // SAFETY: forwarded from the caller.
    let (a, b) = unsafe { operands(a, b, false)? };
    let (a, b) = (&*a, &*b);
    if is_multiplication(a, b) {
        // SAFETY: forwarded from the caller.
        let product = unsafe { multiply(a, b, None)? };
        return Ok(product.expect("a new array, since none was given"));
    }
    let shape = dot_shape(&a.shape, &b.shape)?;
    let out = Allocated::zeros(&shape, a.dtype.clone(), Order::C)?;
    // SAFETY: as above, and the output is new.
    unsafe { dot_into(a, b, &out)? };
    Ok(out)
}

/// `np.multiply(a, b, out)`, which returns a new array if there is no output.
///
/// # Safety
/// See [`dot`] and [`dot_to`].
unsafe fn multiply(
    a: &RawArray,
    b: &RawArray,
    out: Option<&RawArray>,
) -> Result<Option<Allocated>> {
    let multiply = registry::get("multiply").expect("a built-in ufunc");
    let inputs = [Input::Array(a), Input::Array(b)];
    let args = CallArgs {
        outputs: &[out],
        ..CallArgs::new(&inputs)
    };
    // SAFETY: forwarded from the caller.
    let outputs = unsafe { prepare(multiply, &args)?.run()? };
    Ok(outputs.into_iter().next().flatten())
}

/// `dot(a, b, out)`: writes the product to an array that the caller has chosen, which may
/// overlap the operands. See [`check_output`] for what it has to look like.
///
/// # Safety
/// The arrays must be readable, and `out` writable, with valid or zeroed elements.
pub unsafe fn dot_to(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    // SAFETY: forwarded from the caller. The arrays for the result are as described for this
    // module.
    unsafe {
        let (a, b) = operands(a, b, false)?;
        let (a, b) = (&*a, &*b);
        if is_multiplication(a, b) {
            return multiply(a, b, Some(out)).map(drop);
        }
        let shape = dot_shape(&a.shape, &b.shape)?;
        if check_output(out, &shape, [a, b])? {
            return dot_into(a, b, out);
        }
        let result = Allocated::zeros(&shape, a.dtype.clone(), Order::C)?;
        dot_into(a, b, &result)?;
        assign_array(out, &result, None, Casting::Equiv)
    }
}

/// Checks an array that is given for the result of a product (`new_array_for_sum`): It must
/// have the dtype and the shape of the result, and be C-contiguous, aligned and writeable.
///
/// Tells whether it can be written to directly. If it overlaps one of the operands, the result
/// has to be computed somewhere else first.
pub fn check_output(out: &RawArray, shape: &[isize], operands: [&RawArray; 2]) -> Result<bool> {
    if out.ndim() != shape.len()
        || !out.dtype.equiv(&operands[0].dtype)
        || !out.is_c_contiguous()
        || !out.is_aligned()
        || !out.is_writeable()
    {
        return Err(Error::value(
            "output array is not acceptable (must have the right datatype, number of dimensions, \
             and be a C-Array)",
        ));
    }
    if out.shape[..] != *shape {
        return Err(Error::value("output array has wrong dimensions"));
    }
    Ok(operands
        .iter()
        .all(|operand| solve_may_share_memory(out, operand, 1) == Overlap::No))
}

/// Writes `dot(a, b)` to `out`, which has the shape given by [`dot_shape`]. Not for the
/// arrays for which [`is_multiplication`] is true.
///
/// # Safety
/// The arrays must be valid for reading and writing respectively, and as described for
/// [this module](self). The elements of `out` are valid or zeroed.
pub unsafe fn dot_into(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    debug_assert!(are_operands(a, b) && a.dtype.equiv(&out.dtype));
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
    if num.is_object() || num.is_user() || is_blas_type(num) {
        // Preserve object and user callbacks. BLAS adds terms in another order.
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
    let Some(dot) = crate::dtype::user::Product::for_type(num, false) else {
        return Err(Error::value("dot not available for this type"));
    };
    check_flat_ndim(a.ndim())?;
    check_flat_ndim(b.ndim())?;
    if out.size() == 0 {
        return Ok(());
    }
    let size = out.itemsize() as isize;
    // Rows of `a`, and columns of `b`. A vector is a matrix with just one of them.
    let last = a.ndim() - 1;
    let (outer_a, m, row_step) = match last.checked_sub(1) {
        // User code can observe each product. For these dtypes finish
        // every column of every right matrix before the next left row.
        Some(axis) if !num.is_object() && !num.is_user() => (axis, a.shape[axis], a.strides[axis]),
        _ => (last, 1, 0),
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

    // If products of objects fail, NumPy goes on, and raises the last exception.
    let mut outcome = Ok(());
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
                                    let steps =
                                        [0, 0, 0, row_step, sa, sb, column_step, row_size, size];
                                    multiply(&[a, b, to], &[1, m, terms, p], &steps);
                                } else {
                                    for (i, j) in (0..m).flat_map(|i| (0..p).map(move |j| (i, j))) {
                                        let result = dot.call(
                                            a.wrapping_offset(i * row_step),
                                            sa,
                                            b.wrapping_offset(j * column_step),
                                            sb,
                                            to.wrapping_offset(i * row_size + j * size),
                                            terms as usize,
                                        );
                                        if result.is_err() {
                                            outcome = result;
                                        }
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
    )?;
    outcome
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
        if a.ndim() == 0 || b.ndim() == 0 {
            return dot(a, b);
        }
        dot(a, &with_columns_as_rows(b))
    }
}

/// `vdot(a, b)` as a new array without axes: the inner product of the conjugate of `a` with
/// `b`, both flattened.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn vdot(a: &RawArray, b: &RawArray) -> Result<Allocated> {
    // SAFETY: forwarded from the caller, and the output is new.
    unsafe {
        let (a, b) = operands(a, b, false)?;
        let a = reshape(&a, &[-1], Order::C, CopyMode::IfNeeded)?;
        let b = reshape(&b, &a.shape, Order::C, CopyMode::IfNeeded)?;
        let out = Allocated::zeros(&[], a.dtype.clone(), Order::C)?;
        vdot_into(&a, &b, &out)?;
        Ok(out)
    }
}

/// Writes `vdot(a, b)` of two vectors to the first element of `out` (`array_vdot`). If the
/// arrays have more than one axis, only the first ones count.
///
/// # Safety
/// See [`dot_into`].
pub unsafe fn vdot_into(a: &RawArray, b: &RawArray, out: &RawArray) -> Result<()> {
    debug_assert!(are_operands(a, b) && a.dtype.equiv(&out.dtype));
    if a.shape[0] != b.shape[0] {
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
            TypeNum::CLongDouble if rnp_math::NATIVE_EXTENDED => {
                conjugate_products::<rnp_math::LongDouble>(a.data, sa, b.data, sb, out.data, n)
            }
            TypeNum::CDouble | TypeNum::CLongDouble if !has_blas_strides => {
                conjugate_products::<f64>(a.data, sa, b.data, sb, out.data, n)
            }
            // Unlike the loops of ufuncs, this one does not start with zero.
            TypeNum::Object if n == 0 => refs::clear(out),
            num => {
                let Some(dot) = crate::dtype::user::Product::for_type(num, true) else {
                    return Err(Error::value("function not available for this data type"));
                };
                return dot.call(a.data, sa, b.data, sb, out.data, n);
            }
        }
    }
    Ok(())
}

/// `@TYPE@_vdot` without BLAS
///
/// # Safety
/// See [`DotFn`](loops::DotFn).
pub(crate) unsafe fn conjugate_products<T: Float>(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) {
    let mut sum = Complex {
        re: T::ZERO,
        im: T::ZERO,
    };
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
