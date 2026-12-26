//! `dot`, `inner` and `vdot` (`multiarray/multiarraymodule.c`, `multiarray/vdot.c`,
//! `common/cblasfuncs.c`), and in the submodules the products that build on them or on
//! `multiply`.

mod correlate;
mod tensor;

pub use correlate::{
    CorrelateMode, CorrelateOpts, convolve, convolve_with, correlate, correlate_unconjugated,
    correlate_with,
};
pub use tensor::{
    CrossOpts, OuterOpts, TensordotAxes, cross, cross_with, kron, outer, outer_with, tensordot,
};

use super::ufuncs::{DotLoops, dot_loops, run};
use crate::args::{Casting, Dims, MAXDIMS, Order, c_strides, fmt_shape};
use crate::array::overlap::arrays_overlap;
use crate::array::{NdArray, require_cast, require_common_cast, same_layout};
use crate::bail;
use crate::dtype::{DType, TypeNum, promote_types};
use crate::error::{ErrorKind, Result};
use crate::errstate;
use crate::operand::Operand;
use crate::ufuncs;

/// Options of [`dot_with`].
#[derive(Clone, Debug, Default)]
pub struct DotOpts {
    /// Array for the result. Unlike the `out` of ufuncs it must have exactly the dtype and shape
    /// that the result would have otherwise, and be aligned and C-contiguous.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Dot product: `np.dot(a, b)`.
///
/// The inner product of two vectors, the product of matrices or of a matrix and a vector, and in
/// general the sum of products over the last axis of `a` and the second to last (or only) axis of
/// `b`. If either has no dimensions this is `multiply`. Plain numbers count as arrays of
/// `int64`, `float64` or `complex128`.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_core::linear::products::dot;
/// let (a, b) = (array([[1i64, 2], [3, 4]])?, array([10i64, 1])?);
/// assert_eq!(dot(&a, &b)?.to_vec::<i64>()?, [12, 34]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn dot(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    dot_with(a, b, &DotOpts::default())
}

/// `np.dot(a, b, out)`
pub fn dot_with(a: impl Into<Operand>, b: impl Into<Operand>, opts: &DotOpts) -> Result<NdArray> {
    let (a, b, dtype) = common(&a.into(), &b.into())?;
    product(&a, &b, &dtype, opts.out.as_ref())
}

impl NdArray {
    /// `a.dot(b)`; see [`dot`].
    pub fn dot(&self, b: impl Into<Operand>) -> Result<NdArray> {
        dot(self, b)
    }
    /// `a.dot(b, out)`
    pub fn dot_with(&self, b: impl Into<Operand>, opts: &DotOpts) -> Result<NdArray> {
        dot_with(self, b, opts)
    }
}

/// Sum of products over the last axes of both arrays: `np.inner(a, b)`.
pub fn inner(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    let (a, mut b, dtype) = common(&a.into(), &b.into())?;
    if a.ndim() > 0 && b.ndim() > 1 {
        b = b.swapaxes(-1, -2)?;
    }
    product(&a, &b, &dtype, None)
}

/// Dot product of the elements of two arrays in C order, with the complex conjugate of the first:
/// `np.vdot(a, b)`. The result has no dimensions.
pub fn vdot(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    let (a, b, dtype) = common(&a.into(), &b.into())?;
    let a = a.reshape(-1)?;
    // NumPy asks for as many elements as `a` has, and the error message shows it.
    let b = b.reshape(a.size())?;
    // SAFETY: the loop writes the only element.
    let out = unsafe { NdArray::uninit((), &dtype, Order::C)? };
    let Some(loops) = dot_loops(&dtype) else {
        bail!(Value, "function not available for this data type");
    };
    let steps = [0, 0, 0, a.strides()[0], b.strides()[0]];
    let args = [a.data_ptr(), b.data_ptr(), out.data_ptr()];
    // SAFETY: aligned operands of the dtype of the loop with as many elements as said.
    unsafe { run(loops.vdot, &args, &[1, a.size()], &steps)? };
    Ok(out)
}

/// Both operands as aligned arrays of their common dtype, which is `object` if they have none.
fn common(a: &Operand, b: &Operand) -> Result<(NdArray, NdArray, DType)> {
    let (a, b) = (a.to_array()?, b.to_array()?);
    let dtype = common_dtype(&a, &b)?;
    Ok((behaved(&a, &dtype)?, behaved(&b, &dtype)?, dtype))
}

fn common_dtype(a: &NdArray, b: &NdArray) -> Result<DType> {
    operand_dtype(a.dtype(), b.dtype())
}

/// The dtype of the elements that a product of operands with these dtypes is computed with.
pub fn operand_dtype(a: &DType, b: &DType) -> Result<DType> {
    match promote_types(b, a) {
        Ok(dtype) => dtype.canonical(),
        Err(e) if matches!(e.kind(), ErrorKind::Type | ErrorKind::DTypePromotion) => {
            Ok(DType::OBJECT)
        }
        Err(e) => Err(e),
    }
}

/// `a`, or a copy if it is not aligned or has another dtype.
fn behaved(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    if same_layout(a.dtype(), dtype) && a.is_aligned() {
        return Ok(a.clone());
    }
    // Only dates that meet time spans are refused here.
    require_common_cast(a, dtype)?;
    a.converted(dtype, Order::K)
}

/// The dot product of two aligned arrays of the same dtype (`PyArray_MatrixProduct2`).
fn product(a: &NdArray, b: &NdArray, dtype: &DType, out: Option<&NdArray>) -> Result<NdArray> {
    let loops = dot_loops(dtype);
    if let Some(loops) = loops
        && loops.blas.is_some()
        && a.ndim() <= 2
        && b.ndim() <= 2
    {
        return blas_product(&loops, a, b, dtype, out);
    }
    if a.ndim() == 0 || b.ndim() == 0 {
        return match out {
            None => ufuncs::MULTIPLY.call([a.into(), b.into()]),
            Some(out) => {
                ufuncs::MULTIPLY.call_into([a.into(), b.into()], out)?;
                Ok(out.clone())
            }
        };
    }
    let shape = result_shape(a, b)?;
    if shape.len() > MAXDIMS {
        bail!(Value, "dot: too many dimensions in result");
    }
    let result = Target::new(a, b, &shape, dtype, out)?;
    if a.size() == 0 && b.size() == 0 {
        if loops.is_none() {
            // NumPy fills the result with `False` before it looks for the function.
            require_cast(&DType::BOOL, dtype, Casting::Safe, true)?;
        } else {
            result.buffer.fill(0i64)?;
        }
    }
    let Some(loops) = loops else { bail!(Value, "dot not available for this type") };
    if a.size() != 0 && b.size() != 0 {
        let run = || general_product(&loops, a, b, &shape, &result.buffer);
        errstate::checked("dot", run)?;
    }
    result.finish()
}

/// The dimensions that remain after summing over the last axis of `a` and the second to last or
/// only one of `b`.
fn result_shape(a: &NdArray, b: &NdArray) -> Result<Dims> {
    let (last, inner) = (a.ndim() - 1, b.ndim().saturating_sub(2));
    if a.shape()[last] != b.shape()[inner] {
        bail!(
            Value,
            "shapes {} and {} not aligned: {} (dim {last}) != {} (dim {inner})",
            fmt_shape(a.shape()),
            fmt_shape(b.shape()),
            a.shape()[last],
            b.shape()[inner]
        );
    }
    let mut shape = Dims::from_slice(&a.shape()[..last]);
    shape.extend_from_slice(&b.shape()[..inner]);
    shape.extend_from_slice(&b.shape()[inner + 1..]);
    Ok(shape)
}

/// Where a product goes (`new_array_for_sum`).
struct Target<'a> {
    /// Aligned, C-contiguous and without overlap with the operands. Not initialised, if it is new.
    buffer: NdArray,
    /// The array that must get the elements of the buffer in the end.
    out: Option<&'a NdArray>,
}

impl<'a> Target<'a> {
    fn new(
        a: &NdArray,
        b: &NdArray,
        shape: &Dims,
        dtype: &DType,
        out: Option<&'a NdArray>,
    ) -> Result<Target<'a>> {
        if let Some(out) = out {
            let suits = out.ndim() == shape.len()
                && same_layout(out.dtype(), dtype)
                && out.is_c_contiguous()
                && out.is_behaved()
                && out.is_writeable();
            if !suits {
                bail!(
                    Value,
                    "output array is not acceptable (must have the right datatype, number of \
                     dimensions, and be a C-Array)"
                );
            }
            if out.shape() != &shape[..] {
                bail!(Value, "output array has wrong dimensions");
            }
            if !arrays_overlap(out, a) && !arrays_overlap(out, b) {
                return Ok(Target { buffer: out.clone(), out: None });
            }
        }
        // SAFETY: the callers write all elements before `finish`.
        let buffer = unsafe { NdArray::uninit(shape.clone(), dtype, Order::C)? };
        Ok(Target { buffer, out })
    }

    /// The array with the result.
    fn finish(self) -> Result<NdArray> {
        match self.out {
            None => Ok(self.buffer),
            Some(out) => {
                out.assign(&self.buffer)?;
                Ok(out.clone())
            }
        }
    }
}

/// Products of the types that BLAS knows, with at most two dimensions (`cblas_matrixproduct`).
fn blas_product(
    loops: &DotLoops,
    a: &NdArray,
    b: &NdArray,
    dtype: &DType,
    out: Option<&NdArray>,
) -> Result<NdArray> {
    /// Does this operand act as a number? Then the elements of the result are products, not sums.
    fn is_number(a: &NdArray) -> bool {
        match *a.shape() {
            [] => true,
            [n] => n <= 1,
            [m, n] => m <= 1 && n == 1,
            _ => false,
        }
    }
    let (shape, empty) = match (a.ndim(), b.ndim()) {
        (0, _) => (Dims::from_slice(b.shape()), false),
        (_, 0) => (Dims::from_slice(a.shape()), false),
        (n, _) => (result_shape(a, b)?, a.shape()[n - 1] == 0),
    };
    let result = Target::new(a, b, &shape, dtype, out)?;
    let buffer = &result.buffer;
    if empty || buffer.size() == 0 {
        // SAFETY: the buffer is contiguous, and zero bytes are the number 0.
        unsafe { std::ptr::write_bytes(buffer.data_ptr(), 0, buffer.nbytes()) };
        return result.finish();
    }
    let blas = loops.blas.expect("only types with BLAS get here");
    let size = dtype.itemsize() as isize;
    errstate::checked("dot", || {
        if is_number(a) || is_number(b) {
            let (factor, x) = if is_number(a) { (a, b) } else { (b, a) };
            let x = with_whole_steps(x)?;
            let (m, x_m, n, x_n) = as_matrix(&x, false);
            let args = [x.data_ptr(), factor.data_ptr(), buffer.data_ptr()];
            // SAFETY: the result has as many elements as `x` and is contiguous.
            return unsafe { run(blas.scale, &args, &[1, m, n], &[0, 0, 0, x_m, x_n]) };
        }
        let (m, a_m, n, a_n) = as_matrix(a, false);
        let (_, b_n, p, b_p) = as_matrix(b, true);
        let args = [a.data_ptr(), b.data_ptr(), buffer.data_ptr()];
        // SAFETY: the shapes match, and the result has `m * p` elements without gaps.
        unsafe {
            if m == 1 && p == 1 {
                let (a, b) = (with_forward_steps(a)?, with_forward_steps(b)?);
                let ((_, _, _, a_n), (_, b_n, _, _)) = (as_matrix(&a, false), as_matrix(&b, true));
                let args = [a.data_ptr(), b.data_ptr(), buffer.data_ptr()];
                run(loops.dot, &args, &[1, n], &[0, 0, 0, a_n, b_n])
            } else {
                let steps = [0, 0, 0, a_m, a_n, b_n, b_p, p as isize * size, size];
                run(blas.matrix, &args, &[1, m, n, p], &steps)
            }
        }
    })?;
    result.finish()
}

/// Rows and columns of an array with at most two dimensions, each followed by its step. A vector
/// is a row, or a column if `column`.
fn as_matrix(a: &NdArray, column: bool) -> (usize, isize, usize, isize) {
    match (a.shape(), a.strides()) {
        (&[m, n], &[rs, cs]) => (m, rs, n, cs),
        (&[n], &[s]) if column => (n, s, 1, 0),
        (&[n], &[s]) => (1, 0, n, s),
        _ => (1, 0, 1, 0),
    }
}

/// `a`, or a copy if its steps are not multiples of the size of an element.
fn with_whole_steps(a: &NdArray) -> Result<NdArray> {
    let whole = a.strides().iter().all(|step| step % a.itemsize() as isize == 0);
    if whole { Ok(a.clone()) } else { a.copy_order(Order::C) }
}

/// `a`, or a copy if BLAS functions for vectors could not read it (`_bad_strides`).
fn with_forward_steps(a: &NdArray) -> Result<NdArray> {
    let size = a.itemsize() as isize;
    let steps = a.shape().iter().zip(a.strides());
    let forward = steps.into_iter().all(|(&n, &step)| n <= 1 || step > 0 && step % size == 0);
    if forward { Ok(a.clone()) } else { a.copy_order(Order::C) }
}

/// The product of two arrays, neither of which is empty, with any number of dimensions but 0.
fn general_product(
    loops: &DotLoops,
    a: &NdArray,
    b: &NdArray,
    shape: &Dims,
    out: &NdArray,
) -> Result<()> {
    let size = out.itemsize() as isize;
    let (last, inner) = (a.ndim() - 1, b.ndim().saturating_sub(2));
    let n = a.shape()[last];
    let (a_n, b_n) = (a.strides()[last], b.strides()[inner]);
    let (p, b_p) = match b.ndim() {
        1 => (1, 0),
        _ => (b.shape()[inner + 1], b.strides()[inner + 1]),
    };
    // The products are computed matrix by matrix. The rows of `a` are the outermost of the
    // remaining axes of the result, which matters to objects: their products must be computed
    // in the order of the result.
    let by_rows = a.ndim() == 1 || inner > 0 && out.dtype().num() == TypeNum::Object;
    let outer = if by_rows { last } else { last - 1 };
    let steps = c_strides(shape, size as usize);
    let (m, a_m, o_m) =
        if by_rows { (1, 0, 0) } else { (a.shape()[outer], a.strides()[outer], steps[outer]) };
    // BLAS functions for vectors do not walk backwards or across parts of elements.
    let forward = |step: isize| step > 0 && step % size == 0;
    let matrix = match loops.blas {
        Some(blas) if forward(a_n) && forward(b_n) => blas.dots,
        _ => loops.matrix,
    };

    let a_offsets = Offsets::new(&a.shape()[..outer], &[&a.strides()[..outer], &steps[..outer]]);
    let b_outer = &b.shape()[..inner];
    let b_offsets = Offsets::new(b_outer, &[&b.strides()[..inner], &steps[last..last + inner]]);
    let dims = [1, m, n, p];
    let steps = [0, 0, 0, a_m, a_n, b_n, b_p, o_m, size];
    for [a_start, o_start] in a_offsets {
        for [b_start, o_step] in b_offsets.clone() {
            // SAFETY: the offsets are those of elements, and the result has the shape of the
            // remaining axes of `a` followed by those of `b`.
            unsafe {
                let args = [
                    a.data_ptr().offset(a_start),
                    b.data_ptr().offset(b_start),
                    out.data_ptr().offset(o_start + o_step),
                ];
                run(matrix, &args, &dims, &steps)?;
            }
        }
    }
    Ok(())
}

/// Offsets in bytes of the elements of `N` arrays of the same shape, in C order.
#[derive(Clone)]
struct Offsets<'a, const N: usize> {
    shape: &'a [usize],
    strides: [&'a [isize]; N],
    index: Dims,
    next: Option<[isize; N]>,
}

impl<'a, const N: usize> Offsets<'a, N> {
    fn new(shape: &'a [usize], strides: &[&'a [isize]; N]) -> Self {
        let next = (!shape.contains(&0)).then_some([0; N]);
        Offsets { shape, strides: *strides, index: Dims::from_elem(0, shape.len()), next }
    }
}

impl<const N: usize> Iterator for Offsets<'_, N> {
    type Item = [isize; N];

    fn next(&mut self) -> Option<[isize; N]> {
        let current = self.next?;
        let mut next = current;
        self.next = None;
        for axis in (0..self.shape.len()).rev() {
            if self.index[axis] + 1 < self.shape[axis] {
                self.index[axis] += 1;
                for (offset, strides) in next.iter_mut().zip(&self.strides) {
                    *offset += strides[axis];
                }
                self.next = Some(next);
                break;
            }
            for (offset, strides) in next.iter_mut().zip(&self.strides) {
                *offset -= strides[axis] * self.index[axis] as isize;
            }
            self.index[axis] = 0;
        }
        Some(current)
    }
}
