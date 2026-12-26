//! Matrix products of `float32`, `float64`, `complex64` and `complex128` by means of BLAS
//! (`umath/matmul.c.src`).
//!
//! Which products go to BLAS and which are summed in the order of the elements is decided as in
//! NumPy, because the results differ in the last digits.

use std::mem::{MaybeUninit, align_of, size_of};

use rustynumpy_math::blas::{self, BlasScalar, Trans, Uplo};
use rustynumpy_math::fpe;

use super::sums::{self, Conjugate, Plain, Rule, Shape};
use crate::bail;
use crate::element::Element;
use crate::error::Result;
use crate::loops::kernel::select;
use crate::ufunc::LoopCtx;

/// A type with a BLAS and with sums in the order of the elements.
pub trait Number: Element + BlasScalar {}
impl<T: Element + BlasScalar> Number for T {}

/// Products with at most this many multiplications are left to the loops for other types: the
/// preparations of BLAS would take longer.
const fn small<T: BlasScalar>() -> usize {
    if T::IS_COMPLEX { 32 } else { 64 }
}

/// Was everything in `count` results of a loop for other types a finite number? Otherwise the parts
/// of a complex number tell where they come from: BLAS multiplies the sum by 1, which makes both NaN
/// if one is infinite.
///
/// # Safety
/// `o` must be valid for `count` matrices, `m` by `p`, at these steps.
unsafe fn is_final<T: Number>(
    o: *const u8,
    (count, step): (usize, isize),
    (m, o_m): (usize, isize),
    (p, o_p): (usize, isize),
) -> bool {
    !T::IS_COMPLEX
        || (0..count as isize).all(|i| {
            (0..m as isize).all(|j| {
                (0..p as isize)
                    .all(|k| unsafe { T::read(o.offset(i * step + j * o_m + k * o_p)) }.is_finite())
            })
        })
}

/// Can the `m` by `n` matrix be used as a contiguous matrix whose rows are at a distance
/// (`is_blasable2d`)?
#[inline(always)]
fn is_blasable(row: isize, column: isize, n: usize, size: isize) -> bool {
    column == size && row % size == 0 && row / size >= n as isize
}
/// [`is_blasable`] for a matrix or its transpose.
#[inline(always)]
fn is_blasable_either(rs: isize, cs: isize, m: usize, n: usize, size: isize) -> bool {
    is_blasable(rs, cs, n, size) || is_blasable(cs, rs, m, size)
}
/// Can BLAS read vectors with this step (`blas_stride`)?
#[inline(always)]
fn is_vector_step(step: isize, size: isize) -> bool {
    step > 0 && step % size == 0
}
#[inline(always)]
fn is_aligned<T>(p: *const u8) -> bool {
    (p as usize).is_multiple_of(align_of::<T>())
}

/// `sum(x * y)` as `TYPE_dot`, `TYPE_dotc` or `TYPE_vdot` compute it.
///
/// # Safety
/// Both operands must be valid for `n` elements at their steps.
#[inline(always)]
unsafe fn dot<T: Number, R: Rule<T>>(
    x: *const u8,
    sx: isize,
    y: *const u8,
    sy: isize,
    n: usize,
) -> T {
    let size = size_of::<T>() as isize;
    if is_vector_step(sx, size)
        && is_vector_step(sy, size)
        && is_aligned::<T>(x)
        && is_aligned::<T>(y)
    {
        let (x, y) = (x as *const T, y as *const T);
        // SAFETY: aligned, and the steps are multiples of the size. Adding zero, as NumPy does,
        // turns -0.0 into 0.0.
        unsafe { T::ZERO + blas::dot(n, x, sx / size, R::CONJUGATES, y, sy / size) }
    } else {
        unsafe { R::finish(sums::sum::<T, R>(x, sx, y, sy, n)) }
    }
}

/// Up to this size a whole symmetric product takes less time than one triangle of it.
const WHOLE_SYMMETRIC: usize = 128;

/// The matrix product, with everything in units of elements.
///
/// Symmetric if `b` is the transpose of `a`, as with `syrk`.
///
/// # Safety
/// The operands must be valid for `s`, whose steps are multiples of the size, and aligned. The
/// elements of `o` must be distinct and overlap neither `a` nor `b`.
unsafe fn product<T: Number>(a: *const T, b: *const T, o: *mut T, s: &Shape) {
    let size = size_of::<T>() as isize;
    let [a_m, a_n, b_n, b_p, o_m, o_p] =
        [s.a_m, s.a_n, s.b_n, s.b_p, s.o_m, s.o_p].map(|step| step / size);
    let (m, n, p) = (s.m, s.n, s.p);
    unsafe {
        let symmetric = a == b && m == p && a_m == b_p && a_n == b_n && m > 1;
        if symmetric && m > WHOLE_SYMMETRIC {
            blas::syrk(Uplo::Upper, Trans::No, m, n, T::ONE, a, a_m, a_n, T::ZERO, o, o_m, o_p);
        } else {
            let (one, zero) = (T::ONE, T::ZERO);
            blas::gemm(m, p, n, one, a, a_m, a_n, false, b, b_n, b_p, false, zero, o, o_m, o_p);
        }
        if symmetric {
            for i in 1..m as isize {
                for j in 0..i {
                    *o.offset(i * o_m + j * o_p) = *o.offset(j * o_m + i * o_p);
                }
            }
        }
    }
}

/// Contiguous copies of operands, and results that wait to be copied: kept for a whole stack.
struct Buffers<T> {
    a: Vec<T>,
    b: Vec<T>,
    o: Vec<T>,
}

impl<T> Buffers<T> {
    fn new() -> Self {
        Buffers { a: vec![], b: vec![], o: vec![] }
    }
}

/// Make room for an `m` by `n` matrix in an empty vector.
fn reserve<T>(buffer: &mut Vec<T>, m: usize, n: usize) -> Result<()> {
    buffer.clear();
    match buffer.try_reserve(m.saturating_mul(n)) {
        Ok(()) => Ok(()),
        Err(_) => bail!(Memory, "Out of memory in matmul"),
    }
}

/// Copy a matrix to `copy`, row by row.
///
/// # Safety
/// `a` must be valid for `m` by `n` elements at these steps.
unsafe fn copy_matrix<T: Number>(
    a: *const u8,
    (m, rs): (usize, isize),
    (n, cs): (usize, isize),
    copy: &mut Vec<T>,
) -> Result<()> {
    reserve(copy, m, n)?;
    for i in 0..m as isize {
        copy.extend((0..n as isize).map(|j| unsafe { T::read(a.offset(i * rs + j * cs)) }));
    }
    Ok(())
}

/// The product of two matrices without empty dimensions.
///
/// # Safety
/// The operands must be valid for `s`, and `o` must overlap neither `a` nor `b`.
unsafe fn matrix_matrix<T: Number>(
    a: *const u8,
    b: *const u8,
    o: *mut u8,
    s: &Shape,
    buffers: &mut Buffers<T>,
) -> Result<()> {
    let size = size_of::<T>() as isize;
    let usable = |p: *const u8, steps: [isize; 2]| {
        is_aligned::<T>(p) && steps.iter().all(|step| step % size == 0)
    };
    let mut s = *s;
    let (mut a, mut b) = (a as *const T, b as *const T);
    if !usable(a as *const u8, [s.a_m, s.a_n]) {
        unsafe { copy_matrix(a as *const u8, (s.m, s.a_m), (s.n, s.a_n), &mut buffers.a)? };
        (a, s.a_m, s.a_n) = (buffers.a.as_ptr(), size * s.n as isize, size);
    }
    if !usable(b as *const u8, [s.b_n, s.b_p]) {
        unsafe { copy_matrix(b as *const u8, (s.n, s.b_n), (s.p, s.b_p), &mut buffers.b)? };
        (b, s.b_n, s.b_p) = (buffers.b.as_ptr(), size * s.p as isize, size);
    }
    // A result with other steps can have elements that coincide.
    if is_blasable_either(s.o_m, s.o_p, s.m, s.p, size) && is_aligned::<T>(o) {
        unsafe { product(a, b, o as *mut T, &s) };
        return Ok(());
    }
    reserve(&mut buffers.o, s.m, s.p)?;
    buffers.o.resize(s.m * s.p, T::ZERO);
    let (o_m, o_p) = (s.o_m, s.o_p);
    (s.o_m, s.o_p) = (size * s.p as isize, size);
    unsafe { product(a, b, buffers.o.as_mut_ptr(), &s) };
    for (i, row) in buffers.o.chunks_exact(s.p).enumerate() {
        for (j, x) in row.iter().enumerate() {
            unsafe { T::write(o.offset(i as isize * o_m + j as isize * o_p), *x) };
        }
    }
    Ok(())
}

/// `y = a @ x`, or `conj(x) @ a.T` with `conj`, for an `m` by `n` matrix. `false` if the operands
/// do not suit BLAS; nothing has happened then.
///
/// # Safety
/// The operands must be valid for these dimensions and steps, and `y` must overlap no other.
#[inline(always)]
unsafe fn matrix_vector<T: Number>(
    (a, a_m, a_n): (*const u8, isize, isize),
    (x, x_n): (*const u8, isize),
    (y, y_m): (*mut u8, isize),
    (m, n): (usize, usize),
    conj: bool,
) -> bool {
    let size = size_of::<T>() as isize;
    let suits = is_blasable_either(a_m, a_n, m, n, size)
        && is_vector_step(x_n, size)
        // A result with step 0 has the value of its last element.
        && y_m != 0
        && y_m % size == 0
        && is_aligned::<T>(a)
        && is_aligned::<T>(x)
        && is_aligned::<T>(y);
    if suits {
        let (a, x, y) = (a as *const T, x as *const T, y as *mut T);
        let [a_m, a_n, x_n, y_m] = [a_m, a_n, x_n, y_m].map(|step| step / size);
        unsafe {
            blas::gemv_conj(false, m, n, T::ONE, a, a_m, a_n, conj, x, x_n, T::ZERO, y, y_m);
        }
    }
    suits
}

/// `(m,n),(n,p)->(m,p)`
pub unsafe fn matmul<T: Number>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    Plain: Rule<T>,
{
    let s = Shape::new(dims, steps);
    let (m, n, p) = (s.m, s.n, s.p);
    let empty = m == 0 || n == 0 || p == 0;
    // Products of numbers with a row or a column, and of a column with a row, are not worth BLAS.
    let vector = (m == 1 || p == 1) && n > 1;
    let matrices = m > 1 && n > 1 && p > 1;
    if matrices && s.o_m.unsigned_abs() < s.o_p.unsigned_abs() {
        // `o.T = b.T @ a.T`, as in NumPy. It matters if elements of the result coincide.
        // SAFETY: the operands are the same.
        return unsafe {
            matmul::<T>(
                ctx,
                &[args[1], args[0], args[2]],
                &[dims[0], p, n, m],
                &[steps[1], steps[0], steps[2], s.b_p, s.b_n, s.a_n, s.a_m, s.o_p, s.o_m],
            )
        };
    }
    if empty || m.saturating_mul(n).saturating_mul(p) <= small::<T>() {
        // SAFETY: the operands are the same.
        unsafe {
            select::<sums::MatMul<T, Plain>>()(ctx, args, dims, steps)?;
            if empty || is_final::<T>(args[2], (dims[0], steps[2]), (m, s.o_m), (p, s.o_p)) {
                return Ok(());
            }
        }
    }
    let mut buffers = Buffers::new();
    for i in 0..dims[0] as isize {
        // SAFETY: iteration `i` exists; the shape is that of the operands.
        unsafe {
            let [a, b, o] = sums::operands(args, steps, i);
            if matrices {
                matrix_matrix::<T>(a, b, o, &s, &mut buffers)?;
            } else if m == 1 && p == 1 {
                T::write(o, dot::<T, Plain>(a, s.a_n, b, s.b_n, n));
            } else if !(vector
                && if m == 1 {
                    matrix_vector::<T>((b, s.b_p, s.b_n), (a, s.a_n), (o, s.o_p), (p, n), false)
                } else {
                    matrix_vector::<T>((a, s.a_m, s.a_n), (b, s.b_n), (o, s.o_m), (m, n), false)
                })
            {
                sums::matrix_product::<T, Plain>(a, b, o, &s);
            }
        }
    }
    Ok(())
}

/// `(m,n),(n,p)->(m,p)` with BLAS whatever the steps are, as `dot` does it.
pub unsafe fn matrix<T: Number>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    Plain: Rule<T>,
{
    let s = Shape::new(dims, steps);
    debug_assert!(dims[0] == 1 && s.m > 0 && s.n > 0 && s.p > 0);
    let [a, b, o] = [args[0], args[1], args[2]];
    // SAFETY: the shape is that of the operands.
    unsafe {
        if s.m.saturating_mul(s.n).saturating_mul(s.p) <= small::<T>() {
            select::<sums::MatMul<T, Plain>>()(ctx, args, dims, steps)?;
            if is_final::<T>(o, (1, 0), (s.m, s.o_m), (s.p, s.o_p)) {
                return Ok(());
            }
        }
        matrix_matrix::<T>(a, b, o, &s, &mut Buffers::new())
    }
}

/// `(m,n),(n,p)->(m,p)` where every element is what [`dot`] gives.
pub unsafe fn dots<T: Number>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    Plain: Rule<T>,
{
    let s = Shape::new(dims, steps);
    let [a, b, o] = [args[0], args[1], args[2]];
    if !T::IS_COMPLEX {
        return unsafe { matrix::<T>(ctx, args, dims, steps) };
    }
    // The product of matrices is quicker, but spreads infinities and NaN differently.
    let before = fpe::take();
    // SAFETY: the operands are the same, and the elements of all of them exist.
    unsafe {
        matrix::<T>(ctx, args, dims, steps)?;
        if !is_final::<T>(o, (1, 0), (s.m, s.o_m), (s.p, s.o_p)) {
            fpe::clear();
            for i in 0..s.m as isize {
                for j in 0..s.p as isize {
                    let sum = dot::<T, Plain>(
                        a.offset(i * s.a_m),
                        s.a_n,
                        b.offset(j * s.b_p),
                        s.b_n,
                        s.n,
                    );
                    T::write(o.offset(i * s.o_m + j * s.o_p), sum);
                }
            }
        }
    }
    fpe::raise(before);
    Ok(())
}

/// The products of `y` with the parts of `x` that begin at successive elements, which are what
/// [`dot`] gives if they are infinite or NaN. See [`sums::Correlate`] for the operands.
pub unsafe fn correlate<T: Number>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    Plain: Rule<T>,
{
    // SAFETY: the operands are the same.
    unsafe { select::<sums::Correlate<T>>()(ctx, args, dims, steps)? };
    if T::IS_COMPLEX {
        for i in 0..dims[0] as isize {
            // SAFETY: result `i` and the elements it is made of exist.
            unsafe {
                let o = args[2].offset(i * steps[2]);
                if !T::read(o).is_finite() {
                    let x = args[0].offset(i * steps[0]);
                    T::write(o, dot::<T, Plain>(x, steps[3], args[1], steps[4], dims[1]));
                }
            }
        }
    }
    Ok(())
}

/// `(m,n),()->(m,n)`: a matrix times a number, which `dot` leaves to `axpy`. So the products with
/// zero are zero even for inf and NaN. The result is contiguous.
pub unsafe fn scale<T: Number>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n) = (dims[1], dims[2]);
    let [x, o] = [args[0], args[2]];
    // SAFETY: the operands have `m` by `n` elements and one.
    unsafe {
        let factor = T::read(args[1]);
        if m == 1 && n == 1 {
            T::write(o, factor * T::read(x));
            return Ok(());
        }
        let size = size_of::<T>() as isize;
        debug_assert!(is_aligned::<T>(x) && is_aligned::<T>(o));
        debug_assert!(steps[3] % size == 0 && steps[4] % size == 0);
        let (x, o) = (x as *const T, o as *mut T);
        let (x_m, x_n) = (steps[3] / size, steps[4] / size);
        std::slice::from_raw_parts_mut(o.cast::<MaybeUninit<T>>(), m * n)
            .fill(MaybeUninit::new(T::ZERO));
        // Long vectors first.
        if m > n {
            for j in 0..n as isize {
                blas::axpy(m, factor, x.offset(j * x_n), x_m, o.offset(j), n as isize);
            }
        } else {
            for i in 0..m as isize {
                blas::axpy(n, factor, x.offset(i * x_m), x_n, o.offset(i * n as isize), 1);
            }
        }
    }
    Ok(())
}

/// `(m,n),(n)->(m)`
pub unsafe fn matvec<T: Number>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    Plain: Rule<T>,
{
    let (m, n) = (dims[1], dims[2]);
    if m.saturating_mul(n) <= small::<T>() {
        // SAFETY: the operands are the same.
        unsafe {
            select::<sums::MatVec<T, Plain>>()(ctx, args, dims, steps)?;
            if is_final::<T>(args[2], (dims[0], steps[2]), (m, steps[6]), (1, 0)) {
                return Ok(());
            }
        }
    }
    let [a_m, a_n, x_n, o_m] = [steps[3], steps[4], steps[5], steps[6]];
    for i in 0..dims[0] as isize {
        // SAFETY: iteration `i` exists.
        unsafe {
            let [a, x, o] = sums::operands(args, steps, i);
            if m > 1
                && n > 1
                && matrix_vector::<T>((a, a_m, a_n), (x, x_n), (o, o_m), (m, n), false)
            {
                continue;
            }
            for j in 0..m as isize {
                let sum = dot::<T, Plain>(a.offset(j * a_m), a_n, x, x_n, n);
                T::write(o.offset(j * o_m), sum);
            }
        }
    }
    Ok(())
}

/// `(n),(n,m)->(m)`
pub unsafe fn vecmat<T: Number>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    Conjugate: Rule<T>,
{
    let (n, m) = (dims[1], dims[2]);
    if m.saturating_mul(n) <= small::<T>() {
        // SAFETY: the operands are the same.
        unsafe {
            select::<sums::VecMat<T, Conjugate>>()(ctx, args, dims, steps)?;
            if is_final::<T>(args[2], (dims[0], steps[2]), (m, steps[6]), (1, 0)) {
                return Ok(());
            }
        }
    }
    let [x_n, b_n, b_m, o_m] = [steps[3], steps[4], steps[5], steps[6]];
    for i in 0..dims[0] as isize {
        // SAFETY: iteration `i` exists.
        unsafe {
            let [x, b, o] = sums::operands(args, steps, i);
            if m > 1 && n > 1 && matrix_vector::<T>((b, b_m, b_n), (x, x_n), (o, o_m), (m, n), true)
            {
                continue;
            }
            for j in 0..m as isize {
                let sum = dot::<T, Conjugate>(x, x_n, b.offset(j * b_m), b_n, n);
                T::write(o.offset(j * o_m), sum);
            }
        }
    }
    Ok(())
}

/// `(n),(n)->()`
pub unsafe fn vecdot<T: Number, R: Rule<T>>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    // Here the result may take the place of an operand, so complex sums are not computed twice.
    if dims[0] > 1 && dims[1] <= if T::IS_COMPLEX { 0 } else { 8 } {
        return unsafe { select::<sums::VecDot<T, R>>()(ctx, args, dims, steps) };
    }
    for i in 0..dims[0] as isize {
        // SAFETY: iteration `i` exists.
        unsafe {
            let [x, y, o] = sums::operands(args, steps, i);
            if dims[1] <= 8 {
                let sum = R::finish(sums::sum::<T, R>(x, steps[3], y, steps[4], dims[1]));
                if sum.is_finite() {
                    T::write(o, sum);
                    continue;
                }
            }
            T::write(o, dot::<T, R>(x, steps[3], y, steps[4], dims[1]));
        }
    }
    Ok(())
}
