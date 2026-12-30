//! Loops of the generalised ufuncs `matmul`, `matvec`, `vecmat` and `vecdot`.
//!
//! Ported from `matmul.c.src`. The products of `float32`, `float64`, `complex64` and
//! `complex128` go to the BLAS functions of [`crate::linalg_kernels`] under the same
//! conditions as in NumPy, and otherwise, like those of all other types, to [`generic`].

#[cfg(any(test, all(target_arch = "aarch64", target_os = "macos")))]
mod apple;
pub(super) mod generic;

use super::dot::{blas_dot, without_stray_flags};
use super::isa::{Adapter, Selected, avx512, avx512_adapted};
use super::object;
use crate::linalg_kernels::Scalar;
use crate::linalg_kernels::blas::{self, Op, Operand};
use crate::math::{c64, c128, f16};
use crate::ufunc::{Kernel, LoopFn};
use generic::{Bool, Matrix, Multiply, Term};

/// The loop of a ufunc whose operands are all of one type.
pub(super) fn get(ufunc: &str, code: u8) -> Option<Selected> {
    match code {
        b'?' => for_any::<Bool>(ufunc),
        b'b' | b'B' => for_any::<u8>(ufunc),
        b'h' | b'H' => for_any::<u16>(ufunc),
        b'i' | b'I' => for_any::<u32>(ufunc),
        b'l' | b'L' if size_of::<std::ffi::c_long>() == 4 => for_any::<u32>(ufunc),
        b'l' | b'L' | b'q' | b'Q' => for_any::<u64>(ufunc),
        b'e' => for_any::<f16>(ufunc),
        b'f' => for_blas::<f32>(ufunc).map(Selected::plain),
        b'g' if rnp_math::NATIVE_EXTENDED => for_any::<rnp_math::LongDouble>(ufunc),
        b'd' | b'g' => for_blas::<f64>(ufunc).map(Selected::plain),
        b'F' => for_blas::<c64>(ufunc).map(Selected::plain),
        b'G' if rnp_math::NATIVE_EXTENDED => match ufunc {
            "vecdot" => Some(Selected::plain(LoopFn::Kernel(extended_vector::<false>))),
            "vecmat" => Some(Selected::plain(LoopFn::Kernel(extended_vector::<true>))),
            _ => for_any::<rnp_math::CLongDouble>(ufunc),
        },
        b'D' | b'G' => for_blas::<c128>(ufunc).map(Selected::plain),
        b'O' => object::product(ufunc).map(Selected::plain),
        _ => None,
    }
}

/// Conjugate the vector on the left for both vecmat and vecdot. There
/// is no long double BLAS call, even when both strides are contiguous.
///
/// # Safety
/// The operands and dimensions must match the corresponding gufunc.
unsafe fn extended_vector<const MATRIX: bool>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (cols, col_stride, dst_stride) = if MATRIX {
        (dims[2], steps[5], steps[6])
    } else {
        (1, 0, 0)
    };
    for i in 0..dims[0] {
        for j in 0..cols {
            // SAFETY: the two vectors and one result are inside this
            // iteration of the outer loop, using the given core strides.
            unsafe {
                crate::products::conjugate_products::<rnp_math::LongDouble>(
                    args[0].offset(i * steps[0]),
                    steps[3],
                    args[1].offset(i * steps[1] + j * col_stride),
                    steps[4],
                    args[2].offset(i * steps[2] + j * dst_stride),
                    dims[1] as usize,
                );
            }
        }
    }
}

fn for_any<T: Term>(ufunc: &str) -> Option<Selected> {
    let multiply = Multiply::<T>::NEW;
    Some(match ufunc {
        "matmul" => avx512(multiply),
        "matvec" => avx512_adapted::<Matvec, _>(multiply),
        "vecmat" => avx512_adapted::<Vecmat, _>(multiply),
        "vecdot" => avx512_adapted::<Vecdot, _>(multiply),
        _ => return None,
    })
}

fn for_blas<T: Scalar + Term<Sum = T>>(ufunc: &str) -> Option<LoopFn> {
    Some(LoopFn::Kernel(match ufunc {
        "matmul" => matmul::<T>,
        "matvec" => matvec::<T>,
        "vecmat" if T::COMPLEX => vecmat::<T, true>,
        "vecmat" => vecmat::<T, false>,
        "vecdot" if T::COMPLEX => vecdot::<T, true>,
        "vecdot" => vecdot::<T, false>,
        _ => return None,
    }))
}

/// `(m,n),(n)->(m)` as a product with a matrix of one column.
struct Matvec;

impl Adapter for Matvec {
    #[inline(always)]
    unsafe fn adapt(args: &[*mut u8], dims: &[isize], steps: &[isize], run: Kernel) {
        let &[outer, m, n] = dims.first_chunk().expect("two core dimensions");
        let &[s0, s1, s2, is1_m, is1_n, is2_n, os_m] = steps.first_chunk().expect("four of them");
        // SAFETY: forwarded from the caller.
        unsafe {
            run(
                args,
                &[outer, m, n, 1],
                &[s0, s1, s2, is1_m, is1_n, is2_n, 0, os_m, 0],
            )
        }
    }
}

/// `(n),(n,m)->(m)` as a product with a matrix of one row.
struct Vecmat;

impl Adapter for Vecmat {
    #[inline(always)]
    unsafe fn adapt(args: &[*mut u8], dims: &[isize], steps: &[isize], run: Kernel) {
        let &[outer, n, m] = dims.first_chunk().expect("two core dimensions");
        let &[s0, s1, s2, is1_n, is2_n, is2_m, os_m] = steps.first_chunk().expect("four of them");
        // SAFETY: forwarded from the caller.
        unsafe {
            run(
                args,
                &[outer, 1, n, m],
                &[s0, s1, s2, 0, is1_n, is2_n, is2_m, 0, os_m],
            )
        }
    }
}

/// `(n),(n)->()` as a product of matrices with one row and one column.
struct Vecdot;

impl Adapter for Vecdot {
    #[inline(always)]
    unsafe fn adapt(args: &[*mut u8], dims: &[isize], steps: &[isize], run: Kernel) {
        let &[outer, n] = dims.first_chunk().expect("one core dimension");
        let &[s0, s1, s2, is1, is2] = steps.first_chunk().expect("two of them");
        // SAFETY: forwarded from the caller.
        unsafe { run(args, &[outer, 1, n, 1], &[s0, s1, s2, 0, is1, is2, 0, 0, 0]) }
    }
}

/// Whether BLAS can use a matrix with these distances in bytes between its rows and
/// between the `columns` elements of a row (`is_blasable2d`).
fn has_blas_rows(rs: isize, cs: isize, columns: isize, size: isize) -> bool {
    cs == size && rs % size == 0 && rs / size >= columns
}

/// Whether BLAS can use an `m` x `n` matrix as it is or transposed.
fn suits_blas(rs: isize, cs: isize, m: isize, n: isize, size: isize) -> bool {
    has_blas_rows(rs, cs, n, size) || has_blas_rows(cs, rs, m, size)
}

/// Whether the strides are such that BLAS can write a matrix without writing any element
/// twice. (NumPy does not check this for vectors. Its BLAS refuses to write them if the stride
/// is 0, so that the output stays as it is.)
fn is_writable(rs: isize, cs: isize, m: isize, n: isize, size: isize) -> bool {
    let (rows, columns) = ((rs.abs(), m), (cs.abs(), n));
    let (inner, outer) = if rows.0 < columns.0 {
        (rows, columns)
    } else {
        (columns, rows)
    };
    let moves = |(stride, len)| stride != 0 || len == 1;
    let apart = moves(inner) && moves(outer) && outer.0 >= inner.0.saturating_mul(inner.1);
    apart && rs % size == 0 && cs % size == 0
}

/// How NumPy computes a product for given dimensions and strides.
enum Method {
    /// Without BLAS.
    Generic,
    InnerProduct,
    VectorMatrix,
    MatrixVector,
    Matrices,
}

/// `@TYPE@_matmul`
///
/// # Safety
/// See [`Kernel`].
unsafe fn matmul<T: Scalar + Term<Sum = T>>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let size = size_of::<T>() as isize;
    let &[outer, m, n, p] = dims.first_chunk().expect("three core dimensions");
    let &[s0, s1, s2, is1_m, is1_n, is2_n, is2_p, os_m, os_p] =
        steps.first_chunk().expect("six of them");
    let suits_blas_1 = || suits_blas(is1_m, is1_n, m, n, size);
    let suits_blas_2 = || suits_blas(is2_n, is2_p, n, p, size);
    let method = if m == 0 || n == 0 || p == 0 {
        Method::Generic
    } else if m == 1 && p == 1 {
        Method::InnerProduct
    } else if !is_writable(os_m, os_p, m, p, size) || n == 1 && (m == 1 || p == 1) {
        Method::Generic
    } else if m == 1 && suits_blas_2() && has_blas_rows(is1_n, size, 1, size) {
        Method::VectorMatrix
    } else if p == 1 && suits_blas_1() && has_blas_rows(is2_n, size, 1, size) {
        Method::MatrixVector
    } else if m == 1 || n == 1 || p == 1 {
        Method::Generic
    } else if [is1_m, is1_n, is2_n, is2_p]
        .iter()
        .all(|stride| stride % size == 0)
    {
        // NumPy copies matrices with other strides than BLAS accepts. Ours takes any.
        Method::Matrices
    } else {
        Method::Generic
    };
    for i in 0..outer {
        let a = args[0].wrapping_offset(i * s0);
        let b = args[1].wrapping_offset(i * s1);
        let c = args[2].wrapping_offset(i * s2);
        // SAFETY: forwarded from the caller. The output does not overlap the inputs, and
        // its elements are distinct if BLAS is used.
        unsafe {
            match method {
                Method::Generic => generic::multiply::<T, 16>(
                    (m as usize, n as usize, p as usize),
                    Matrix::new(a, is1_m, is1_n),
                    Matrix::new(b, is2_n, is2_p),
                    Matrix::new(c, os_m, os_p),
                ),
                Method::InnerProduct => inner_product::<T, false>(a, is1_n, b, is2_n, c, n),
                Method::VectorMatrix => gemv::<T>(b, is2_p, is2_n, a, is1_n, c, os_p, p, n),
                Method::MatrixVector => gemv::<T>(a, is1_m, is1_n, b, is2_n, c, os_m, m, n),
                Method::Matrices => {
                    let (left, right) = (operand(a, is1_m, is1_n), operand(b, is2_n, is2_p));
                    if a == b && m == p && is1_m == is2_p && is1_n == is2_n {
                        // A matrix times its transpose, which is exactly symmetric.
                        gram::<T>(left, c, os_m, os_p, m, n);
                    } else {
                        gemm::<T>(left, right, c, os_m, os_p, m, n, p);
                    }
                }
            }
        }
    }
}

/// Whether a matrix with these strides in bytes has a NaN.
///
/// # Safety
/// Its elements must be valid for reads.
unsafe fn has_nan<T: Scalar>(c: *const u8, rs: isize, cs: isize, m: isize, n: isize) -> bool {
    (0..m).any(|i| {
        let row = c.wrapping_offset(i * rs);
        // SAFETY: guaranteed by the caller.
        (0..n).any(|j| unsafe { row.wrapping_offset(j * cs).cast::<T>().read() }.has_nan())
    })
}

/// A matrix whose strides in bytes are multiples of the size of an element.
pub(crate) fn operand<T>(ptr: *const u8, rs: isize, cs: isize) -> Operand<T> {
    let size = size_of::<T>() as isize;
    Operand::new(ptr.cast(), rs / size, cs / size)
}

/// `y = A * x` for an `m` x `n` matrix (`@name@_gemv`), for which [`suits_blas`] is true.
///
/// # Safety
/// See [`blas::gemv`]; the strides are in bytes and multiples of the size of an element.
pub(crate) unsafe fn gemv<T: Scalar>(
    a: *const u8,
    rs: isize,
    cs: isize,
    x: *const u8,
    sx: isize,
    y: *mut u8,
    sy: isize,
    m: isize,
    n: isize,
) {
    let size = size_of::<T>() as isize;
    debug_assert!(suits_blas(rs, cs, m, n, size));
    // Small products use the scalar reduction order of the Accelerate
    // kernel. Leave larger, blocked products to the vectorized engine.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    if !T::COMPLEX && size == 8 && m <= 64 && n <= 64 && sx > 0 && sy > 0 {
        // SAFETY: f64 is the only such Scalar. The strides are multiples
        // of the element size and the inputs contain m complete rows.
        unsafe {
            for i in 0..m {
                let row = a.offset(i * rs).cast();
                let value = super::dot::apple::row(n, row, cs / size, x.cast(), sx / size);
                y.offset(i * sy).cast::<f64>().write(value);
            }
        }
        return;
    }
    // For BLAS the columns of a matrix are contiguous. If it is the rows, they are the columns
    // of the transposed matrix.
    let (op, rows, columns, lda) = if has_blas_rows(rs, cs, n, size) {
        (Op::T, n as usize, m as usize, rs / size)
    } else {
        (Op::N, m as usize, n as usize, cs / size)
    };
    let (one, zero, incx, incy) = (T::one(), T::zero(), sx / size, sy / size);
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if !T::COMPLEX
        && size == 8
        && op == Op::N
        && incx > 0
        && incy > 0
        && m >= 2
        && (m < 4 || (n == 2 && incx == 1))
        && crate::math::simd::level() == crate::math::simd::Level::X86V4
    {
        // SAFETY: X86V4 includes AVX-512F and FMA. The only matching
        // Scalar is f64. Op::N has contiguous columns with spacing lda.
        unsafe {
            super::dot::skylakex::gemv(a.cast(), lda, x.cast(), incx, y.cast(), incy, m, n);
        }
        return;
    }
    // SAFETY: forwarded from the caller.
    unsafe {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        if T::COMPLEX
            && (2..=32).contains(&m)
            && (2..=32).contains(&n)
            && incx > 0
            && incy > 0
            && crate::cpu::apple::wheel_order()
        {
            return apple::product(
                operand::<T>(a, rs, cs),
                Operand::new(x.cast(), incx, 0),
                y.cast(),
                incy,
                0,
                m,
                n,
                1,
            );
        }
        without_stray_flags::<T, _>(
            || {
                blas::gemv(
                    op,
                    rows,
                    columns,
                    one,
                    a.cast(),
                    lda,
                    x.cast(),
                    incx,
                    zero,
                    y.cast(),
                    incy,
                )
            },
            |_| has_nan::<T>(y, 0, sy, 1, m),
        )
    }
}

/// `C = A * B` for an `m` x `n` matrix `A` and an `n` x `p` matrix `B`
/// (`@name@_matmul_matrixmatrix`).
///
/// # Safety
/// See [`blas::gemm`]; the strides are in bytes and multiples of the size of an element.
pub(crate) unsafe fn gemm<T: Scalar>(
    a: Operand<T>,
    b: Operand<T>,
    c: *mut u8,
    rs: isize,
    cs: isize,
    m: isize,
    n: isize,
    p: isize,
) {
    let size = size_of::<T>() as isize;
    let (one, zero, to, rsc, csc) = (T::one(), T::zero(), c.cast::<T>(), rs / size, cs / size);
    let (rows, columns, terms) = (m as usize, p as usize, n as usize);
    // SAFETY: forwarded from the caller.
    unsafe {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        if T::COMPLEX
            && !a.conj
            && !b.conj
            && [m, n, p].iter().all(|v| (2..=16).contains(v))
            && crate::cpu::apple::wheel_order()
        {
            return apple::product(a, b, to, rsc, csc, m, n, p);
        }
        without_stray_flags::<T, _>(
            || blas::gemm(rows, columns, terms, one, a, b, zero, to, rsc, csc),
            |_| has_nan::<T>(c, rs, cs, m, p),
        )
    }
}

/// `C = A * A^T` for an `m` x `n` matrix.
///
/// # Safety
/// See [`blas::gram`]; the strides are in bytes and multiples of the size of an element.
pub(crate) unsafe fn gram<T: Scalar>(
    a: Operand<T>,
    c: *mut u8,
    rs: isize,
    cs: isize,
    m: isize,
    n: isize,
) {
    let size = size_of::<T>() as isize;
    let (to, rsc, csc) = (c.cast::<T>(), rs / size, cs / size);
    // SAFETY: forwarded from the caller.
    unsafe {
        without_stray_flags::<T, _>(
            || blas::gram(m as usize, n as usize, a, to, rsc, csc),
            |_| has_nan::<T>(c, rs, cs, m, m),
        )
    }
}

/// Writes the product of a row and a column to `out`.
///
/// # Safety
/// See [`DotFn`](super::dot::DotFn).
unsafe fn inner_product<T: Scalar + Term<Sum = T>, const CONJUGATE: bool>(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: isize,
) {
    // SAFETY: forwarded from the caller.
    let result = unsafe { blas_dot::<T, CONJUGATE>(a, sa, b, sb, out, n as usize) };
    debug_assert!(result.is_ok());
}

/// `@TYPE@_matvec`
///
/// # Safety
/// See [`Kernel`].
unsafe fn matvec<T: Scalar + Term<Sum = T>>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let size = size_of::<T>() as isize;
    let &[outer, m, n] = dims.first_chunk().expect("two core dimensions");
    let &[s0, s1, s2, is1_m, is1_n, is2_n, os_m] = steps.first_chunk().expect("four of them");
    let use_blas = m > 1
        && n > 1
        && suits_blas(is1_m, is1_n, m, n, size)
        && has_blas_rows(is2_n, size, 1, size)
        && is_writable(os_m, 0, m, 1, size);
    for i in 0..outer {
        let a = args[0].wrapping_offset(i * s0);
        let b = args[1].wrapping_offset(i * s1);
        let c = args[2].wrapping_offset(i * s2);
        // SAFETY: forwarded from the caller.
        unsafe {
            if use_blas {
                gemv::<T>(a, is1_m, is1_n, b, is2_n, c, os_m, m, n);
                continue;
            }
            for j in 0..m {
                let (row, out) = (a.wrapping_offset(j * is1_m), c.wrapping_offset(j * os_m));
                inner_product::<T, false>(row, is1_n, b, is2_n, out, n);
            }
        }
    }
}

/// `@TYPE@_vecmat`, which conjugates the vector if it is complex.
///
/// # Safety
/// See [`Kernel`].
unsafe fn vecmat<T: Scalar + Term<Sum = T>, const CONJUGATE: bool>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    let size = size_of::<T>() as isize;
    let &[outer, n, m] = dims.first_chunk().expect("two core dimensions");
    let &[s0, s1, s2, is1_n, is2_n, is2_m, os_m] = steps.first_chunk().expect("four of them");
    let use_blas = m > 1
        && n > 1
        && suits_blas(is2_n, is2_m, n, m, size)
        && has_blas_rows(is1_n, size, 1, size)
        && is_writable(os_m, 0, m, 1, size);
    for i in 0..outer {
        let a = args[0].wrapping_offset(i * s0);
        let b = args[1].wrapping_offset(i * s1);
        let c = args[2].wrapping_offset(i * s2);
        // SAFETY: forwarded from the caller.
        unsafe {
            if use_blas && !CONJUGATE {
                gemv::<T>(b, is2_m, is2_n, a, is1_n, c, os_m, m, n);
                continue;
            }
            if use_blas {
                // The product with a vector cannot conjugate it, that with a matrix can.
                let row = Operand {
                    conj: true,
                    ..operand::<T>(a, 0, is1_n)
                };
                gemm::<T>(row, operand(b, is2_n, is2_m), c, 0, os_m, 1, n, m);
                continue;
            }
            for j in 0..m {
                let (column, out) = (b.wrapping_offset(j * is2_m), c.wrapping_offset(j * os_m));
                inner_product::<T, CONJUGATE>(a, is1_n, column, is2_n, out, n);
            }
        }
    }
}

/// `@TYPE@_vecdot`, which conjugates the first vector if it is complex.
///
/// # Safety
/// See [`Kernel`].
unsafe fn vecdot<T: Scalar + Term<Sum = T>, const CONJUGATE: bool>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    let &[outer, n] = dims.first_chunk().expect("one core dimension");
    let &[s0, s1, s2, is1, is2] = steps.first_chunk().expect("two of them");
    for i in 0..outer {
        let a = args[0].wrapping_offset(i * s0);
        let b = args[1].wrapping_offset(i * s1);
        let c = args[2].wrapping_offset(i * s2);
        // SAFETY: forwarded from the caller.
        unsafe { inner_product::<T, CONJUGATE>(a, is1, b, is2, c, n) };
    }
}
