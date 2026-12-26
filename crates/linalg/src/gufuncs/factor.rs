//! Gufuncs based on LU, Cholesky and QR factorisations (`umath_linalg.cpp`: `det`, `slogdet`,
//! `solve`, `solve1`, `inv`, `cholesky_lo`, `cholesky_up`, `qr_r_raw`, `qr_reduced`,
//! `qr_complete`).

use std::sync::LazyLock;

use rustynumpy_core::ufunc::{LoopCtx, UFunc};
use rustynumpy_core::{Result, bail, c64, c128};
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Uplo, Vector};
use rustynumpy_math::fpe::{self, FpFlags};

use super::{LapackScalar, Matrix, Work, build, each_matrix, set_identity};
use crate::lapack::factor::{gesv, getrf, potrf};
use crate::lapack::householder::{geqrf, orgqr};

/// All ufuncs of this file.
pub static ALL: [&LazyLock<UFunc>; 10] = [
    &SLOGDET,
    &DET,
    &SOLVE,
    &SOLVE1,
    &INV,
    &CHOLESKY_LO,
    &CHOLESKY_UP,
    &QR_R_RAW,
    &QR_REDUCED,
    &QR_COMPLETE,
];

/// Declare a ufunc whose kernel is generic over the type of the matrices.
macro_rules! gufuncs {
    ($($(#[$doc:meta])* $name:ident = $text:literal $signature:literal
       [$($types:literal: $kernel:expr),*] $(.$method:ident($arg:expr))*;)*) => {$(
        $(#[$doc])*
        pub static $name: LazyLock<UFunc> = LazyLock::new(|| {
            build($text, $signature, &[$(($types, $kernel)),*]) $(.$method($arg))*
        });
    )*};
}

gufuncs! {
    /// Sign and logarithm of the absolute value of determinants.
    SLOGDET = "slogdet" "(m,m)->(),()"
        ["f->ff": slogdet::<f32>, "d->dd": slogdet::<f64>,
         "F->Ff": slogdet::<c64>, "D->Dd": slogdet::<c128>];
    /// Determinants.
    DET = "det" "(m,m)->()"
        ["f->f": det::<f32>, "d->d": det::<f64>, "F->F": det::<c64>, "D->D": det::<c128>];
    /// Solve systems of linear equations with matrices as right-hand sides.
    SOLVE = "solve" "(m,m),(m,n)->(m,n)"
        ["ff->f": solve::<f32>, "dd->d": solve::<f64>,
         "FF->F": solve::<c64>, "DD->D": solve::<c128>];
    /// Solve systems of linear equations with vectors as right-hand sides.
    SOLVE1 = "solve1" "(m,m),(m)->(m)"
        ["ff->f": solve1::<f32>, "dd->d": solve1::<f64>,
         "FF->F": solve1::<c64>, "DD->D": solve1::<c128>];
    /// Inverse matrices.
    INV = "inv" "(m, m)->(m, m)"
        ["f->f": inv::<f32>, "d->d": inv::<f64>, "F->F": inv::<c64>, "D->D": inv::<c128>];
    /// Cholesky factors `L` with `A = L * L^H`, from the lower triangles.
    CHOLESKY_LO = "cholesky_lo" "(m,m)->(m,m)"
        ["f->f": cholesky::<f32, false>, "d->d": cholesky::<f64, false>,
         "F->F": cholesky::<c64, false>, "D->D": cholesky::<c128, false>];
    /// Cholesky factors `U` with `A = U^H * U`, from the upper triangles.
    CHOLESKY_UP = "cholesky_up" "(m,m)->(m,m)"
        ["f->f": cholesky::<f32, true>, "d->d": cholesky::<f64, true>,
         "F->F": cholesky::<c64, true>, "D->D": cholesky::<c128, true>];
    /// QR factorisation. It replaces the operand by `R` and the reflectors that make up `Q`, and
    /// returns their factors `tau`.
    ///
    /// Only an operand of the loop's own dtype is replaced, and none that is read-only: NumPy
    /// writes to those as well.
    QR_R_RAW = "qr_r_raw" "(m,n)->(p)"
        ["d->d": qr_r_raw::<f64>, "D->D": qr_r_raw::<c128>]
        .with_core_dims(min_of_m_and_n).with_overwritten_input(0);
    /// The first `k = min(m, n)` columns of `Q`, from the results of [`QR_R_RAW`].
    QR_REDUCED = "qr_reduced" "(m,n),(k)->(m,k)"
        ["dd->d": qr_reduced::<f64>, "DD->D": qr_reduced::<c128>]
        .with_core_dims(number_of_reflectors);
    /// All of `Q`, from the results of [`QR_R_RAW`].
    QR_COMPLETE = "qr_complete" "(m,n),(n)->(m,m)"
        ["dd->d": qr_complete::<f64>, "DD->D": qr_complete::<c128>];
}

/// `p`, the third core dimension, is `min(m, n)` (`mnp_min_process_core_dims`).
pub(super) fn min_of_m_and_n(ufunc: &UFunc, dims: &mut [Option<usize>]) -> Result<()> {
    min_at(ufunc, dims, 2)
}

/// The core dimension `p` is the smaller one of the first two
/// (`mnp_min_indexed_process_core_dims`).
pub(super) fn min_at(_: &UFunc, dims: &mut [Option<usize>], p: usize) -> Result<()> {
    let (m, n) = (dims[0].unwrap_or(0), dims[1].unwrap_or(0));
    let required = m.min(n);
    match dims[p] {
        Some(p) if p != required => bail!(
            Value,
            "core output dimension p must be min(m, n), where m and n are the core dimensions of \
             the inputs.  Got m={m} and n={n}, so p must be {required}, but got p={p}."
        ),
        _ => dims[p] = Some(required),
    }
    Ok(())
}

/// NumPy reads and writes outside of its memory if `k` is not `min(m, n)`.
fn number_of_reflectors(_: &UFunc, dims: &mut [Option<usize>]) -> Result<()> {
    let (m, n, k) = (dims[0].unwrap_or(0), dims[1].unwrap_or(0), dims[2].unwrap_or(0));
    if k != m.min(n) {
        bail!(
            Value,
            "core dimension k must be min(m, n), where m and n are the other core dimensions of \
             the inputs.  Got m={m} and n={n}, so k must be {}, but got k={k}.",
            m.min(n)
        );
    }
    Ok(())
}

/// Sign and logarithm of the determinant of `a`, which is overwritten
/// (`slogdet_single_element`).
unsafe fn sign_and_log<T: LapackScalar>(a: Mat<T>, pivots: &mut [usize]) -> (T, T::Real) {
    let any_nan = |a: Mat<T>| (0..a.cols()).any(|j| (0..a.rows()).any(|i| a.at(i, j).is_nan()));
    if getrf(a, pivots) != 0 {
        // The search for pivots compares the elements, which is an invalid operation in OpenBLAS.
        if any_nan(a) {
            fpe::raise(FpFlags::INVALID);
        }
        return (T::ZERO, -T::Real::INFINITY);
    }
    let exchanges = pivots.iter().enumerate().filter(|(i, p)| i != *p).count();
    let mut sign = if exchanges % 2 == 1 { -T::ONE } else { T::ONE };
    let mut log = T::Real::ZERO;
    for i in 0..a.cols() {
        let x = a.at(i, i);
        if x.is_nan() {
            fpe::raise(FpFlags::INVALID);
        }
        if T::IS_COMPLEX {
            let size = x.abs();
            let unit = T::from_parts(x.real() / size, x.imag() / size);
            sign = times(sign, unit);
            log += size.ln();
        } else {
            let mut size = x.real();
            if size < T::Real::ZERO {
                sign = -sign;
                size = -size;
            }
            log += size.ln();
        }
    }
    (sign, log)
}

/// The product of complex numbers from the definition, which NumPy uses here (`mult`).
fn times<T: BlasScalar>(a: T, b: T) -> T {
    T::from_parts(
        a.real() * b.real() - a.imag() * b.imag(),
        a.real() * b.imag() + a.imag() * b.real(),
    )
}

unsafe fn slogdet<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (n, m) = (dims[0], dims[1]);
    let mut work = Work::<T>::new([(m, m)])?;
    let [a] = work.split([(m, m)]);
    let mut pivots = vec![0; m];
    let operand = Matrix::new(m, m, &steps[3..]);
    for i in 0..n {
        let at = |k: usize| args[k].wrapping_offset(i as isize * steps[k]);
        operand.load(at(0), a);
        let (sign, log) = sign_and_log(a, &mut pivots);
        at(1).cast::<T>().write_unaligned(sign);
        at(2).cast::<T::Real>().write_unaligned(log);
    }
    Ok(())
}

unsafe fn det<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (n, m) = (dims[0], dims[1]);
    let mut work = Work::<T>::new([(m, m)])?;
    let [a] = work.split([(m, m)]);
    let mut pivots = vec![0; m];
    let operand = Matrix::new(m, m, &steps[2..]);
    for i in 0..n {
        let at = |k: usize| args[k].wrapping_offset(i as isize * steps[k]);
        operand.load(at(0), a);
        let (sign, log) = sign_and_log(a, &mut pivots);
        let size = log.exp();
        let det = if T::IS_COMPLEX {
            times(sign, T::from_parts(size, T::Real::ZERO))
        } else {
            sign * T::from_real(size)
        };
        at(1).cast::<T>().write_unaligned(det);
    }
    Ok(())
}

/// Solve systems whose right-hand sides and results have these layouts.
unsafe fn solve_all<T: LapackScalar>(
    args: &[*mut u8],
    n: usize,
    steps: &[isize],
    coefficients: Matrix,
    given: Matrix,
    result: Matrix,
) -> Result<()> {
    let sizes = [(given.rows, given.rows), (given.rows, given.cols)];
    let mut work = Work::<T>::new(sizes)?;
    let [a, b] = work.split(sizes);
    let mut pivots = vec![0; given.rows];
    each_matrix(args, n, steps, |[from_a, from_b, to]| {
        coefficients.load(from_a, a);
        given.load(from_b, b);
        finish_solve(a, b, &mut pivots, result, to)
    });
    Ok(())
}

/// Vectors up to this length are solved for by [`substitute`]: that takes less time than
/// the calls of BLAS.
const SHORT: usize = 8;

/// Solve `A * x = b` with the factorisation of [`getrf`]; `x` replaces `b` (`?getrs` for a single
/// contiguous vector).
unsafe fn substitute<T: BlasScalar>(lu: Mat<T>, pivots: &[usize], b: Vector<T>) {
    let n = lu.order();
    for (i, &p) in pivots.iter().enumerate() {
        let x = b.at(p);
        b.set(p, b.at(i));
        b.set(i, x);
    }
    for j in 0..n {
        let x = b.at(j);
        for i in j + 1..n {
            b.set(i, b.at(i) - lu.at(i, j) * x);
        }
    }
    for j in (0..n).rev() {
        let x = b.at(j).safe_div(lu.at(j, j));
        b.set(j, x);
        for i in 0..j {
            b.set(i, b.at(i) - lu.at(i, j) * x);
        }
    }
}

/// Solve one system and store the result.
unsafe fn finish_solve<T: LapackScalar>(
    a: Mat<T>,
    b: Mat<T>,
    pivots: &mut [usize],
    result: Matrix,
    to: *mut u8,
) -> bool {
    let ok = if b.cols() == 1 && b.rows() <= SHORT {
        let ok = getrf(a, pivots) == 0;
        if ok {
            substitute(a, pivots, b.col(0));
        }
        ok
    } else {
        gesv(a, pivots, b) == 0
    };
    if ok {
        result.store(b, to);
    } else {
        result.fill_nan::<T>(to);
    }
    ok
}

unsafe fn solve<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, k) = (dims[1], dims[2]);
    let a = Matrix::new(m, m, &steps[3..]);
    let (b, x) = (Matrix::new(m, k, &steps[5..]), Matrix::new(m, k, &steps[7..]));
    solve_all::<T>(args, dims[0], steps, a, b, x)
}

unsafe fn solve1<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let m = dims[1];
    let a = Matrix::new(m, m, &steps[3..]);
    let (b, x) = (Matrix::vector(m, steps[5]), Matrix::vector(m, steps[6]));
    solve_all::<T>(args, dims[0], steps, a, b, x)
}

unsafe fn inv<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let m = dims[1];
    let (operand, result) = (Matrix::new(m, m, &steps[2..]), Matrix::new(m, m, &steps[4..]));
    let sizes = [(m, m); 2];
    let mut work = Work::<T>::new(sizes)?;
    let [a, b] = work.split(sizes);
    let mut pivots = vec![0; m];
    each_matrix(args, dims[0], steps, |[from, to]| {
        operand.load(from, a);
        set_identity(b);
        finish_solve(a, b, &mut pivots, result, to)
    });
    Ok(())
}

unsafe fn cholesky<T: LapackScalar, const UPPER: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let m = dims[1];
    let (operand, result) = (Matrix::new(m, m, &steps[2..]), Matrix::new(m, m, &steps[4..]));
    let mut work = Work::<T>::new([(m, m)])?;
    let [a] = work.split([(m, m)]);
    each_matrix(args, dims[0], steps, |[from, to]| {
        operand.load(from, a);
        let ok = potrf(if UPPER { Uplo::Upper } else { Uplo::Lower }, a) == 0;
        if ok {
            for j in 0..m {
                let other = if UPPER { a.col(j).from(j + 1) } else { a.col(j).sub(0, j) };
                other.fill(T::ZERO);
            }
            result.store(a, to);
        } else {
            result.fill_nan::<T>(to);
        }
        ok
    });
    Ok(())
}

unsafe fn qr_r_raw<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n) = (dims[1], dims[2]);
    let k = m.min(n);
    let (operand, factors) = (Matrix::new(m, n, &steps[2..]), Matrix::vector(k, steps[4]));
    let mut work = Work::<T>::new([(m, n)])?;
    let [a] = work.split([(m, n)]);
    let mut tau = vec![T::ZERO; k];
    each_matrix(args, dims[0], steps, |[matrix, to]| {
        operand.load(matrix, a);
        geqrf(a, &mut tau);
        operand.store(a, matrix);
        factors.store(Mat::from_slice(&mut tau, k, 1, k.max(1)), to);
        true
    });
    Ok(())
}

/// The first `result.cols` columns of `Q`.
unsafe fn generate_q<T: LapackScalar>(
    args: &[*mut u8],
    n: usize,
    steps: &[isize],
    reflectors: Matrix,
    factors: Matrix,
    result: Matrix,
) -> Result<()> {
    let sizes = [(result.rows, result.cols)];
    let mut work = Work::<T>::new(sizes)?;
    let [q] = work.split(sizes);
    let mut tau = vec![T::ZERO; factors.rows];
    let reflectors = reflectors.first_cols(factors.rows);
    each_matrix(args, n, steps, |[a, from, to]| {
        reflectors.load(a, q);
        let k = factors.rows;
        factors.load(from, Mat::from_slice(&mut tau, k, 1, k.max(1)));
        orgqr(q, &tau);
        result.store(q, to);
        true
    });
    Ok(())
}

unsafe fn qr_reduced<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n, k) = (dims[1], dims[2], dims[3]);
    let (a, tau) = (Matrix::new(m, n, &steps[3..]), Matrix::vector(k, steps[5]));
    generate_q::<T>(args, dims[0], steps, a, tau, Matrix::new(m, k, &steps[6..]))
}

unsafe fn qr_complete<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n) = (dims[1], dims[2]);
    let (a, tau) = (Matrix::new(m, n, &steps[3..]), Matrix::vector(m.min(n), steps[5]));
    generate_q::<T>(args, dims[0], steps, a, tau, Matrix::new(m, m, &steps[6..]))
}
