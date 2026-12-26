//! Gufuncs for eigenvalues, singular values and least squares (`umath_linalg.cpp`: `eigh_lo`,
//! `eigh_up`, `eigvalsh_lo`, `eigvalsh_up`, `eig`, `eigvals`, `svd`, `svd_s`, `svd_f`, `lstsq`).

use std::sync::LazyLock;

use rustynumpy_core::ufunc::{LoopCtx, UFunc};
use rustynumpy_core::{Error, ErrorKind, Result, c64, c128};
use rustynumpy_math::blas::{Mat, Uplo};

use super::factor::{min_at, min_of_m_and_n};
use super::{LapackScalar, Matrix, each_matrix};
use crate::lapack::eig_general::{EigScalar, geev};
use crate::lapack::eig_symmetric::syevd_view;
use crate::lapack::svd::{Job, OUT_OF_MEMORY, Svd, gelsd, gesdd};

/// All ufuncs of this file.
pub static ALL: [&LazyLock<UFunc>; 10] =
    [&EIGH_LO, &EIGH_UP, &EIGVALSH_LO, &EIGVALSH_UP, &SVD, &SVD_S, &SVD_F, &EIG, &EIGVALS, &LSTSQ];

gufuncs! {
    /// Eigenvalues and eigenvectors of Hermitian matrices, from the lower triangles.
    EIGH_LO = "eigh_lo" "(m,m)->(m),(m,m)"
        ["f->ff": eigh::<f32, false>, "d->dd": eigh::<f64, false>,
         "F->fF": eigh::<c64, false>, "D->dD": eigh::<c128, false>];
    /// Eigenvalues and eigenvectors of Hermitian matrices, from the upper triangles.
    EIGH_UP = "eigh_up" "(m,m)->(m),(m,m)"
        ["f->ff": eigh::<f32, true>, "d->dd": eigh::<f64, true>,
         "F->fF": eigh::<c64, true>, "D->dD": eigh::<c128, true>];
    /// Eigenvalues of Hermitian matrices, from the lower triangles.
    EIGVALSH_LO = "eigvalsh_lo" "(m,m)->(m)"
        ["f->f": eigvalsh::<f32, false>, "d->d": eigvalsh::<f64, false>,
         "F->f": eigvalsh::<c64, false>, "D->d": eigvalsh::<c128, false>];
    /// Eigenvalues of Hermitian matrices, from the upper triangles.
    EIGVALSH_UP = "eigvalsh_up" "(m,m)->(m)"
        ["f->f": eigvalsh::<f32, true>, "d->d": eigvalsh::<f64, true>,
         "F->f": eigvalsh::<c64, true>, "D->d": eigvalsh::<c128, true>];
    /// Singular values.
    SVD = "svd" "(m,n)->(p)"
        ["f->f": svd_values::<f32>, "d->d": svd_values::<f64>,
         "F->f": svd_values::<c64>, "D->d": svd_values::<c128>]
        .with_core_dims(min_of_m_and_n);
    /// Singular values and as many singular vectors.
    SVD_S = "svd_s" "(m,n)->(m,p),(p),(p,n)"
        ["f->fff": svd_reduced::<f32>, "d->ddd": svd_reduced::<f64>,
         "F->FfF": svd_reduced::<c64>, "D->DdD": svd_reduced::<c128>]
        .with_core_dims(min_of_m_and_n);
    /// Singular values and all singular vectors.
    SVD_F = "svd_f" "(m,n)->(m,m),(p),(n,n)"
        ["f->fff": svd_full::<f32>, "d->ddd": svd_full::<f64>,
         "F->FfF": svd_full::<c64>, "D->DdD": svd_full::<c128>]
        .with_core_dims(min_of_m_and_n);
    /// Eigenvalues and right eigenvectors, which are always complex.
    EIG = "eig" "(m,m)->(m),(m,m)"
        ["f->FF": eig::<f32>, "d->DD": eig::<f64>, "D->DD": eig::<c128>];
    /// Eigenvalues, which are always complex.
    EIGVALS = "eigvals" "(m,m)->(m)"
        ["f->F": eigvals::<f32>, "d->D": eigvals::<f64>, "D->D": eigvals::<c128>];
    /// Least squares: solutions, sums of squared residuals, rank and singular values. The sums
    /// are NaN if there are fewer equations than unknowns or the rank is not full.
    LSTSQ = "lstsq" "(m,n),(m,nrhs),()->(n,nrhs),(nrhs),(),(p)"
        ["fff->ffif": lstsq::<f32>, "ddd->ddid": lstsq::<f64>,
         "FFf->Ffif": lstsq::<c64>, "DDd->Ddid": lstsq::<c128>]
        .with_core_dims(|ufunc, dims| min_at(ufunc, dims, 3));
}

fn out_of_memory() -> Error {
    Error::new(ErrorKind::Memory, "")
}

/// Zeros for a matrix without gaps between the columns. A repeated operand can be larger than all
/// memory, so that this can fail.
fn zeros<T: LapackScalar>(rows: usize, cols: usize) -> Result<Vec<T>> {
    let mut memory = Vec::new();
    let size = rows.checked_mul(cols).ok_or_else(out_of_memory)?;
    memory.try_reserve_exact(size).map_err(|_| out_of_memory())?;
    memory.resize(size, T::ZERO);
    Ok(memory)
}

/// The matrix with `rows` rows in `a`, stored by columns without gaps.
fn view<T: LapackScalar>(a: &mut [T], rows: usize, cols: usize) -> Mat<T> {
    Mat::from_slice(a, rows, cols, rows.max(1))
}

/// Copy a vector to an operand.
unsafe fn store_vector<T: LapackScalar>(x: &mut [T], layout: Matrix, to: *mut u8) {
    let n = x.len();
    layout.store(view(x, n, 1), to);
}

/// Eigenvalues, and eigenvectors if there is a third operand (`eigh_wrapper`).
unsafe fn hermitian<T: LapackScalar, const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    uplo: Uplo,
) -> Result<()>
where
    T::Real: LapackScalar,
{
    let m = dims[1];
    let want_vectors = N == 3;
    let operand = Matrix::new(m, m, &steps[N..]);
    let values = Matrix::vector(m, steps[N + 2]);
    let vectors = want_vectors.then(|| Matrix::new(m, m, &steps[N + 3..]));
    let mut a = zeros::<T>(m, m)?;
    let a = view(&mut a, m, m);
    let mut w = zeros::<T::Real>(m, 1)?;
    each_matrix(args, dims[0], steps, |at: [*mut u8; N]| {
        operand.load(at[0], a);
        let ok = syevd_view(a, uplo, want_vectors, &mut w) == 0;
        if ok {
            store_vector(&mut w, values, at[1]);
        } else {
            values.fill_nan::<T::Real>(at[1]);
        }
        match vectors {
            Some(vectors) if ok => vectors.store(a, at[2]),
            Some(vectors) => vectors.fill_nan::<T>(at[2]),
            None => {}
        }
        ok
    });
    Ok(())
}

fn triangle(upper: bool) -> Uplo {
    if upper { Uplo::Upper } else { Uplo::Lower }
}

unsafe fn eigh<T: LapackScalar, const UPPER: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Real: LapackScalar,
{
    hermitian::<T, 3>(args, dims, steps, triangle(UPPER))
}

unsafe fn eigvalsh<T: LapackScalar, const UPPER: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Real: LapackScalar,
{
    hermitian::<T, 2>(args, dims, steps, triangle(UPPER))
}

/// Eigenvalues, and eigenvectors if there is a third operand (`eig_wrapper`).
unsafe fn general<T: LapackScalar + EigScalar, const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Complex: LapackScalar,
{
    let m = dims[1];
    let want_vectors = N == 3;
    let operand = Matrix::new(m, m, &steps[N..]);
    let values = Matrix::vector(m, steps[N + 2]);
    let vectors = want_vectors.then(|| Matrix::new(m, m, &steps[N + 3..]));
    let mut a = zeros::<T>(m, m)?;
    each_matrix(args, dims[0], steps, |at: [*mut u8; N]| {
        operand.load(at[0], view(&mut a, m, m));
        let result = geev(m, &mut a, false, want_vectors);
        match (&result, vectors) {
            (Ok(result), Some(vectors)) => {
                vectors.store(view(&mut result.right_vectors(), m, m), at[2]);
            }
            (Err(_), Some(vectors)) => vectors.fill_nan::<T::Complex>(at[2]),
            (_, None) => {}
        }
        match result {
            Ok(mut result) => store_vector(&mut result.w, values, at[1]),
            Err(_) => {
                values.fill_nan::<T::Complex>(at[1]);
                return false;
            }
        }
        true
    });
    Ok(())
}

unsafe fn eig<T: LapackScalar + EigScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Complex: LapackScalar,
{
    general::<T, 3>(args, dims, steps)
}

unsafe fn eigvals<T: LapackScalar + EigScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Complex: LapackScalar,
{
    general::<T, 2>(args, dims, steps)
}

/// Singular values, and the vectors if there are operands for them (`svd_wrapper`).
unsafe fn singular<T: LapackScalar, const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    job: Job,
) -> Result<()>
where
    T::Real: LapackScalar,
{
    let (m, n) = (dims[1], dims[2]);
    let k = m.min(n);
    let core = &steps[N..];
    let operand = Matrix::new(m, n, core);
    // Where the values are among the operands, and the layouts of the vectors.
    let (s, vectors) = match job {
        Job::Values => (1, None),
        _ => {
            let (cols, rows) = if job == Job::Full { (m, n) } else { (k, k) };
            (2, Some((Matrix::new(m, cols, &core[2..]), Matrix::new(rows, n, &core[5..]))))
        }
    };
    let values = Matrix::vector(k, core[if s == 1 { 2 } else { 4 }]);
    let mut a = zeros::<T>(m, n)?;
    let mut no_memory = false;
    each_matrix(args, dims[0], steps, |at: [*mut u8; N]| {
        operand.load(at[0], view(&mut a, m, n));
        match gesdd(m, n, &mut a, job) {
            Ok(Svd { s: mut found, mut u, mut vt }) => {
                store_vector(&mut found, values, at[s]);
                if let Some((left, right)) = vectors {
                    left.store(view(&mut u, m, left.cols), at[1]);
                    right.store(view(&mut vt, right.rows, n), at[3]);
                }
                true
            }
            Err(info) => {
                no_memory |= info == OUT_OF_MEMORY;
                values.fill_nan::<T::Real>(at[s]);
                if let Some((left, right)) = vectors {
                    left.fill_nan::<T>(at[1]);
                    right.fill_nan::<T>(at[3]);
                }
                false
            }
        }
    });
    if no_memory { Err(out_of_memory()) } else { Ok(()) }
}

unsafe fn svd_values<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Real: LapackScalar,
{
    singular::<T, 2>(args, dims, steps, Job::Values)
}

unsafe fn svd_reduced<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Real: LapackScalar,
{
    singular::<T, 4>(args, dims, steps, Job::Reduced)
}

unsafe fn svd_full<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Real: LapackScalar,
{
    singular::<T, 4>(args, dims, steps, Job::Full)
}

unsafe fn lstsq<T: LapackScalar>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    T::Real: LapackScalar,
{
    let (m, n, nrhs) = (dims[1], dims[2], dims[3]);
    let rows = m.max(n);
    let core = &steps[7..];
    let (matrix, given) = (Matrix::new(m, n, core), Matrix::new(m, nrhs, &core[2..]));
    let solutions = Matrix::new(n, nrhs, &core[4..]);
    let (sums, values) = (Matrix::vector(nrhs, core[6]), Matrix::vector(m.min(n), core[7]));
    let mut a = zeros::<T>(m, n)?;
    let mut b = zeros::<T>(rows, nrhs)?;
    each_matrix(args, dims[0], steps, |[from_a, from_b, rcond, x, residuals, rank, s]| {
        matrix.load(from_a, view(&mut a, m, n));
        given.load(from_b, view(&mut b, rows, nrhs));
        let rcond = rcond.cast::<T::Real>().read_unaligned();
        // LAPACK does without right-hand sides only if it need not look for singular values.
        let rejected = nrhs == 0 && a.iter().any(|x| *x != T::ZERO);
        let found = if rejected { Err(-4) } else { gelsd(m, n, nrhs, &mut a, &mut b, rcond) };
        let Ok((mut found, found_rank)) = found else {
            solutions.fill_nan::<T>(x);
            sums.fill_nan::<T::Real>(residuals);
            rank.cast::<i32>().write_unaligned(-1);
            values.fill_nan::<T::Real>(s);
            return false;
        };
        solutions.store(view(&mut b, rows, nrhs), x);
        rank.cast::<i32>().write_unaligned(found_rank as i32);
        store_vector(&mut found, values, s);
        if m >= n && found_rank == n {
            for (j, column) in (0..nrhs).map(|j| (j, &b[j * rows..(j + 1) * rows])) {
                let sum = squares(&column[n..]);
                let to = residuals.wrapping_offset(j as isize * sums.row_step);
                to.cast::<T::Real>().write_unaligned(sum);
            }
        } else {
            sums.fill_nan::<T::Real>(residuals);
        }
        true
    });
    Ok(())
}

/// The square of the Euclidean norm (`abs2`).
fn squares<T: LapackScalar>(x: &[T]) -> T::Real {
    let mut sum = <T::Real as rustynumpy_math::blas::BlasScalar>::ZERO;
    for x in x {
        sum += if T::IS_COMPLEX {
            x.real() * x.real() + x.imag() * x.imag()
        } else {
            x.real() * x.real()
        };
    }
    sum
}
