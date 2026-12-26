//! LAPACK's own calling convention, for the functions of `numpy.linalg.lapack_lite`
//! (`linalg/lapack_litemodule.c`, `linalg/lapack_lite/python_xerbla.c`; the checks of `?geqrf`,
//! `?orgqr` and `?gelsd` in `f2c_{d,z}_lapack.c`).
//!
//! Dimensions, leading dimensions and the length of the work space are numbers, `lwork = -1`
//! only asks for the best length, and wrong arguments are found by the routine and reported by
//! their position. The numbers left in `work[0]`, `iwork[0]` and `rwork[0]` are those of the
//! LAPACK in NumPy's OpenBLAS.

use rustynumpy_core::Element;
use rustynumpy_math::blas::{BlasScalar, Mat};

use super::householder;
use super::svd::{self, NOT_FINITE, OUT_OF_MEMORY};
use super::util::block;

/// Why a routine did nothing or did not finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// What LAPACK reports to `xerbla`: the position of a wrong argument, counted from 1.
    IllegalValue { routine: &'static str, parameter: i32 },
    /// An array is smaller than the other arguments say. LAPACK cannot notice that, and would
    /// use the memory behind it.
    TooSmall(&'static str),
    /// There is no memory for a copy of the matrix.
    OutOfMemory,
}

/// The elements of an array argument. They may be unaligned, and several arguments may be the
/// same memory.
#[derive(Clone, Copy, Debug)]
pub struct Memory<T> {
    name: &'static str,
    start: *mut T,
    len: usize,
}

impl<T: Element> Memory<T> {
    /// The argument `name`: `len` elements from `start` on.
    ///
    /// # Safety
    /// They can be read and written as long as this value is used.
    pub unsafe fn new(name: &'static str, start: *mut T, len: usize) -> Memory<T> {
        Memory { name, start, len }
    }

    fn require(&self, len: usize) -> Result<(), Failure> {
        if len <= self.len { Ok(()) } else { Err(Failure::TooSmall(self.name)) }
    }

    fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: the element is one of those of `new`.
        unsafe { T::read(self.start.wrapping_add(i).cast()) }
    }

    fn set(&self, i: usize, value: T) {
        assert!(i < self.len);
        // SAFETY: as in `get`.
        unsafe { T::write(self.start.wrapping_add(i).cast(), value) }
    }

    /// The first elements.
    fn load(&self, len: usize) -> Result<Vec<T>, Failure> {
        self.require(len)?;
        let mut copy = reserve(len)?;
        copy.extend((0..len).map(|i| self.get(i)));
        Ok(copy)
    }

    fn store(&self, values: &[T]) {
        values.iter().enumerate().for_each(|(i, &value)| self.set(i, value));
    }

    /// Fail unless a matrix with these dimensions fits.
    fn require_matrix(&self, rows: usize, cols: usize, ld: usize) -> Result<(), Failure> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let size = (cols - 1).checked_mul(ld).and_then(|size| size.checked_add(rows));
        self.require(size.ok_or(Failure::TooSmall(self.name))?)
    }

    /// The first `filled` rows of a matrix with `rows` rows. The others are zero.
    fn load_matrix(
        &self,
        (filled, rows, cols, ld): (usize, usize, usize, usize),
    ) -> Result<Vec<T>, Failure>
    where
        T: BlasScalar,
    {
        self.require_matrix(filled, cols, ld)?;
        let mut copy = reserve(rows.checked_mul(cols).ok_or(Failure::OutOfMemory)?)?;
        for j in 0..cols {
            copy.extend((0..filled).map(|i| self.get(j * ld + i)));
            copy.resize((j + 1) * rows, T::ZERO);
        }
        Ok(copy)
    }

    fn store_matrix(&self, rows: usize, ld: usize, values: &[T]) {
        for (j, column) in values.chunks_exact(rows.max(1)).enumerate() {
            column.iter().enumerate().for_each(|(i, &value)| self.set(j * ld + i, value));
        }
    }
}

fn reserve<T>(len: usize) -> Result<Vec<T>, Failure> {
    let mut memory = Vec::new();
    memory.try_reserve_exact(len).map_err(|_| Failure::OutOfMemory)?;
    Ok(memory)
}

/// The two types of `lapack_lite`.
pub trait LiteScalar: BlasScalar<Real = f64> + Element {
    /// Names of the routines, as `xerbla` gets them.
    const GEQRF: &'static str;
    const ORGQR: &'static str;
    const GELSD: &'static str;
    const LALSD: &'static str;
    const LASCL: &'static str;
}
impl LiteScalar for f64 {
    const GEQRF: &'static str = "DGEQRF";
    const ORGQR: &'static str = "DORGQR";
    const GELSD: &'static str = "DGELSD";
    const LALSD: &'static str = "DLALSD";
    const LASCL: &'static str = "DLASCL";
}
impl LiteScalar for rustynumpy_core::c128 {
    const GEQRF: &'static str = "ZGEQRF";
    const ORGQR: &'static str = "ZUNGQR";
    const GELSD: &'static str = "ZGELSD";
    const LALSD: &'static str = "ZLALSD";
    const LASCL: &'static str = "ZLASCL";
}

/// The first of the conditions that does not hold, as the position of an argument.
fn check(routine: &'static str, conditions: &[(bool, i32)]) -> Result<(), Failure> {
    match conditions.iter().find(|(holds, _)| !holds) {
        Some(&(_, parameter)) => Err(Failure::IllegalValue { routine, parameter }),
        None => Ok(()),
    }
}

/// Number of elements of work space that the factorisations report after they are done.
fn used_work(n: usize, k: usize, block: usize, crossover: usize) -> usize {
    if k > block && k > crossover { n.saturating_mul(block) } else { n }
}

/// `?geqrf`: QR factorisation of the `m` by `n` matrix `a`.
pub fn geqrf<T: LiteScalar>(
    m: i64,
    n: i64,
    a: Memory<T>,
    lda: i64,
    tau: Memory<T>,
    work: Memory<T>,
    lwork: i64,
) -> Result<(), Failure> {
    let enough = lwork == -1 || (lwork > 0 && (m <= 0 || lwork >= n.max(1)));
    check(T::GEQRF, &[(m >= 0, 1), (n >= 0, 2), (lda >= m.max(1), 4), (enough, 7)])?;
    work.require(1)?;
    let (m, n, lda) = (m as usize, n as usize, lda as usize);
    let k = m.min(n);
    if k == 0 || lwork == -1 {
        let best = if k == 0 { 1 } else { n.saturating_mul(block::QRF) };
        work.set(0, T::from_f64(best as f64));
        return Ok(());
    }
    tau.require(k)?;
    let mut factor = a.load_matrix((m, m, n, lda))?;
    let mut scales = vec![T::ZERO; k];
    // SAFETY: the view of a matrix that nobody else uses.
    unsafe { householder::geqrf(Mat::from_slice(&mut factor, m, n, m), &mut scales) };
    a.store_matrix(m, lda, &factor);
    tau.store(&scales);
    work.set(0, T::from_f64(used_work(n, k, block::QRF, block::QRF_CROSSOVER) as f64));
    Ok(())
}

/// `dorgqr`, `zungqr`: the first `n` columns of the orthogonal factor from `k` reflectors of
/// [`geqrf`].
#[expect(clippy::too_many_arguments)]
pub fn orgqr<T: LiteScalar>(
    m: i64,
    n: i64,
    k: i64,
    a: Memory<T>,
    lda: i64,
    tau: Memory<T>,
    work: Memory<T>,
    lwork: i64,
) -> Result<(), Failure> {
    work.require(1)?;
    let best = (n.max(1) as usize).saturating_mul(block::ORG);
    let checked = check(
        T::ORGQR,
        &[
            (m >= 0, 1),
            ((0..=m).contains(&n), 2),
            ((0..=n).contains(&k), 3),
            (lda >= m.max(1), 5),
            (lwork >= n.max(1) || lwork == -1, 8),
        ],
    );
    work.set(0, T::from_f64(best as f64));
    checked?;
    if lwork == -1 {
        return Ok(());
    }
    if n == 0 {
        work.set(0, T::ONE);
        return Ok(());
    }
    let (m, n, k, lda) = (m as usize, n as usize, k as usize, lda as usize);
    let scales = tau.load(k)?;
    let mut factor = a.load_matrix((m, m, n, lda))?;
    // SAFETY: the view of a matrix that nobody else uses.
    unsafe { householder::orgqr(Mat::from_slice(&mut factor, m, n, m), &scales) };
    a.store_matrix(m, lda, &factor);
    work.set(0, T::from_f64(used_work(n, k, block::ORG, block::ORG_CROSSOVER) as f64));
    Ok(())
}

/// Lengths of the work arrays of `?gelsd`.
struct Space {
    least: i128,
    best: i128,
    ints: i128,
    reals: i128,
}

impl Space {
    /// Sums and products of numbers below 2^63 with small factors do not overflow, but those of
    /// two of them can. NumPy's numbers are wrong then.
    fn new(m: i64, n: i64, nrhs: i64, complex: bool) -> Space {
        let small = block::SMALL_PROBLEM as i128;
        let nb = block::BRD as i128;
        let crossover = block::svd_crossover(m.min(n) as usize) as i128;
        let (m, n, nrhs) = (i128::from(m), i128::from(n), i128::from(nrhs));
        let k = m.min(n);
        if complex && k == 0 {
            return Space { least: 1, best: 1, ints: 1, reals: 1 };
        }
        let ratio = k.max(1) as f64 / (small + 1) as f64;
        let levels = ((ratio.ln() / 2f64.ln()) as i128 + 1).max(0);
        let ints = k.max(1) * (3 * levels + 11);
        let square = (small + 1) * (small + 1);
        let max = |lengths: &[i128]| lengths.iter().copied().fold(1, i128::max);
        // What the solver of the bidiagonal problem needs, and the scalars of the reflectors.
        let (solver, scalars) = if complex {
            (k * nrhs, 2 * k)
        } else {
            (9 * k + 2 * k * small + 8 * k * levels + k * nrhs + square, 3 * k)
        };
        // The complex solver works with real numbers in an array of its own.
        let extra = square.max(n * (1 + nrhs) + 2 * nrhs);
        let reals = 10 * k + 2 * k * small + 8 * k * levels + 3 * small * nrhs + extra;

        let (least, best);
        if m >= n {
            let tall = m >= crossover;
            let rows = if tall { n } else { m };
            let first = match (tall, complex) {
                (true, false) => n + n.max(nrhs) * nb,
                (true, true) => n.max(nrhs) * nb,
                (false, _) => 1,
            };
            best = max(&[
                first,
                scalars + (rows + n) * nb,
                scalars + nrhs * nb,
                scalars + (n - 1) * nb,
                scalars + solver,
            ]);
            least = scalars + if complex { rows.max(solver) } else { max(&[rows, nrhs, solver]) };
        } else {
            best = if n >= crossover {
                let inner = m * m + 4 * m;
                max(&[
                    m + m * nb,
                    inner + 2 * m * nb,
                    inner + nrhs * nb,
                    inner + (m - 1) * nb,
                    m * m + m + m * nrhs.max(1),
                    if complex { 1 } else { m + nrhs * nb },
                    inner + solver,
                    inner + max(&[m, 2 * m - 4, nrhs, n - 3 * m]),
                ])
            } else {
                max(&[
                    scalars + (n + m) * nb,
                    scalars + nrhs * nb,
                    scalars + m * nb,
                    scalars + solver,
                ])
            };
            least = scalars + if complex { n.max(solver) } else { max(&[nrhs, m, solver]) };
        }
        Space { least: least.min(best), best, ints, reals }
    }
}

/// The matrix, the right-hand sides and the other arrays of [`gelsd`].
pub struct GelsdArrays<T> {
    /// The matrix. Unlike in LAPACK it stays as it is.
    pub a: Memory<T>,
    pub b: Memory<T>,
    pub s: Memory<f64>,
    pub work: Memory<T>,
    /// Only for complex numbers.
    pub rwork: Option<Memory<f64>>,
    /// NumPy asks for an array of C's `int`, whatever the integers of its LAPACK are.
    pub iwork: Memory<i32>,
}

/// `?gelsd`: least squares with the singular values of the `m` by `n` matrix. `rank` is
/// changed as soon as it is known. The result is LAPACK's `info`, which is positive if the
/// singular values did not converge.
#[expect(clippy::too_many_arguments)]
pub fn gelsd<T: LiteScalar>(
    m: i64,
    n: i64,
    nrhs: i64,
    lda: i64,
    ldb: i64,
    arrays: &GelsdArrays<T>,
    rcond: f64,
    rank: &mut i64,
    lwork: i64,
) -> Result<i64, Failure> {
    let dimensions = [
        (m >= 0, 1),
        (n >= 0, 2),
        (nrhs >= 0, 3),
        (lda >= m.max(1), 5),
        (ldb >= m.max(n).max(1), 7),
    ];
    check(T::GELSD, &dimensions)?;
    let GelsdArrays { a, b, s, work, rwork, iwork } = arrays;
    work.require(1)?;
    iwork.require(1)?;
    let space = Space::new(m, n, nrhs, T::IS_COMPLEX);
    if let Some(rwork) = rwork {
        rwork.require(1)?;
        rwork.set(0, space.reals as f64);
    }
    work.set(0, T::from_f64(space.best as f64));
    iwork.set(0, space.ints as i32);
    check(T::GELSD, &[(lwork == -1 || i128::from(lwork) >= space.least, 12)])?;
    if lwork == -1 {
        return Ok(0);
    }
    if m == 0 || n == 0 {
        *rank = 0;
        return Ok(0);
    }
    let (m, n, nrhs, lda, ldb) =
        (m as usize, n as usize, nrhs as usize, lda as usize, ldb as usize);
    s.require(m.min(n))?;
    let rows = m.max(n);
    b.require_matrix(rows, nrhs, ldb)?;
    let mut matrix = a.load_matrix((m, m, n, lda))?;
    let mut right = b.load_matrix((m, rows, nrhs, ldb))?;
    if nrhs == 0 && matrix.iter().any(|x| *x != T::ZERO) {
        let finite = matrix.iter().all(|x| x.real().is_finite() && x.imag().is_finite());
        let routine = if finite { T::LALSD } else { T::LASCL };
        return Err(Failure::IllegalValue { routine, parameter: 4 });
    }
    match svd::gelsd(m, n, nrhs, &mut matrix, &mut right, rcond) {
        Ok((values, found)) => {
            b.store_matrix(rows, ldb, &right);
            s.store(&values);
            *rank = found as i64;
            Ok(0)
        }
        Err(NOT_FINITE) => Err(Failure::IllegalValue { routine: T::LASCL, parameter: 4 }),
        Err(OUT_OF_MEMORY) => Err(Failure::OutOfMemory),
        Err(info) => Ok(info.into()),
    }
}
