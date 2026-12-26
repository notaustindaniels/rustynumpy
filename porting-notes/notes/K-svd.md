# K-svd: notes of its authors

use rustynumpy_linalg::lapack::svd::{gesdd, gelsd, Job, Svd, NOT_FINITE};

SAFE ENTRIES (T: BlasScalar = f32 | f64 | c64 | c128; all matrices column-major without gaps)
  pub enum Job { Values /*N*/, Reduced /*S*/, Full /*A*/ }
  pub struct Svd<T> { s: Vec<T::Real>, u: Vec<T>, vt: Vec<T> }     // A = u * diag(s) * vt
     s: min(m,n) values, decreasing. Job::Values: u and vt are empty.
     Reduced: u is m x k, vt is k x n (k = min(m,n)). Full: u is m x m, vt is n x n.
     vt holds the conjugated right vectors in its rows (NumPy's Vh).
  pub const NOT_FINITE: i32 = -4;
  pub fn gesdd<T>(m: usize, n: usize, a: &mut [T], job: Job) -> Result<Svd<T>, i32>
     a.len() == m*n or panic; a is destroyed.
     Err(NOT_FINITE) if a has a NaN, Err(> 0) without convergence: both are NumPy's LinAlgError "SVD did not converge".
     Infinities without a NaN: Ok, all results NaN.
     m == 0 or n == 0: s is empty; Full gives unit matrices, as numpy.linalg.svd does.
  pub fn gelsd<T>(m, n, nrhs, a: &mut [T], b: &mut [T], rcond: T::Real) -> Result<(Vec<T::Real>, usize), i32>
     Returns (s, rank). a.len() == m*n, b.len() == max(m,n)*nrhs or panic.
     b has max(m,n) rows: on entry the first m rows are the right-hand sides, on return the first n rows are the solutions.
     If m > n and rank == n, the squares of rows n..m of a column add up to its residual.
     Those residual rows stay scaled for tiny/huge b, as in LAPACK, so NumPy's residuals are reproduced.
     rcond <= 0 or >= 1 means the machine precision (LAPACK's rule; NumPy's rcond=-1). NumPy's default eps*max(m,n) is the caller's job.
     Err(NOT_FINITE) if a has NaN or inf (NumPy: "SVD did not converge in Linear Least Squares").
     NaN in b only spoils that column. Empty a: s empty, rank 0, solutions are set to zero.
     nrhs == 0 is allowed.

ROUTINES BELOW (unsafe fn unless marked safe; Mat<T> views must be valid and not overlap)
  bidiagonal::Factor { Q, P }
  bidiagonal::gebrd / gebd2(a, d, e, tauq, taup)      d, tauq, taup: k elements; e: at least k-1
  bidiagonal::orgbr(Factor, k, a, tau)                k = the other dimension of the reduced matrix
  bidiagonal::ormbr(Factor, Side, Trans, a, tau, c)
  bdsqr::bdsqr(uplo, d, e, vt, u, c) -> usize         0 = ok; values decreasing
  bdsqr::lasdq(extra_column, d, e, vt, u, c) -> usize values increasing
  bdsqr::unused::<T>() -> Mat<T>                      safe; empty matrix for vectors that are not wanted
  divide::bdsdc(uplo, d, e, Option<(u, vt)>) -> usize
  dqds::lasq1(d, e) -> usize                          safe; values only, 0 = ok, d unchanged on failure
  secular::lasd4(i, d, z, delta, rho, work) -> Option<R>, lasd5(..) -> R, laed6(guess, upper, rho, d, z, f0) -> Option<R>   safe; i counts from 0
  compact::Compact::new(d, e) -> Result<Compact, usize>  safe; needs more than block::SMALL_PROBLEM rows
  Compact::left(b) = u^T * b, Compact::right(b) = vt^T * b
  solve::lalsd(uplo, d, e, b, rcond) -> Result<rank, info>
  complex::lacp2(real, to), lacrm(a, real_b, c), larcm(real_a, b, c), components(a)

NOTES
  Singular vectors are unique only up to a common phase of a pair (u_i, vt_i); more than 95 % of the golden ones have NumPy's phase.
  Values with and without vectors can differ by some units (different algorithms), as in LAPACK.

Known gaps (missing):
- Deliberate difference, please add a line to section 11 of docs/ARCHITECTURE.md (not edited, it is not this package's file): for a matrix with an infinity and no NaN, gesdd returns NaN for all values and vectors. NumPy gives NaN values in most cases but arbitrary vectors (zeros and ones), for 40x40 not even all values were NaN, and it hangs for some matrices: svd with vectors of a random 5x5 or 10x10 float64/complex128 matrix with inf at [0, 0] did not return within 10 s (normally 0.1 ms).
- gesdd's jobz='O' is not ported: the package asks for N, S and A only, and NumPy never uses it.
- Not bit-identical to NumPy: values, vectors and solutions agree within the limits stated in tests/k_svd/golden.rs; fewer than 5 % of the compared vectors have another sign or phase. Only lasd4 and laed6 are compared bit for bit.

Changed later:
New constant `lapack::svd::OUT_OF_MEMORY: i32 = -1010`: an additional error of `gesdd` if the vectors do not fit in memory (before: abort or panic). It should become MemoryError and not "SVD did not converge". All signatures are unchanged.

Known gaps (remaining):
- For the package that writes numpy.linalg (not a defect here): svd and lstsq must convert f32/c64 input to f64/c128, call the double routine and round the result, as _commonType in _linalg.py does. The f32/c64 versions of gesdd and gelsd are never used by NumPy. The default rcond of lstsq is also the eps of double times max(m, n), even for f32 input.
- docs/ARCHITECTURE.md section 11 still needs a line (not this package's file): for a matrix with an infinity and no NaN, gesdd returns NaN for all values and vectors. NumPy mostly gives NaN values with arbitrary vectors, and inf values for a 40x40 matrix. The engineer also saw NumPy hang for some of these matrices; I did not see a hang in the 14 cases I tried.
- gesdd's jobz='O' is not ported. The package text does not ask for it.
- laed6 exists only in svd/secular.rs. eig_symmetric in the current `full` has no copy yet, so the package that adds it should share this one.
- Not bit-identical to NumPy beyond the bidiagonal stage: gebrd, and divide and conquer for n > 25, differ by a few units. I did not trace the cause; different rounding in the BLAS kernels (nrm2, gemm) is likely. If rcond is at the level of the rounding error, the rank can differ from NumPy's: 185 of 8000 fuzz cases, all with a singular value within rounding error of the limit.
- For f32 bidiagonal matrices whose elements span more than about 25 decades, the tiny values from lasq1 have no relative accuracy because their squares underflow. LAPACK gives the same bits.
- The golden file has 531 KiB; the aim is 500 KiB, the hard limit 1 MiB.
- Wall-clock comparison with several threads is missing: the machine was overloaded (load 16 on 4 cores) and NumPy's threads collapsed, so only CPU time is reported.
