//! `eig`, `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `lstsq` and `pinv`
//! (`linalg/_linalg.py`).
//!
//! Matrices are the last two axes of an array; the others are the axes of a stack of matrices. The
//! calculations are done in double precision, and the results of `float32` and `complex64`
//! operands are converted back. Integers become `float64`.
//!
//! Eigenvectors and singular vectors are unique only up to a factor of modulus 1, and where
//! eigenvalues or singular values coincide only as a basis of their common space. The choice is that
//! of LAPACK.

use std::str::FromStr;

use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::empty;
use rustynumpy_core::dtype::info::finfo;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::manip::take_along_axis;
use rustynumpy_core::reductions::MaxOpts;
use rustynumpy_core::sorting::sort;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::{DType, Ellipsis, Error, NewAxis, Operand, Result, TypeNum, bail, s};

use crate::basic::{
    CommonType, as_dtype, call_or_fail, require_stacked_2d, require_stacked_square, with_signature,
};
use crate::gufuncs::spectral as gufunc;

const EIGENVALUES_FAILED: &str = "Eigenvalues did not converge";
const SVD_FAILED: &str = "SVD did not converge";
const LSTSQ_FAILED: &str = "SVD did not converge in Linear Least Squares";

// --- Shared with `norms` -----------------------------------------------------------------------

/// `_is_empty_2d`: no elements, because a matrix has none.
pub(crate) fn is_empty_2d(a: &NdArray) -> bool {
    let first = a.ndim().saturating_sub(2);
    a.size() == 0 && a.shape()[first..].contains(&0)
}

/// `max(a.shape[-2:]) * finfo(dtype).eps`
pub(crate) fn default_rtol(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    let Some(size) = a.shape()[a.ndim().saturating_sub(2)..].iter().max() else {
        bail!(Value, "max() iterable argument is empty");
    };
    let limits = finfo(dtype)?;
    umath::multiply(*size, NdArray::from_elem(limits.eps).astype(&limits.dtype)?)
}

/// `a.conjugate()`, which returns `a` itself if it is real.
pub(crate) fn conjugate(a: &NdArray) -> Result<NdArray> {
    let num = a.dtype().num();
    match num {
        _ if num.is_complex() || matches!(num, TypeNum::Object | TypeNum::User) => {
            umath::conjugate(a)
        }
        _ if num.is_number() => Ok(a.clone()),
        _ => bail!(Type, "cannot conjugate non-numeric dtype"),
    }
}

/// `asarray(x)[..., newaxis]`
pub(crate) fn with_new_axis(x: &Operand) -> Result<NdArray> {
    x.to_array()?.i(s![Ellipsis, NewAxis])
}

// --- Eigenvalues -------------------------------------------------------------------------------

/// `_assert_finite`
fn require_finite(a: &NdArray) -> Result<()> {
    if !truth_value(&umath::isfinite(a)?.all(None)?)? {
        bail!(LinAlg, "Array must not contain infs or NaNs");
    }
    Ok(())
}

/// Eigenvalues of a square matrix, or of each matrix of a stack: `np.linalg.eigvals(a)`.
///
/// They are complex, also if all imaginary parts are zero, and in no particular order. Each occurs as
/// often as its multiplicity says.
///
/// Fails with a `LinAlgError` if a matrix is not square, contains infinities or NaNs, or
/// if the iteration does not converge.
pub fn eigvals(a: &NdArray) -> Result<NdArray> {
    require_stacked_square(a)?;
    require_finite(a)?;
    let t = CommonType::of(&[a])?;
    let opts = with_signature("DC", t.complex);
    let w = call_or_fail(&gufunc::EIGVALS, &[a.into()], &opts, EIGENVALUES_FAILED)?;
    as_dtype(&w[0], &t.complex_result())
}

/// The results of [`eig`].
#[derive(Clone, Debug)]
pub struct EigResult {
    /// The eigenvalues of each matrix, with shape `(..., M)`.
    pub eigenvalues: NdArray,
    /// The eigenvectors: column `i` belongs to eigenvalue `i`. Shape `(..., M, M)`.
    pub eigenvectors: NdArray,
}

/// Eigenvalues and right eigenvectors of a square matrix, or of each matrix of a stack:
/// `np.linalg.eig(a)`.
///
/// Both are complex, also if all imaginary parts are zero. The eigenvectors have the length 1 and
/// may be linearly dependent. The errors are those of [`eigvals`].
///
/// ```
/// use rustynumpy_core::{c128, create::array};
/// use rustynumpy_linalg::spectral::eig;
/// let result = eig(&array([[2.0, 0.0], [0.0, 3.0]])?)?;
/// assert_eq!(result.eigenvalues.to_vec::<c128>()?, [2.0, 3.0].map(c128::from));
/// assert_eq!(result.eigenvectors.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn eig(a: &NdArray) -> Result<EigResult> {
    require_stacked_square(a)?;
    require_finite(a)?;
    let t = CommonType::of(&[a])?;
    let opts = with_signature("DCC", t.complex);
    let r = call_or_fail(&gufunc::EIG, &[a.into()], &opts, EIGENVALUES_FAILED)?;
    let dtype = t.complex_result();
    Ok(EigResult { eigenvalues: as_dtype(&r[0], &dtype)?, eigenvectors: as_dtype(&r[1], &dtype)? })
}

/// `_to_real_if_imag_zero(w, t)`: the roots of polynomials are real if none has an imaginary part,
/// unless the coefficients, whose dtype `t` is, are complex.
#[doc(hidden)]
pub fn to_real_if_imag_zero(w: &NdArray, t: &DType) -> Result<NdArray> {
    let single = matches!(t.num(), TypeNum::Float | TypeNum::CFloat);
    if !t.num().is_complex() && truth_value(&w.imag()?.eq(0.0)?.all(None)?)? {
        return as_dtype(&w.real()?, &if single { DType::F32 } else { DType::F64 });
    }
    as_dtype(w, &if single { DType::C64 } else { DType::C128 })
}

/// The part of a Hermitian matrix that [`eigh_with`] and [`eigvalsh_with`] use. The other part is
/// taken to be its mirror image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Triangle {
    /// `UPLO='L'`
    #[default]
    Lower,
    /// `UPLO='U'`
    Upper,
}

impl FromStr for Triangle {
    type Err = Error;
    fn from_str(uplo: &str) -> Result<Triangle> {
        match uplo {
            "L" | "l" => Ok(Triangle::Lower),
            "U" | "u" => Ok(Triangle::Upper),
            _ => bail!(Value, "UPLO argument must be 'L' or 'U'"),
        }
    }
}

/// Options of [`eigh_with`] and [`eigvalsh_with`].
#[derive(Clone, Debug, Default)]
pub struct EighOpts {
    /// The triangle to use, by default the lower one.
    pub uplo: Triangle,
    #[doc(hidden)]
    pub __more: (),
}

/// Eigenvalues of a symmetric or Hermitian matrix, or of each matrix of a stack, in ascending order:
/// `np.linalg.eigvalsh(a)`.
///
/// Only the lower triangle and the real part of the diagonal are used. Fails with a `LinAlgError`
/// if a matrix is not square or the iteration does not converge.
pub fn eigvalsh(a: &NdArray) -> Result<NdArray> {
    eigvalsh_with(a, &EighOpts::default())
}

/// `np.linalg.eigvalsh(a, UPLO)`
pub fn eigvalsh_with(a: &NdArray, opts: &EighOpts) -> Result<NdArray> {
    let gufunc = match opts.uplo {
        Triangle::Lower => &gufunc::EIGVALSH_LO,
        Triangle::Upper => &gufunc::EIGVALSH_UP,
    };
    require_stacked_square(a)?;
    let t = CommonType::of(&[a])?;
    let opts = with_signature("Dd", t.complex);
    let w = call_or_fail(gufunc, &[a.into()], &opts, EIGENVALUES_FAILED)?;
    as_dtype(&w[0], &t.real_result())
}

/// The results of [`eigh`].
#[derive(Clone, Debug)]
pub struct EighResult {
    /// The eigenvalues of each matrix in ascending order, with shape `(..., M)`. They are real.
    pub eigenvalues: NdArray,
    /// The orthonormal eigenvectors: column `i` belongs to eigenvalue `i`. Shape `(..., M, M)`.
    pub eigenvectors: NdArray,
}

/// Eigenvalues and eigenvectors of a symmetric or Hermitian matrix, or of each matrix of a stack:
/// `np.linalg.eigh(a)`.
///
/// Only the lower triangle and the real part of the diagonal are used. The errors are those of
/// [`eigvalsh`].
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::spectral::eigh;
/// let result = eigh(&array([[2.0, 1.0], [1.0, 2.0]])?)?;
/// let w = result.eigenvalues.to_vec::<f64>()?;
/// assert!((w[0] - 1.0).abs() < 1e-15 && (w[1] - 3.0).abs() < 1e-15);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn eigh(a: &NdArray) -> Result<EighResult> {
    eigh_with(a, &EighOpts::default())
}

/// `np.linalg.eigh(a, UPLO)`
pub fn eigh_with(a: &NdArray, opts: &EighOpts) -> Result<EighResult> {
    let gufunc = match opts.uplo {
        Triangle::Lower => &gufunc::EIGH_LO,
        Triangle::Upper => &gufunc::EIGH_UP,
    };
    require_stacked_square(a)?;
    let t = CommonType::of(&[a])?;
    let opts = with_signature("DdD", t.complex);
    let r = call_or_fail(gufunc, &[a.into()], &opts, EIGENVALUES_FAILED)?;
    Ok(EighResult {
        eigenvalues: as_dtype(&r[0], &t.real_result())?,
        eigenvectors: as_dtype(&r[1], &t.result)?,
    })
}

// --- Singular values ---------------------------------------------------------------------------

/// Options of [`svd_with`].
#[derive(Clone, Debug)]
pub struct SvdOpts {
    /// Return square matrices `u` and `vh`, instead of only as many vectors as there are singular
    /// values. Has no effect if `hermitian` is set.
    pub full_matrices: bool,
    /// Compute the vectors, and not only the values.
    pub compute_uv: bool,
    /// The matrices are symmetric or Hermitian. This is faster; only the lower triangles are used.
    pub hermitian: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SvdOpts {
    fn default() -> Self {
        SvdOpts { full_matrices: true, compute_uv: true, hermitian: false, __more: () }
    }
}

/// A singular value decomposition, `a = u @ diag(s) @ vh`. `K` is the smaller number of rows and
/// columns `(M, N)`.
#[derive(Clone, Debug)]
pub struct SVDResult {
    /// Orthonormal columns: `(..., M, M)`, or `(..., M, K)` without `full_matrices`.
    pub u: NdArray,
    /// The singular values in descending order, `(..., K)`.
    pub s: NdArray,
    /// Orthonormal rows: `(..., N, N)`, or `(..., K, N)` without `full_matrices`.
    pub vh: NdArray,
}

/// The results of [`svd_with`], which depend on `compute_uv`.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant, reason = "there is one at a time, and a box is in the way")]
pub enum SvdOutput {
    /// The singular values and vectors.
    Svd(SVDResult),
    /// Only the singular values.
    Values(NdArray),
}

/// Singular value decomposition of a matrix, or of each matrix of a stack: `np.linalg.svd(a)`.
///
/// Fails with a `LinAlgError` if a matrix contains NaNs or the iteration does not converge.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::spectral::svd;
/// let result = svd(&array([[3.0, 0.0], [0.0, -4.0], [0.0, 0.0]])?)?;
/// assert_eq!(result.s.to_vec::<f64>()?, [4.0, 3.0]);
/// assert_eq!((result.u.shape(), result.vh.shape()), (&[3, 3][..], &[2, 2][..]));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn svd(a: &NdArray) -> Result<SVDResult> {
    vectors_and_values(a, true, false)
}

/// `np.linalg.svd(a, full_matrices, compute_uv, hermitian)`
pub fn svd_with(a: &NdArray, opts: &SvdOpts) -> Result<SvdOutput> {
    if opts.compute_uv {
        vectors_and_values(a, opts.full_matrices, opts.hermitian).map(SvdOutput::Svd)
    } else {
        singular_values(a, opts.hermitian).map(SvdOutput::Values)
    }
}

/// Singular values of a matrix, or of each matrix of a stack, in descending order:
/// `np.linalg.svdvals(x)`.
pub fn svdvals(x: &NdArray) -> Result<NdArray> {
    singular_values(x, false)
}

fn vectors_and_values(a: &NdArray, full_matrices: bool, hermitian: bool) -> Result<SVDResult> {
    if hermitian {
        // The singular values are the absolute values of the eigenvalues, whose signs go into `vh`.
        let EighResult { eigenvalues: w, eigenvectors: u } = eigh(a)?;
        let signs = umath::copysign(1.0, &w)?;
        let s = umath::abs(w)?;
        let order = s.argsort(-1)?.i(s![Ellipsis, ..;-1])?;
        let signs = take_along_axis(&signs, &order, -1)?;
        let s = take_along_axis(&s, &order, -1)?;
        let u = take_along_axis(&u, &order.i(s![Ellipsis, NewAxis, ..])?, -1)?;
        let v = umath::multiply(&u, signs.i(s![Ellipsis, NewAxis, ..])?)?;
        let vh = conjugate(&v.m_t()?)?;
        return Ok(SVDResult { u, s, vh });
    }
    require_stacked_2d(a)?;
    let t = CommonType::of(&[a])?;
    let gufunc = if full_matrices { &gufunc::SVD_F } else { &gufunc::SVD_S };
    let r = call_or_fail(gufunc, &[a.into()], &with_signature("DDdD", t.complex), SVD_FAILED)?;
    Ok(SVDResult {
        u: as_dtype(&r[0], &t.result)?,
        s: as_dtype(&r[1], &t.real_result())?,
        vh: as_dtype(&r[2], &t.result)?,
    })
}

/// `svd(a, compute_uv=False, hermitian=hermitian)`
pub(crate) fn singular_values(a: &NdArray, hermitian: bool) -> Result<NdArray> {
    if hermitian {
        return sort(&umath::abs(eigvalsh(a)?)?, -1)?.i(s![Ellipsis, ..;-1]);
    }
    require_stacked_2d(a)?;
    let t = CommonType::of(&[a])?;
    let opts = with_signature("Dd", t.complex);
    let s = call_or_fail(&gufunc::SVD, &[a.into()], &opts, SVD_FAILED)?;
    as_dtype(&s[0], &t.real_result())
}

// --- Least squares and pseudo-inverses ---------------------------------------------------------

/// Options of [`lstsq_with`].
#[derive(Clone, Debug, Default)]
pub struct LstsqOpts {
    /// Singular values up to `rcond` times the largest one count as zero. The default is the
    /// spacing of `float64` numbers at 1 times the larger dimension of `a`. A negative number stands
    /// for that spacing itself.
    pub rcond: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

/// The `x` that minimises the Euclidean norm of `b - a @ x`: `np.linalg.lstsq(a, b)`. If there
/// are several, it is the one of smallest norm.
///
/// `b` is a vector, or a matrix whose columns are treated one by one. The results are
///
/// * `x` with the shape of one or more solutions,
/// * for each column of `b` the sum of the squared residuals, or an empty array if `a` does not have
///   more rows than columns or not the full rank,
/// * the rank of `a`, a zero-dimensional `int32` array,
/// * the singular values of `a`.
///
/// Fails with a `LinAlgError` if the shapes do not fit, `a` is not finite or the iteration does not
/// converge.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::spectral::lstsq;
/// // The line y = m * t + c through four points.
/// let a = array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])?;
/// let (x, residuals, rank, _) = lstsq(&a, &array([-1.0, 0.2, 0.9, 2.1])?)?;
/// let line = x.to_vec::<f64>()?;
/// assert!((line[0] - 1.0).abs() < 1e-12 && (line[1] + 0.95).abs() < 1e-12);
/// assert!((residuals.to_vec::<f64>()?[0] - 0.05).abs() < 1e-12);
/// assert_eq!(rank.item::<i32>()?, 2);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn lstsq(a: &NdArray, b: &NdArray) -> Result<(NdArray, NdArray, NdArray, NdArray)> {
    lstsq_with(a, b, &LstsqOpts::default())
}

/// `np.linalg.lstsq(a, b, rcond)`
pub fn lstsq_with(
    a: &NdArray,
    b: &NdArray,
    opts: &LstsqOpts,
) -> Result<(NdArray, NdArray, NdArray, NdArray)> {
    let is_1d = b.ndim() == 1;
    let mut b = if is_1d { b.i(s![.., NewAxis])? } else { b.clone() };
    for x in [a, &b] {
        if x.ndim() != 2 {
            bail!(LinAlg, "{}-dimensional array given. Array must be two-dimensional", x.ndim());
        }
    }
    let (m, n, columns) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    if m != b.shape()[0] {
        bail!(LinAlg, "Incompatible dimensions");
    }
    let t = CommonType::of(&[a, &b])?;
    let rcond = opts.rcond.clone().unwrap_or_else(|| (f64::EPSILON * m.max(n) as f64).into());
    if columns == 0 {
        // The other results do not depend on `b`.
        b = NdArray::zeros([m, 1], b.dtype())?;
    }
    let inputs = [a.into(), (&b).into(), rcond];
    let r =
        call_or_fail(&gufunc::LSTSQ, &inputs, &with_signature("DDdDdid", t.complex), LSTSQ_FAILED)?;
    let [x, residuals, rank, s] = &r[..] else { unreachable!("the ufunc has four outputs") };
    let (mut x, mut residuals) = (x.clone(), residuals.clone());
    if columns == 0 {
        x = x.i(s![Ellipsis, ..0])?;
        residuals = residuals.i(s![Ellipsis, ..0])?;
    }
    if is_1d {
        x = x.squeeze(-1)?;
    }
    if truth_value(&rank.ne(n)?)? || m <= n {
        residuals = NdArray::zeros([0], t.real_result())?;
    }
    Ok((
        x.astype(&t.result)?,
        as_dtype(&residuals, &t.real_result())?,
        rank.clone(),
        as_dtype(s, &t.real_result())?,
    ))
}

/// The keyword argument `rtol` of [`pinv_with`].
#[derive(Clone, Debug)]
pub enum PinvRtol {
    /// `None`: the spacing of the dtype of the matrices at 1 times their larger dimension.
    Default,
    /// This number, or one for each matrix.
    Value(Operand),
}

impl<T: Into<Operand>> From<T> for PinvRtol {
    fn from(value: T) -> PinvRtol {
        PinvRtol::Value(value.into())
    }
}

/// Options of [`pinv_with`].
#[derive(Clone, Debug, Default)]
pub struct PinvOpts {
    /// Singular values up to `rcond` times the largest one count as zero: a number, or one for each
    /// matrix. By default it is `1e-15`.
    pub rcond: Option<Operand>,
    /// The matrices are symmetric or Hermitian; see [`SvdOpts::hermitian`].
    pub hermitian: bool,
    /// Another name of `rcond`, whose value `None` has another meaning. Only one of the two can be
    /// given.
    pub rtol: Option<PinvRtol>,
    #[doc(hidden)]
    pub __more: (),
}

/// The Moore-Penrose pseudo-inverse of a matrix, or of each matrix of a stack: `np.linalg.pinv(a)`.
///
/// The errors are those of [`svd`].
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::spectral::pinv;
/// let b = pinv(&array([[2.0, 0.0], [0.0, 0.0], [0.0, 4.0]])?)?;
/// assert_eq!(b.to_vec::<f64>()?, [0.5, 0.0, 0.0, 0.0, 0.0, 0.25]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn pinv(a: &NdArray) -> Result<NdArray> {
    pinv_with(a, &PinvOpts::default())
}

/// `np.linalg.pinv(a, rcond, hermitian, rtol=rtol)`
pub fn pinv_with(a: &NdArray, opts: &PinvOpts) -> Result<NdArray> {
    let rcond = match (&opts.rcond, &opts.rtol) {
        (None, None) => 1e-15.into(),
        (None, Some(PinvRtol::Default)) => default_rtol(a, a.dtype())?.into(),
        (None, Some(PinvRtol::Value(rtol))) => rtol.clone(),
        (Some(rcond), None) => rcond.clone(),
        (Some(_), Some(_)) => bail!(Value, "`rtol` and `rcond` can't be both set."),
    };
    if is_empty_2d(a) {
        let [.., m, n] = a.shape() else {
            bail!(Value, "not enough values to unpack (expected 2, got 1)");
        };
        let shape = [&a.shape()[..a.ndim() - 2], &[*n, *m]].concat();
        return empty(&shape[..], a.dtype());
    }
    let SVDResult { u, s, vh } = vectors_and_values(&conjugate(a)?, false, opts.hermitian)?;

    let largest = s.max_with(-1, &MaxOpts { keepdims: true, ..Default::default() })?;
    let cutoff = umath::multiply(with_new_axis(&rcond)?, largest)?;
    let large = s.gt(cutoff)?;
    let divide = UFuncOpts {
        out: [Some(s.clone())].into_iter().collect(),
        mask: Some(large.clone()),
        ..Default::default()
    };
    ufuncs::DIVIDE.call_with(&[1.into(), (&s).into()], &divide)?;
    s.set_i(umath::invert(large)?, 0)?;

    let right = umath::multiply(s.i(s![Ellipsis, NewAxis])?, u.m_t()?)?;
    umath::matmul(vh.m_t()?, right)
}
