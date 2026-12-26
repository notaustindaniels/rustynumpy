//! `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `matrix_power`, `multi_dot`,
//! `tensorsolve`, `tensorinv` and the products of the array API (`linalg/_linalg.py`).
//!
//! Matrices are the last two axes of an array; the others are the axes of a stack of matrices. The
//! calculations are done in double precision, and the results of `float32` and `complex64`
//! operands are converted back. Integers become `float64`. Failures of the calculation are
//! errors of the kind [`ErrorKind::LinAlg`](rustynumpy_core::ErrorKind::LinAlg).

use std::borrow::Borrow;
use std::str::FromStr;

use rustynumpy_core::array::{self, AstypeOpts, NdArray, atleast_2d};
use rustynumpy_core::create::empty_like;
use rustynumpy_core::dtype::{DTypeClass, TypeArg};
use rustynumpy_core::linear::products::{self, DotOpts, dot, dot_with};
use rustynumpy_core::manip::{EyeOpts, eye_with, triu};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::umath::ufuncs;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{DType, Ellipsis, Error, Operand, Result, TypeNum, bail, s, umath};
use rustynumpy_math::fpe::FpFlags;

pub use rustynumpy_core::linear::products::TensordotAxes;

use crate::gufuncs::factor;

// --- Shared by the functions of numpy.linalg ---------------------------------------------------

/// What `_commonType` finds out: whether the calculation is complex, and the dtype of the results.
pub(crate) struct CommonType {
    pub complex: bool,
    pub result: DType,
}

impl CommonType {
    /// `_commonType`: single precision only if all arrays have it.
    pub fn of(arrays: &[&NdArray]) -> Result<CommonType> {
        let (mut double, mut complex) = (false, false);
        for a in arrays {
            let num = a.dtype().num();
            match num {
                TypeNum::Float | TypeNum::CFloat => {}
                TypeNum::Half | TypeNum::LongDouble | TypeNum::CLongDouble => {
                    bail!(Type, "array type {} is unsupported in linalg", a.dtype().name())
                }
                _ => double = true,
            }
            complex |= num.is_complex();
        }
        let result = match (double, complex) {
            (false, false) => DType::F32,
            (false, true) => DType::C64,
            (true, false) => DType::F64,
            (true, true) => DType::C128,
        };
        Ok(CommonType { complex, result })
    }

    /// The dtype of the calculation.
    pub fn working(&self) -> DType {
        if self.complex { DType::C128 } else { DType::F64 }
    }

    /// The real dtype with the precision of the results (`_realType`).
    pub fn real_result(&self) -> DType {
        if matches!(self.result.num(), TypeNum::Float | TypeNum::CFloat) {
            DType::F32
        } else {
            DType::F64
        }
    }

    /// The complex dtype with the precision of the results (`_complexType`).
    pub fn complex_result(&self) -> DType {
        if self.real_result() == DType::F32 { DType::C64 } else { DType::C128 }
    }
}

/// `_assert_stacked_2d`
pub(crate) fn require_stacked_2d(a: &NdArray) -> Result<()> {
    if a.ndim() < 2 {
        bail!(
            LinAlg,
            "{}-dimensional array given. Array must be at least two-dimensional",
            a.ndim()
        );
    }
    Ok(())
}

/// `_assert_stacked_square`
pub(crate) fn require_stacked_square(a: &NdArray) -> Result<()> {
    require_stacked_2d(a)?;
    let [.., m, n] = a.shape() else { unreachable!("it has two dimensions") };
    if m != n {
        bail!(LinAlg, "Last 2 dimensions of the array must be square");
    }
    Ok(())
}

/// `a.astype(dtype, copy=False)`
pub(crate) fn as_dtype(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    a.astype_with(dtype, &AstypeOpts { copy: false, ..Default::default() })
}

/// `signature=signature`, where a character of `signature` is `D` for the type of the calculation
/// or `d` for its real type, `C` for `complex128` in any case, or `i` for a C `int`.
pub(crate) fn with_signature(signature: &str, complex: bool) -> UFuncOpts {
    let class = |c| match c {
        'D' if complex => TypeNum::CDouble,
        'C' => TypeNum::CDouble,
        'i' => TypeNum::Int,
        _ => TypeNum::Double,
    };
    let signature = signature.chars().map(|c| Some(TypeArg::Class(DTypeClass::from(class(c)))));
    UFuncOpts { signature: signature.collect(), ..Default::default() }
}

/// Call a gufunc under `errstate(call=..., invalid='call', over='ignore', divide='ignore',
/// under='ignore')`: a matrix that LAPACK rejects makes a `LinAlgError` with this message.
pub(crate) fn call_or_fail(
    gufunc: &UFunc,
    inputs: &[Operand],
    opts: &UFuncOpts,
    message: &str,
) -> Result<Vec<NdArray>> {
    let (outputs, flags) = gufunc.call_status(inputs, opts)?;
    if flags.contains(FpFlags::INVALID) {
        bail!(LinAlg, "{message}");
    }
    Ok(outputs.into_iter().collect())
}

const SINGULAR: &str = "Singular matrix";
const NOT_POSITIVE_DEFINITE: &str = "Matrix is not positive definite";
const QR_FAILED: &str = "Incorrect argument found while performing QR factorization";

// --- Linear equations --------------------------------------------------------------------------

/// Solve the linear equations `a @ x = b` for `x`: `np.linalg.solve(a, b)`.
///
/// `b` is a vector if it has exactly one dimension, else a matrix, or a stack of them, whose
/// columns are the right-hand sides. Stacks are broadcast.
///
/// Fails with a `LinAlgError` if `a` is singular or not square.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::basic::solve;
/// let (a, b) = (array([[4.0, 2.0], [2.0, 2.0]])?, array([10.0, 8.0])?);
/// assert_eq!(solve(&a, &b)?.to_vec::<f64>()?, [1.0, 3.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn solve(a: &NdArray, b: &NdArray) -> Result<NdArray> {
    require_stacked_square(a)?;
    let t = CommonType::of(&[a, b])?;
    let gufunc = if b.ndim() == 1 { &factor::SOLVE1 } else { &factor::SOLVE };
    let x =
        call_or_fail(gufunc, &[a.into(), b.into()], &with_signature("DDD", t.complex), SINGULAR)?;
    as_dtype(&x[0], &t.result)
}

/// The inverse of a matrix, or of each matrix of a stack: `np.linalg.inv(a)`.
///
/// Fails with a `LinAlgError` if a matrix is singular or not square.
pub fn inv(a: &NdArray) -> Result<NdArray> {
    require_stacked_square(a)?;
    let t = CommonType::of(&[a])?;
    let x = call_or_fail(&factor::INV, &[a.into()], &with_signature("DD", t.complex), SINGULAR)?;
    as_dtype(&x[0], &t.result)
}

/// Solve `tensordot(a, x, x.ndim) = b` for the tensor `x`: `np.linalg.tensorsolve(a, b)`.
///
/// The first axes of `a` are those of `b`, and the others are the axes of `x`. Both groups must
/// have the same number of elements.
pub fn tensorsolve(a: &NdArray, b: &NdArray) -> Result<NdArray> {
    tensorsolve_with(a, b, &TensorsolveOpts::default())
}

/// Options of [`tensorsolve_with`].
#[derive(Clone, Debug, Default)]
pub struct TensorsolveOpts {
    /// Axes of `a` that are moved to the end before the equations are solved, one after the
    /// other. They count from 0.
    pub axes: Option<Vec<isize>>,
    #[doc(hidden)]
    pub __more: (),
}

/// `np.linalg.tensorsolve(a, b, axes)`
pub fn tensorsolve_with(a: &NdArray, b: &NdArray, opts: &TensorsolveOpts) -> Result<NdArray> {
    let ndim = a.ndim();
    let mut a = a.clone();
    if let Some(axes) = &opts.axes {
        let mut order: Vec<isize> = (0..ndim as isize).collect();
        for axis in axes {
            let Some(at) = order.iter().position(|k| k == axis) else {
                bail!(Value, "list.remove(x): x not in list");
            };
            order.remove(at);
            order.push(*axis);
        }
        a = a.transpose(&order[..])?;
    }
    // `a.shape[-(ndim - b.ndim):]`, which is all of it for equal numbers of dimensions.
    let first = match b.ndim() {
        n if n == ndim => 0,
        n if n < ndim => n,
        n => (n - ndim).min(ndim),
    };
    let shape = &a.shape()[first..];
    let size = shape.iter().try_fold(1usize, |size, n| size.checked_mul(*n));
    let Some(size) = size.filter(|n| n.checked_mul(*n) == Some(a.size())) else {
        bail!(
            LinAlg,
            "Input arrays must satisfy the requirement \
             \x20           prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])"
        );
    };
    solve(&a.reshape([size, size])?, &b.ravel()?)?.reshape(shape)
}

/// Options of [`tensorinv_with`].
#[derive(Clone, Debug)]
pub struct TensorinvOpts {
    /// Number of the first axes, which the inverse has last.
    pub ind: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for TensorinvOpts {
    fn default() -> Self {
        TensorinvOpts { ind: 2, __more: () }
    }
}

/// The inverse of the map `x -> tensordot(a, x, 2)`: `np.linalg.tensorinv(a)`.
pub fn tensorinv(a: &NdArray) -> Result<NdArray> {
    tensorinv_with(a, &TensorinvOpts::default())
}

/// `np.linalg.tensorinv(a, ind)`
pub fn tensorinv_with(a: &NdArray, opts: &TensorinvOpts) -> Result<NdArray> {
    if opts.ind <= 0 {
        bail!(Value, "Invalid ind argument.");
    }
    let (rows, cols) = a.shape().split_at((opts.ind as usize).min(a.ndim()));
    let shape = [cols, rows].concat();
    let size = cols.iter().try_fold(1isize, |size, n| size.checked_mul(isize::try_from(*n).ok()?));
    let Some(size) = size else {
        bail!(Overflow, "Python int too large to convert to C long");
    };
    let inverse = inv(&a.reshape([size, -1])?)?;
    if shape.is_empty() {
        // NumPy passes the sizes as separate arguments, of which there are none here.
        bail!(Type, "reshape() takes exactly 1 argument (0 given)");
    }
    inverse.reshape(&shape[..])
}

/// Raise a square matrix, or each of a stack, to an integer power: `np.linalg.matrix_power(a, n)`.
///
/// Negative powers are those of the inverse, and may fail with a `LinAlgError`. The result of
/// other powers has the dtype of `a`; integers wrap around.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::basic::matrix_power;
/// let quarter_turn = array([[0, 1], [-1, 0]])?;
/// assert_eq!(matrix_power(&quarter_turn, 3)?.to_vec::<i32>()?, [0, -1, 1, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn matrix_power(a: &NdArray, n: impl Into<PyInt>) -> Result<NdArray> {
    power(a, n.into())
}

fn power(a: &NdArray, n: PyInt) -> Result<NdArray> {
    require_stacked_square(a)?;
    let objects = a.dtype().num() == TypeNum::Object;
    if objects && a.ndim() != 2 {
        return Err(Error::not_implemented(
            "matrix_power not supported for stacks of object arrays",
        ));
    }
    let multiply = |a: &NdArray, b: &NdArray| if objects { dot(a, b) } else { umath::matmul(a, b) };

    if n.is_zero() {
        let result = empty_like(a)?;
        let opts = EyeOpts { dtype: a.dtype().clone(), ..Default::default() };
        result.assign(&eye_with(a.shape()[a.ndim() - 2], &opts)?)?;
        return Ok(result);
    }
    let a = if n.is_negative() { inv(a)? } else { a.clone() };
    let n = n.to_bigint();
    let n = n.magnitude();
    if n.bits() <= 2 && n.count_ones() == n.bits() {
        // 1 and 3, whose products NumPy forms in this order.
        return if n.bits() == 1 { Ok(a) } else { multiply(&multiply(&a, &a)?, &a) };
    }
    // The squares of `a` that belong to the bits of `n`.
    let mut result: Option<NdArray> = None;
    let mut square = a;
    for bit in 0..n.bits() {
        if bit > 0 {
            square = multiply(&square, &square)?;
        }
        if n.bit(bit) {
            result = Some(match result {
                None => square.clone(),
                Some(result) => multiply(&result, &square)?,
            });
        }
    }
    Ok(result.expect("an exponent that is not zero has a bit"))
}

// --- Determinants ------------------------------------------------------------------------------

/// The results of [`slogdet`].
#[derive(Clone, Debug)]
pub struct SlogdetResult {
    /// 1, 0 or -1, or a complex number on the unit circle.
    pub sign: NdArray,
    /// Natural logarithm of the absolute value of the determinant, `-inf` for 0. It is real.
    pub logabsdet: NdArray,
}

/// Sign and logarithm of determinants: `np.linalg.slogdet(a)`.
///
/// Unlike [`det`] this does not overflow or underflow: `det(a) = sign * exp(logabsdet)`.
pub fn slogdet(a: &NdArray) -> Result<SlogdetResult> {
    require_stacked_square(a)?;
    let t = CommonType::of(&[a])?;
    let outputs = factor::SLOGDET.call_with(&[a.into()], &with_signature("DDd", t.complex))?;
    Ok(SlogdetResult {
        sign: as_dtype(&outputs[0], &t.result)?,
        logabsdet: as_dtype(&outputs[1], &t.real_result())?,
    })
}

/// The determinant of a matrix, or of each matrix of a stack: `np.linalg.det(a)`.
pub fn det(a: &NdArray) -> Result<NdArray> {
    require_stacked_square(a)?;
    let t = CommonType::of(&[a])?;
    let outputs = factor::DET.call_with(&[a.into()], &with_signature("DD", t.complex))?;
    as_dtype(&outputs[0], &t.result)
}

// --- Factorisations ----------------------------------------------------------------------------

/// Options of [`cholesky_with`].
#[derive(Clone, Debug, Default)]
pub struct CholeskyOpts {
    /// Use the upper triangle of the matrix and return an upper triangular factor.
    pub upper: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Cholesky factor `L`, a lower triangular matrix with `a = L @ L^H`: `np.linalg.cholesky(a)`.
///
/// `a` must be Hermitian, which is not checked: only the lower triangle is used. Fails with a
/// `LinAlgError` if `a` is not positive definite.
pub fn cholesky(a: &NdArray) -> Result<NdArray> {
    cholesky_with(a, &CholeskyOpts::default())
}

/// `np.linalg.cholesky(a, upper=upper)`
pub fn cholesky_with(a: &NdArray, opts: &CholeskyOpts) -> Result<NdArray> {
    let gufunc = if opts.upper { &factor::CHOLESKY_UP } else { &factor::CHOLESKY_LO };
    require_stacked_square(a)?;
    let t = CommonType::of(&[a])?;
    let opts = with_signature("DD", t.complex);
    let r = call_or_fail(gufunc, &[a.into()], &opts, NOT_POSITIVE_DEFINITE)?;
    as_dtype(&r[0], &t.result)
}

/// What [`qr_with`] returns. `K` is the smaller number of rows and columns `(M, N)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum QrMode {
    /// `Q` with shape `(M, K)` and `R` with shape `(K, N)`.
    #[default]
    Reduced,
    /// `Q` with shape `(M, M)` and `R` with shape `(M, N)`.
    Complete,
    /// Only `R` with shape `(K, N)`.
    R,
    /// The results of LAPACK's `geqrf` as Fortran stores them: a matrix with shape `(N, M)` and the
    /// `K` factors of the reflectors.
    Raw,
    /// The old name of [`QrMode::Reduced`], which gives a `DeprecationWarning`.
    Full,
    /// The matrix of [`QrMode::Raw`] with shape `(M, N)`; gives a `DeprecationWarning`.
    Economic,
}

impl FromStr for QrMode {
    type Err = Error;
    fn from_str(mode: &str) -> Result<QrMode> {
        Ok(match mode {
            "reduced" => QrMode::Reduced,
            "complete" => QrMode::Complete,
            "r" => QrMode::R,
            "raw" => QrMode::Raw,
            "f" | "full" => QrMode::Full,
            "e" | "economic" => QrMode::Economic,
            _ => bail!(Value, "Unrecognized mode '{mode}'"),
        })
    }
}

/// Options of [`qr_with`].
#[derive(Clone, Debug, Default)]
pub struct QrOpts {
    pub mode: QrMode,
    #[doc(hidden)]
    pub __more: (),
}

/// A QR factorisation.
#[derive(Clone, Debug)]
pub struct QRResult {
    /// Matrix with orthonormal columns.
    pub q: NdArray,
    /// Upper triangular matrix.
    pub r: NdArray,
}

/// The results of [`qr_with`], which depend on the mode.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum QrOutput {
    /// [`QrMode::Reduced`], [`QrMode::Complete`], [`QrMode::Full`]
    Qr(QRResult),
    /// [`QrMode::R`]
    R(NdArray),
    /// [`QrMode::Raw`]
    Raw { h: NdArray, tau: NdArray },
    /// [`QrMode::Economic`]
    Economic(NdArray),
}

/// QR factorisation `a = q @ r` in the reduced form: `np.linalg.qr(a)`.
///
/// The signs are those of LAPACK, so that the diagonal of `r` may be negative.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::basic::qr;
/// let a = array([[3.0, 1.0], [4.0, 2.0], [0.0, 2.0]])?;
/// let result = qr(&a)?;
/// assert_eq!((result.q.shape(), result.r.shape()), (&[3, 2][..], &[2, 2][..]));
/// assert!((result.r.get::<f64>(&[0, 0])? + 5.0).abs() < 1e-14);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn qr(a: &NdArray) -> Result<QRResult> {
    match qr_with(a, &QrOpts::default())? {
        QrOutput::Qr(result) => Ok(result),
        _ => unreachable!("the default mode gives both factors"),
    }
}

/// `np.linalg.qr(a, mode)`
pub fn qr_with(a: &NdArray, opts: &QrOpts) -> Result<QrOutput> {
    let mode = match opts.mode {
        QrMode::Full => {
            warn(
                Category::Deprecation,
                "The 'full' option is deprecated in favor of 'reduced'.\nFor backward \
                 compatibility let mode default.",
            )?;
            QrMode::Reduced
        }
        QrMode::Economic => {
            warn(Category::Deprecation, "The 'economic' option is deprecated.")?;
            QrMode::Economic
        }
        mode => mode,
    };
    require_stacked_2d(a)?;
    let [.., m, n] = *a.shape() else { unreachable!("it has two dimensions") };
    let t = CommonType::of(&[a])?;
    let factors = a.astype(t.working())?;
    let opts = with_signature("DD", t.complex);
    let tau = call_or_fail(&factor::QR_R_RAW, &[(&factors).into()], &opts, QR_FAILED)?.remove(0);
    let upper = |rows: usize| -> Result<NdArray> {
        as_dtype(&triu(&factors.i(s![Ellipsis, ..rows, ..])?, 0)?, &t.result)
    };
    let (gufunc, rows) = match mode {
        QrMode::R => return Ok(QrOutput::R(upper(m.min(n))?)),
        QrMode::Raw => {
            let h = as_dtype(&factors.swapaxes(-1, -2)?, &t.result)?;
            return Ok(QrOutput::Raw { h, tau: as_dtype(&tau, &t.result)? });
        }
        QrMode::Economic => return Ok(QrOutput::Economic(as_dtype(&factors, &t.result)?)),
        QrMode::Complete if m > n => (&factor::QR_COMPLETE, m),
        _ => (&factor::QR_REDUCED, m.min(n)),
    };
    let inputs = [(&factors).into(), (&tau).into()];
    let q = call_or_fail(gufunc, &inputs, &with_signature("DDD", t.complex), QR_FAILED)?;
    Ok(QrOutput::Qr(QRResult { q: as_dtype(&q[0], &t.result)?, r: upper(rows)? }))
}

// --- Products of several matrices --------------------------------------------------------------

/// Options of [`multi_dot_with`].
#[derive(Clone, Debug, Default)]
pub struct MultiDotOpts {
    /// Array for the result, as for `np.dot`. It has two dimensions if there are more than
    /// two operands.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// The product of two or more arrays, multiplied in the order that takes the least work:
/// `np.linalg.multi_dot(arrays)`.
///
/// All have to be matrices; only the first one and the last one can also be vectors.
pub fn multi_dot<A: Borrow<NdArray>>(arrays: &[A]) -> Result<NdArray> {
    multi_dot_with(arrays, &MultiDotOpts::default())
}

/// `np.linalg.multi_dot(arrays, out=out)`
pub fn multi_dot_with<A: Borrow<NdArray>>(arrays: &[A], opts: &MultiDotOpts) -> Result<NdArray> {
    let arrays: Vec<NdArray> = arrays.iter().map(|a| a.borrow().clone()).collect();
    multiply_all(arrays, opts)
}

fn multiply_all(mut arrays: Vec<NdArray>, opts: &MultiDotOpts) -> Result<NdArray> {
    let into = DotOpts { out: opts.out.clone(), ..Default::default() };
    let last = match arrays.len() {
        0 | 1 => bail!(Value, "Expecting at least two arrays."),
        2 => return dot_with(&arrays[0], &arrays[1], &into),
        n => n - 1,
    };
    let row = arrays[0].ndim() == 1;
    let column = arrays[last].ndim() == 1;
    if row {
        arrays[0] = atleast_2d(&arrays[0]);
    }
    if column {
        arrays[last] = atleast_2d(&arrays[last]).t();
    }
    for a in &arrays {
        if a.ndim() != 2 {
            bail!(LinAlg, "{}-dimensional array given. Array must be two-dimensional", a.ndim());
        }
    }
    let result = if let [a, b, c] = &arrays[..] {
        multiply_three(a, b, c, &into)?
    } else {
        let order = matrix_chain_order(&arrays);
        multiply_range(&arrays, &order, 0, last, &into)?
    };
    match (row, column) {
        (true, true) => result.i(s![0, 0]),
        (false, false) => Ok(result),
        _ => result.ravel(),
    }
}

/// `_multi_dot_three`
fn multiply_three(a: &NdArray, b: &NdArray, c: &NdArray, into: &DotOpts) -> Result<NdArray> {
    let (a0, a1) = (a.shape()[0], a.shape()[1]);
    let (c0, c1) = (c.shape()[0], c.shape()[1]);
    // The sums of two sizes do not overflow, and only empty arrays have products of three that
    // are larger than any `u128`.
    let cost = |x: usize, y: usize, z: usize| {
        (x as u128).saturating_mul(y as u128).saturating_mul(z as u128)
    };
    if cost(a0, c0, a1 + c1) < cost(a1, c1, a0 + c0) {
        dot_with(dot(a, b)?, c, into)
    } else {
        dot_with(a, dot(b, c)?, into)
    }
}

/// The best order to multiply matrices (`_multi_dot_matrix_chain_order`), found with dynamic
/// programming.
#[derive(Clone, Debug)]
pub struct ChainOrder {
    /// Number of matrices.
    pub len: usize,
    /// `splits[i * len + j]` for `i < j`: the product of the matrices `i..=j` is that of the
    /// products of `i..=k` and `k + 1..=j`, where `k` is this number.
    pub splits: Vec<usize>,
    /// `costs[i * len + j]`: the multiplications that the product of the matrices `i..=j` takes.
    pub costs: Vec<f64>,
}

/// The order in which [`multi_dot`] multiplies more than three matrices, all of which must have two
/// dimensions.
#[doc(hidden)]
pub fn matrix_chain_order(arrays: &[NdArray]) -> ChainOrder {
    let n = arrays.len();
    let sizes: Vec<usize> =
        arrays.iter().map(|a| a.shape()[0]).chain(arrays.last().map(|a| a.shape()[1])).collect();
    let mut order = ChainOrder { len: n, splits: vec![0; n * n], costs: vec![0.0; n * n] };
    // Exact like Python's, but for sizes that only empty arrays can have.
    let product = |i: usize, j: usize, k: usize| {
        let two = sizes[i] as u128 * sizes[j] as u128;
        two.checked_mul(sizes[k] as u128).map_or(two as f64 * sizes[k] as f64, |p| p as f64)
    };
    for distance in 1..n {
        for i in 0..n - distance {
            let j = i + distance;
            let mut best = f64::INFINITY;
            for k in i..j {
                let cost = order.costs[i * n + k]
                    + order.costs[(k + 1) * n + j]
                    + product(i, k + 1, j + 1);
                if cost < best {
                    best = cost;
                    order.splits[i * n + j] = k;
                }
            }
            order.costs[i * n + j] = best;
        }
    }
    order
}

/// `_multi_dot`: the product of the matrices `i..=j`.
fn multiply_range(
    arrays: &[NdArray],
    order: &ChainOrder,
    i: usize,
    j: usize,
    into: &DotOpts,
) -> Result<NdArray> {
    if i == j {
        return Ok(arrays[i].clone());
    }
    let split = order.splits[i * order.len + j];
    let new = DotOpts::default();
    let left = multiply_range(arrays, order, i, split, &new)?;
    dot_with(left, multiply_range(arrays, order, split + 1, j, &new)?, into)
}

// --- The array API's versions of functions of the main namespace -------------------------------

/// All products of an element of `x1` and one of `x2`, both of which must have one dimension:
/// `np.linalg.outer(x1, x2)`.
pub fn outer(x1: &NdArray, x2: &NdArray) -> Result<NdArray> {
    if x1.ndim() != 1 || x2.ndim() != 1 {
        bail!(
            Value,
            "Input arrays must be one-dimensional, but they are x1.ndim={} and x2.ndim={}.",
            x1.ndim(),
            x2.ndim()
        );
    }
    products::outer(x1, x2)
}

/// Options of [`cross_with`].
#[derive(Clone, Debug)]
pub struct CrossOpts {
    /// The axis with the three components of the vectors, by default the last one.
    pub axis: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CrossOpts {
    fn default() -> Self {
        CrossOpts { axis: -1, __more: () }
    }
}

/// Cross product of vectors with three components: `np.linalg.cross(x1, x2)`.
pub fn cross(x1: impl Into<Operand>, x2: impl Into<Operand>) -> Result<NdArray> {
    cross_with(x1, x2, &CrossOpts::default())
}

/// `np.linalg.cross(x1, x2, axis=axis)`
pub fn cross_with(
    x1: impl Into<Operand>,
    x2: impl Into<Operand>,
    opts: &CrossOpts,
) -> Result<NdArray> {
    let opts = products::CrossOpts { axis: Some(opts.axis), ..Default::default() };
    products::cross_with(x1, x2, &opts)
}

/// Matrix product: `np.linalg.matmul(x1, x2)`.
pub fn matmul(x1: impl Into<Operand>, x2: impl Into<Operand>) -> Result<NdArray> {
    umath::matmul(x1, x2)
}

/// Options of [`vecdot_with`].
#[derive(Clone, Debug)]
pub struct VecdotOpts {
    /// The axis over which to sum, by default the last one.
    pub axis: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for VecdotOpts {
    fn default() -> Self {
        VecdotOpts { axis: -1, __more: () }
    }
}

/// Dot product of vectors, with the conjugate of `x1`: `np.linalg.vecdot(x1, x2)`.
pub fn vecdot(x1: impl Into<Operand>, x2: impl Into<Operand>) -> Result<NdArray> {
    vecdot_with(x1, x2, &VecdotOpts::default())
}

/// `np.linalg.vecdot(x1, x2, axis=axis)`
pub fn vecdot_with(
    x1: impl Into<Operand>,
    x2: impl Into<Operand>,
    opts: &VecdotOpts,
) -> Result<NdArray> {
    let opts = UFuncOpts { axis: Some(opts.axis), ..Default::default() };
    let mut outputs = ufuncs::VECDOT.call_with(&[x1.into(), x2.into()], &opts)?;
    Ok(outputs.remove(0))
}

/// Sum of products over some axes: `np.linalg.tensordot(x1, x2, axes=axes)`. NumPy's default for
/// `axes` is 2.
pub fn tensordot(
    x1: impl Into<Operand>,
    x2: impl Into<Operand>,
    axes: impl Into<TensordotAxes>,
) -> Result<NdArray> {
    products::tensordot(x1, x2, axes)
}

/// Exchange the last two axes; the result is a view: `np.linalg.matrix_transpose(x)`.
pub fn matrix_transpose(x: &NdArray) -> Result<NdArray> {
    array::matrix_transpose(x)
}

/// Options of [`diagonal_with`].
#[derive(Clone, Debug, Default)]
pub struct DiagonalOpts {
    /// Distance from the main diagonal; positive ones are above it.
    pub offset: isize,
    #[doc(hidden)]
    pub __more: (),
}

/// The main diagonal of a matrix, or of each matrix of a stack: `np.linalg.diagonal(x)`.
pub fn diagonal(x: &NdArray) -> Result<NdArray> {
    diagonal_with(x, &DiagonalOpts::default())
}

/// `np.linalg.diagonal(x, offset=offset)`
pub fn diagonal_with(x: &NdArray, opts: &DiagonalOpts) -> Result<NdArray> {
    x.diagonal_with(&rustynumpy_core::index::funcs::DiagonalOpts {
        offset: opts.offset,
        axis1: -2,
        axis2: -1,
        ..Default::default()
    })
}

/// Options of [`trace_with`].
#[derive(Clone, Debug, Default)]
pub struct TraceOpts {
    /// Distance from the main diagonal; positive ones are above it.
    pub offset: isize,
    /// Dtype to compute with and of the result, as for `np.sum`.
    pub dtype: Option<TypeArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// Sum of the diagonal of a matrix, or of each matrix of a stack: `np.linalg.trace(x)`.
pub fn trace(x: &NdArray) -> Result<NdArray> {
    trace_with(x, &TraceOpts::default())
}

/// `np.linalg.trace(x, offset=offset, dtype=dtype)`
pub fn trace_with(x: &NdArray, opts: &TraceOpts) -> Result<NdArray> {
    x.trace_with(&rustynumpy_core::reductions::TraceOpts {
        offset: opts.offset,
        axis1: -2,
        axis2: -1,
        dtype: opts.dtype.clone(),
        ..Default::default()
    })
}
