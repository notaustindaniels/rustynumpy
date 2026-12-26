//! `norm`, `vector_norm`, `matrix_norm`, `cond` and `matrix_rank` (`linalg/_linalg.py`).

use rustynumpy_core::args::{normalize_axis_index, normalize_axis_tuple};
use rustynumpy_core::array::{NdArray, moveaxis};
use rustynumpy_core::create::{Nested, asarray};
use rustynumpy_core::dtype::{DTypeClass, TypeArg};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::errstate;
use rustynumpy_core::index::funcs::{CountNonzeroOpts, count_nonzero_with};
use rustynumpy_core::object::runtime;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::reductions::{MaxOpts, SumOpts};
use rustynumpy_core::ufunc::{Initial, ReduceOpts, UFunc, UFuncOpts};
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::{Axis, DType, Ellipsis, Operand, Order, Result, Scalar, TypeNum, bail, s};

use crate::basic::{CommonType, as_dtype, require_stacked_square, with_signature};
use crate::gufuncs::factor;
use crate::spectral::{conjugate, default_rtol, is_empty_2d, singular_values, with_new_axis};

/// Which norm to compute: the argument `ord` of [`norm_with`] and `p` of [`cond_with`].
///
/// For the axes of a vector `x` a number `p` means `sum(abs(x)**p)**(1/p)`, with the limits
/// `max(abs(x))` for infinity, `min(abs(x))` for negative infinity, and the number of elements that
/// are not zero for 0. For the axes of a matrix, 1 and infinity are the largest sum of absolute
/// values of a column or a row, and 2 is the largest singular value; -1, `-inf` and -2 are the
/// smallest ones.
///
/// Numbers, arrays without dimensions, and strings convert to this type.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum NormOrd {
    /// `None`: the square root of the sum of the squares of all absolute values.
    #[default]
    None,
    /// `'fro'` or `'f'`: the same, but only for matrices.
    Fro,
    /// `'nuc'`: the sum of the singular values, only for matrices.
    Nuc,
    /// Any other string, which the functions reject.
    Other(String),
    /// A number.
    Value(Operand),
}

impl From<&str> for NormOrd {
    fn from(name: &str) -> NormOrd {
        match name {
            "fro" => NormOrd::Fro,
            "nuc" => NormOrd::Nuc,
            _ => NormOrd::Other(name.to_owned()),
        }
    }
}
macro_rules! numbers {
    ($($t:ty)*) => {$(
        impl From<$t> for NormOrd {
            fn from(value: $t) -> NormOrd { NormOrd::Value(value.into()) }
        }
    )*};
}
numbers! { i32 i64 isize usize f64 f32 Operand NdArray &NdArray }

/// The orders with a formula of their own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Special {
    None,
    /// `'f'` and `'fro'`
    Fro,
    Nuc,
    Inf,
    NegInf,
    Zero,
    One,
    MinusOne,
    Two,
    MinusTwo,
}

const NUMBERS: [(f64, Special); 7] = [
    (f64::INFINITY, Special::Inf),
    (f64::NEG_INFINITY, Special::NegInf),
    (0.0, Special::Zero),
    (1.0, Special::One),
    (-1.0, Special::MinusOne),
    (2.0, Special::Two),
    (-2.0, Special::MinusTwo),
];

impl NormOrd {
    /// `None` for all other strings and numbers. An array with several elements is an error, as its
    /// comparison with a number has no truth value.
    fn special(&self) -> Result<Option<Special>> {
        let value = match self {
            NormOrd::None => return Ok(Some(Special::None)),
            NormOrd::Fro => return Ok(Some(Special::Fro)),
            NormOrd::Nuc => return Ok(Some(Special::Nuc)),
            NormOrd::Other(name) => return Ok((name == "f").then_some(Special::Fro)),
            NormOrd::Value(value) => value,
        };
        let find = |x: f64| NUMBERS.iter().find(|(number, _)| *number == x).map(|(_, s)| *s);
        match value {
            Operand::Weak(WeakScalar::Int(n)) => {
                Ok(n.as_i64().filter(|n| n.unsigned_abs() <= 2).and_then(|n| find(n as f64)))
            }
            Operand::Weak(WeakScalar::Float(x)) => Ok(find(*x)),
            Operand::Weak(WeakScalar::Complex(z)) if z.im == 0.0 => Ok(find(z.re)),
            Operand::Weak(WeakScalar::Complex(_)) => Ok(None),
            Operand::Array(a) => {
                for (number, special) in NUMBERS {
                    if truth_value(&a.eq(number)?)? {
                        return Ok(Some(special));
                    }
                }
                Ok(None)
            }
        }
    }

    /// The string as the caller has written it.
    fn name(&self) -> Option<&str> {
        match self {
            NormOrd::Fro => Some("fro"),
            NormOrd::Nuc => Some("nuc"),
            NormOrd::Other(name) => Some(name),
            NormOrd::None | NormOrd::Value(_) => None,
        }
    }
}

/// What Python has when an array without dimensions is a scalar: the element of an array of objects
/// is that object, which becomes an array of its own type.
fn as_scalar(a: NdArray) -> Result<NdArray> {
    if a.ndim() == 0
        && a.dtype().num() == TypeNum::Object
        && let Scalar::Object(object) = a.to_scalar()?
    {
        return asarray(Nested::from_object(&object)?);
    }
    Ok(a)
}

/// Fail where NumPy needs an attribute of a result that is a Python object.
fn require_attribute(a: &NdArray, name: &str) -> Result<()> {
    if a.ndim() == 0
        && a.dtype().num() == TypeNum::Object
        && let Scalar::Object(object) = a.to_scalar()?
        && runtime().get_attr(&object, name)?.is_none()
    {
        let kind = runtime().type_name(&object);
        bail!(Attribute, "'{kind}' object has no attribute '{name}'");
    }
    Ok(())
}

/// Arithmetic of NumPy scalars, whose floating point errors have names of their own.
fn scalar_arithmetic(ufunc: &UFunc, name: &str, a: &NdArray, b: &NdArray) -> Result<NdArray> {
    let (r, flags) = ufunc.call_status(&[a.into(), b.into()], &UFuncOpts::default())?;
    errstate::report(name, flags)?;
    Ok(r[0].clone())
}

/// `add.reduce(a, axis=axis, keepdims=keepdims)`
fn add_reduce(a: &NdArray, axis: Axis, keepdims: bool) -> Result<NdArray> {
    ufuncs::ADD.reduce_with(a, &ReduceOpts { axis, keepdims, ..Default::default() })
}

/// `(x.conj() * x).real`
fn squared_modulus(x: &NdArray) -> Result<NdArray> {
    umath::multiply(conjugate(x)?, x)?.real()
}

/// Options of [`norm_with`].
#[derive(Clone, Debug, Default)]
pub struct NormOpts {
    /// Which norm, see [`NormOrd`].
    pub ord: NormOrd,
    /// One axis for the norms of vectors, or two for those of matrices: first the one that counts
    /// the rows, then the one that counts the columns. Without, `x` must have one or two
    /// dimensions, unless `ord` is `None` as well.
    pub axis: Axis,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// The square root of the sum of the squares of all absolute values: `np.linalg.norm(x)`. See
/// [`norm_with`] for other norms.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::norms::{NormOpts, norm, norm_with};
/// let a = array([[3.0, 0.0], [0.0, -4.0]])?;
/// assert_eq!(norm(&a)?.item::<f64>()?, 5.0);
/// let largest = NormOpts { ord: 1.into(), axis: 0.into(), ..Default::default() };
/// assert_eq!(norm_with(&a, &largest)?.to_vec::<f64>()?, [3.0, 4.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn norm(x: &NdArray) -> Result<NdArray> {
    norm_with(x, &NormOpts::default())
}

/// `np.linalg.norm(x, ord, axis, keepdims)`: norms of vectors or matrices, see [`NormOrd`].
///
/// An order that vectors or matrices do not have is a `ValueError`.
pub fn norm_with(x: &NdArray, opts: &NormOpts) -> Result<NdArray> {
    let NormOpts { ord, axis, keepdims, __more: () } = opts;
    let num = x.dtype().num();
    let x = &if num.is_float() || num.is_complex() || num == TypeNum::Object {
        x.clone()
    } else {
        x.astype(DType::F64)?
    };
    let nd = x.ndim();
    let axes = match axis {
        Axis::None => {
            let special = ord.special()?;
            if special == Some(Special::None)
                || special == Some(Special::Fro) && nd == 2
                || special == Some(Special::Two) && nd == 1
            {
                let r = norm_of_all(x)?;
                return if *keepdims { r.reshape(&vec![1usize; nd][..]) } else { Ok(r) };
            }
            (0..nd as isize).collect()
        }
        Axis::One(axis) => vec![*axis],
        Axis::Many(axes) => axes.to_vec(),
    };
    match axes[..] {
        [_] => vector_norms(x, ord, Axis::from(&axes[..]), *keepdims),
        [row, col] => {
            let r = matrix_norms(x, ord, row, col)?;
            if !keepdims {
                return Ok(r);
            }
            require_attribute(&r, "reshape")?;
            let mut shape = x.shape().to_vec();
            shape[normalize_axis_index(row, nd, None)?] = 1;
            shape[normalize_axis_index(col, nd, None)?] = 1;
            r.reshape(&shape[..])
        }
        _ => bail!(Value, "Improper number of dimensions to norm."),
    }
}

/// The norm without `ord` and `axis`.
fn norm_of_all(x: &NdArray) -> Result<NdArray> {
    let x = x.ravel_order(Order::K)?;
    let sum = if x.dtype().num().is_complex() {
        let (re, im) = (x.real()?, x.imag()?);
        scalar_arithmetic(&ufuncs::ADD, "scalar add", &re.dot(&re)?, &im.dot(&im)?)?
    } else {
        x.dot(&x)?
    };
    umath::sqrt(&as_scalar(sum)?)
}

/// `axis` holds one axis.
fn vector_norms(x: &NdArray, ord: &NormOrd, axis: Axis, keepdims: bool) -> Result<NdArray> {
    let special = ord.special()?;
    match special {
        Some(Special::Inf) => {
            let opts = MaxOpts { keepdims, initial: 0.into(), ..Default::default() };
            let sizes = umath::abs(x)?;
            require_attribute(&sizes, "max")?;
            sizes.max_with(axis, &opts)
        }
        Some(Special::NegInf) => {
            let sizes = umath::abs(x)?;
            require_attribute(&sizes, "min")?;
            sizes.min_with(axis, &MaxOpts { keepdims, ..Default::default() })
        }
        Some(Special::Zero) => {
            let real = x.real()?;
            require_attribute(&real, "dtype")?;
            let ones = x.ne(0)?.astype(real.dtype())?;
            ones.sum_with(axis, &SumOpts { keepdims, ..Default::default() })
        }
        Some(Special::One) => add_reduce(&umath::abs(x)?, axis, keepdims),
        Some(Special::None | Special::Two) => {
            umath::sqrt(&as_scalar(add_reduce(&squared_modulus(x)?, axis, keepdims)?)?)
        }
        _ => match ord {
            NormOrd::Value(p) => power_norms(x, p, axis, keepdims),
            _ => bail!(
                Value,
                "Invalid norm order '{}' for vectors",
                ord.name().expect("it is a string")
            ),
        },
    }
}

/// `sum(abs(x)**p)**(1/p)`
fn power_norms(x: &NdArray, p: &Operand, axis: Axis, keepdims: bool) -> Result<NdArray> {
    let mut powers = umath::abs(x)?;
    if x.ndim() > 0 {
        powers.pow_assign(p)?;
    } else {
        // `**=` makes a new scalar. There is no axis, so the sum fails anyway.
        powers = powers.pow(p)?;
    }
    let r = add_reduce(&powers, axis, keepdims)?;
    require_attribute(&r, "dtype")?;
    let class = TypeArg::Class(DTypeClass::from(r.dtype().num()));
    let opts =
        UFuncOpts { signature: [None, Some(class)].into_iter().collect(), ..Default::default() };
    let root = ufuncs::RECIPROCAL.call_with(std::slice::from_ref(p), &opts)?;
    let root = &root[0];
    if r.ndim() > 0 {
        r.pow_assign(root)?;
        Ok(r)
    } else if root.ndim() > 0 {
        umath::power(r, root)
    } else {
        scalar_arithmetic(&ufuncs::POWER, "scalar power", &r, root)
    }
}

fn matrix_norms(x: &NdArray, ord: &NormOrd, row: isize, col: isize) -> Result<NdArray> {
    let nd = x.ndim();
    let (axis_0, axis_1) =
        (normalize_axis_index(row, nd, None)?, normalize_axis_index(col, nd, None)?);
    if axis_0 == axis_1 {
        bail!(Value, "Duplicate axes given.");
    }
    let from_zero = MaxOpts { initial: 0.into(), ..Default::default() };
    let singular_values = || {
        let matrices = moveaxis(x, [axis_0 as isize, axis_1 as isize], [-2, -1])?;
        singular_values(&matrices, false)
    };
    // The sums of the absolute values along one axis, and the place of the other one in them.
    let sums = |along: usize, other: usize| -> Result<(NdArray, Axis)> {
        let sums = add_reduce(&umath::abs(x)?, Axis::One(along as isize), false)?;
        Ok((sums, Axis::One(other as isize - isize::from(other > along))))
    };
    match ord.special()? {
        Some(Special::Two) => singular_values()?.max_with(-1, &from_zero),
        Some(Special::MinusTwo) => singular_values()?
            .min_with(-1, &MaxOpts { initial: Initial::None, ..Default::default() }),
        Some(Special::One) => {
            let (sums, axis) = sums(axis_0, axis_1)?;
            sums.max_with(axis, &from_zero)
        }
        Some(Special::Inf) => {
            let (sums, axis) = sums(axis_1, axis_0)?;
            sums.max_with(axis, &from_zero)
        }
        Some(Special::MinusOne) => {
            let (sums, axis) = sums(axis_0, axis_1)?;
            sums.min(axis)
        }
        Some(Special::NegInf) => {
            let (sums, axis) = sums(axis_1, axis_0)?;
            sums.min(axis)
        }
        Some(Special::None | Special::Fro) => {
            let sum = add_reduce(&squared_modulus(x)?, Axis::from([row, col]), false)?;
            umath::sqrt(&as_scalar(sum)?)
        }
        Some(Special::Nuc) => {
            singular_values()?.sum_with(-1, &SumOpts { initial: 0.into(), ..Default::default() })
        }
        Some(Special::Zero) | None => bail!(Value, "Invalid norm order for matrices."),
    }
}

/// Options of [`matrix_norm_with`].
#[derive(Clone, Debug)]
pub struct MatrixNormOpts {
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// Which norm of matrices, by default `'fro'`. See [`NormOrd`].
    pub ord: NormOrd,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MatrixNormOpts {
    fn default() -> Self {
        MatrixNormOpts { keepdims: false, ord: NormOrd::Fro, __more: () }
    }
}

/// The Frobenius norm of a matrix, or of each matrix of a stack: `np.linalg.matrix_norm(x)`.
pub fn matrix_norm(x: &NdArray) -> Result<NdArray> {
    matrix_norm_with(x, &MatrixNormOpts::default())
}

/// `np.linalg.matrix_norm(x, keepdims=keepdims, ord=ord)`
pub fn matrix_norm_with(x: &NdArray, opts: &MatrixNormOpts) -> Result<NdArray> {
    let MatrixNormOpts { keepdims, ord, __more: () } = opts;
    let opts =
        NormOpts { ord: ord.clone(), axis: [-2, -1].into(), keepdims: *keepdims, __more: () };
    norm_with(x, &opts)
}

/// Options of [`vector_norm_with`].
#[derive(Clone, Debug)]
pub struct VectorNormOpts {
    /// The axes whose elements form a vector; all of them by default.
    pub axis: Axis,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// Which norm of vectors, by default 2. See [`NormOrd`].
    pub ord: NormOrd,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for VectorNormOpts {
    fn default() -> Self {
        VectorNormOpts { axis: Axis::None, keepdims: false, ord: 2.into(), __more: () }
    }
}

/// The Euclidean norm of all elements of an array: `np.linalg.vector_norm(x)`.
pub fn vector_norm(x: &NdArray) -> Result<NdArray> {
    vector_norm_with(x, &VectorNormOpts::default())
}

/// `np.linalg.vector_norm(x, axis=axis, keepdims=keepdims, ord=ord)`
pub fn vector_norm_with(x: &NdArray, opts: &VectorNormOpts) -> Result<NdArray> {
    let VectorNormOpts { axis, keepdims, ord, __more: () } = opts;
    let nd = x.ndim();
    let (vectors, along) = match axis {
        Axis::None => (x.ravel()?, 0),
        Axis::Many(axes) => {
            let first = normalize_axis_tuple(axes, nd, None, false)?;
            let rest: Vec<usize> = (0..nd).filter(|i| !first.contains(i)).collect();
            let mut shape = vec![first.iter().map(|&i| x.shape()[i]).product::<usize>()];
            shape.extend(rest.iter().map(|&i| x.shape()[i]));
            let order: Vec<isize> = first.iter().chain(&rest).map(|&i| i as isize).collect();
            (x.transpose(&order[..])?.reshape(&shape[..])?, 0)
        }
        Axis::One(axis) => (x.clone(), *axis),
    };
    let r = norm_with(
        &vectors,
        &NormOpts { ord: ord.clone(), axis: along.into(), ..Default::default() },
    )?;
    if !keepdims {
        return Ok(r);
    }
    let mut shape = x.shape().to_vec();
    for i in axis.resolve(nd)? {
        shape[i] = 1;
    }
    require_attribute(&r, "reshape")?;
    r.reshape(&shape[..])
}

/// Options of [`cond_with`].
#[derive(Clone, Debug, Default)]
pub struct CondOpts {
    /// The norm: `None` and 2 for the ratio of the largest and the smallest singular value, -2 for
    /// its inverse, or 1, -1, infinity, negative infinity, `'fro'` or `'nuc'`.
    pub p: NormOrd,
    #[doc(hidden)]
    pub __more: (),
}

/// The condition number of a matrix, or of each matrix of a stack: `np.linalg.cond(x)`. It is
/// infinite if a matrix is singular.
pub fn cond(x: &NdArray) -> Result<NdArray> {
    cond_with(x, &CondOpts::default())
}

/// `np.linalg.cond(x, p)`: the norm of the matrix times that of its inverse, see [`NormOrd`].
///
/// Without `p`, or with 2 or -2, a matrix need not be square.
pub fn cond_with(x: &NdArray, opts: &CondOpts) -> Result<NdArray> {
    let p = &opts.p;
    if is_empty_2d(x) {
        bail!(LinAlg, "cond is not defined on empty arrays");
    }
    if let NormOrd::Value(Operand::Array(p)) = p
        && p.ndim() > 0
    {
        bail!(Type, "unhashable type: 'numpy.ndarray'");
    }
    let r = match p.special()? {
        special @ Some(Special::None | Special::Two | Special::MinusTwo) => {
            let s = singular_values(x, false)?;
            let (largest, smallest) = (s.i(s![Ellipsis, 0])?, s.i(s![Ellipsis, -1])?);
            errstate::ignoring(errstate::ALL, || {
                if special == Some(Special::MinusTwo) {
                    umath::divide(smallest, largest)
                } else {
                    umath::divide(largest, smallest)
                }
            })?
        }
        _ => {
            require_stacked_square(x)?;
            let t = CommonType::of(&[x])?;
            let r = errstate::ignoring(errstate::ALL, || {
                // The inverse of a singular matrix is NaN.
                let inverse =
                    factor::INV.call_with(&[x.into()], &with_signature("DD", t.complex))?;
                let axis = Axis::from([-2, -1]);
                let opts = NormOpts { ord: p.clone(), axis, ..Default::default() };
                umath::multiply(norm_with(x, &opts)?, norm_with(&inverse[0], &opts)?)
            })?;
            as_dtype(&r, &t.real_result())?
        }
    };
    // NaN becomes infinity, unless the matrix has a NaN itself.
    let mask = umath::isnan(&r)?;
    if truth_value(&mask.any(None)?)? {
        let in_matrix = umath::isnan(x)?.any([-2, -1])?;
        let mask = umath::bitwise_and(mask, umath::invert(in_matrix)?)?;
        r.set_i(mask, f64::INFINITY)?;
    }
    Ok(r)
}

/// Options of [`matrix_rank_with`].
#[derive(Clone, Debug, Default)]
pub struct MatrixRankOpts {
    /// Singular values up to this count as zero: a number, or one for each matrix.
    pub tol: Option<Operand>,
    /// The matrices are symmetric or Hermitian. This is faster; only the lower triangles are used.
    pub hermitian: bool,
    /// The same relative to the largest singular value. The default is the spacing of the numbers at
    /// 1 times the larger dimension of the matrices.
    pub rtol: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

/// The rank of a matrix, or of each matrix of a stack, as `int64`: `np.linalg.matrix_rank(a)`.
///
/// It is the number of singular values that are not negligible. An array with fewer than two
/// dimensions has the rank 0 if all elements are zero, else 1.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_linalg::norms::matrix_rank;
/// assert_eq!(matrix_rank(&array([[1.0, 2.0], [2.0, 4.0]])?)?.item::<i64>()?, 1);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn matrix_rank(a: &NdArray) -> Result<NdArray> {
    matrix_rank_with(a, &MatrixRankOpts::default())
}

/// `np.linalg.matrix_rank(a, tol, hermitian, rtol=rtol)`
pub fn matrix_rank_with(a: &NdArray, opts: &MatrixRankOpts) -> Result<NdArray> {
    if opts.rtol.is_some() && opts.tol.is_some() {
        bail!(Value, "`tol` and `rtol` can't be both set.");
    }
    if a.ndim() < 2 {
        let all_zero = truth_value(&a.eq(0)?.all(None)?)?;
        return Ok(NdArray::from_elem(i64::from(!all_zero)));
    }
    let s = singular_values(a, opts.hermitian)?;
    let tol = match &opts.tol {
        Some(tol) => with_new_axis(tol)?,
        None => {
            let rtol = match &opts.rtol {
                Some(rtol) => with_new_axis(rtol)?,
                None => default_rtol(a, s.dtype())?,
            };
            let from_zero = MaxOpts { keepdims: true, initial: 0.into(), ..Default::default() };
            umath::multiply(s.max_with(-1, &from_zero)?, rtol)?
        }
    };
    count_nonzero_with(&s.gt(tol)?, &CountNonzeroOpts { axis: (-1).into(), ..Default::default() })
}
