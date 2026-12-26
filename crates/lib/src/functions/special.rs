//! `angle`, `sinc`, the Bessel function `i0` and window functions.

use std::f64::consts::PI;

use rustynumpy_core::create::{IntoArray, arange, asanyarray};
use rustynumpy_core::dtype::{info::finfo, promote_types};
use rustynumpy_core::index::funcs::where_;
use rustynumpy_core::object::runtime;
use rustynumpy_core::{DType, NdArray, Operand, Result, Scalar, bail, ufuncs, umath};

use super::pieces::{Piece, piecewise};
use crate::number::{add, div, mul, sub, truth};

/// Options of [`angle_with`].
#[derive(Clone, Debug, Default)]
pub struct AngleOpts {
    /// The result is in degrees instead of radians.
    pub deg: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Angle of complex numbers in the interval (-pi, pi]: `np.angle(z)`.
///
/// ```
/// use rustynumpy_core::c128;
/// use rustynumpy_lib::functions::angle;
/// let a = angle([c128::new(1.0, 0.0), c128::new(0.0, 1.0)])?;
/// assert_eq!(a.to_vec::<f64>()?, [0.0, std::f64::consts::FRAC_PI_2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn angle(z: impl IntoArray) -> Result<NdArray> {
    angle_with(z, &AngleOpts::default())
}

/// `np.angle(z, deg)`
pub fn angle_with(z: impl IntoArray, opts: &AngleOpts) -> Result<NdArray> {
    let z = asanyarray(z)?;
    let a = if z.dtype().num().is_complex() {
        umath::arctan2(z.imag()?, z.real()?)?
    } else {
        umath::arctan2(0, z)?
    };
    const DEGREES: f64 = 180.0 / PI;
    match opts.deg {
        false => {}
        true if a.ndim() == 0 => return mul(a, DEGREES)?.to_array(),
        true => ufuncs::MULTIPLY.call_into([(&a).into(), DEGREES.into()], &a)?,
    }
    Ok(a)
}

/// `sin(pi x) / (pi x)`, and 1 at zero: `np.sinc(x)`.
pub fn sinc(x: impl IntoArray) -> Result<NdArray> {
    let x = umath::multiply(PI, asanyarray(x)?)?;
    if x.ndim() == 0 && x.dtype().kind() == 'O' {
        // NumPy has a plain object here.
        if let Scalar::Object(object) = x.to_scalar()? {
            let name = runtime().type_name(&object);
            bail!(Attribute, "'{name}' object has no attribute 'dtype'");
        }
    }
    let dtype = x.dtype();
    let eps = if dtype.kind() == 'f' {
        NdArray::from_elem(finfo(dtype)?.eps).astype(dtype.to_native())?.into()
    } else {
        Operand::from(1e-20)
    };
    let y = where_(&x, &x, eps)?;
    umath::divide(umath::sin(&y)?, &y)
}

const I0_A: [f64; 30] = [
    -4.41534164647933937950e-18,
    3.33079451882223809783e-17,
    -2.43127984654795469359e-16,
    1.71539128555513303061e-15,
    -1.16853328779934516808e-14,
    7.67618549860493561688e-14,
    -4.85644678311192946090e-13,
    2.95505266312963983461e-12,
    -1.72682629144155570723e-11,
    9.67580903537323691224e-11,
    -5.18979560163526290666e-10,
    2.65982372468238665035e-9,
    -1.30002500998624804212e-8,
    6.04699502254191894932e-8,
    -2.67079385394061173391e-7,
    1.11738753912010371815e-6,
    -4.41673835845875056359e-6,
    1.64484480707288970893e-5,
    -5.75419501008210370398e-5,
    1.88502885095841655729e-4,
    -5.76375574538582365885e-4,
    1.63947561694133579842e-3,
    -4.32430999505057594430e-3,
    1.05464603945949983183e-2,
    -2.37374148058994688156e-2,
    4.93052842396707084878e-2,
    -9.49010970480476444210e-2,
    1.71620901522208775349e-1,
    -3.04682672343198398683e-1,
    6.76795274409476084995e-1,
];

const I0_B: [f64; 25] = [
    -7.23318048787475395456e-18,
    -4.83050448594418207126e-18,
    4.46562142029675999901e-17,
    3.46122286769746109310e-17,
    -2.82762398051658348494e-16,
    -3.42548561967721913462e-16,
    1.77256013305652638360e-15,
    3.81168066935262242075e-15,
    -9.55484669882830764870e-15,
    -4.15056934728722208663e-14,
    1.54008621752140982691e-14,
    3.85277838274214270114e-13,
    7.18012445138366623367e-13,
    -1.79417853150680611778e-12,
    -1.32158118404477131188e-11,
    -3.14991652796324136454e-11,
    1.18891471078464383424e-11,
    4.94060238822496958910e-10,
    3.39623202570838634515e-9,
    2.26666899049817806459e-8,
    2.04891858946906374183e-7,
    2.89137052083475648297e-6,
    6.88975834691682398426e-5,
    3.36911647825569408990e-3,
    8.04490411014108831608e-1,
];

/// `_chbevl`: a sum of Chebyshev polynomials.
fn chebyshev(x: &NdArray, coefficients: &[f64]) -> Result<Operand> {
    let mut b0 = Operand::from(coefficients[0]);
    let mut b1 = Operand::from(0.0);
    let mut b2 = b1.clone();
    for &c in &coefficients[1..] {
        b2 = b1;
        b1 = b0;
        b0 = add(sub(mul(x, &b1)?, &b2)?, c)?;
    }
    mul(0.5, sub(b0, b2)?)
}

/// Modified Bessel function of the first kind and order 0: `np.i0(x)`.
///
/// ```
/// use rustynumpy_lib::functions::i0;
/// assert_eq!(i0(0.0)?.item::<f64>()?, 1.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn i0(x: impl IntoArray) -> Result<NdArray> {
    let mut x = asanyarray(x)?;
    match x.dtype().kind() {
        'c' => bail!(Type, "i0 not supported for complex values"),
        'f' => {}
        _ => x = x.astype(DType::F64)?,
    }
    let x = umath::absolute(x)?;
    let small = |x: &NdArray| {
        let series = chebyshev(&umath::subtract(umath::divide(x, 2.0)?, 2)?, &I0_A)?;
        umath::multiply(umath::exp(x)?, series)
    };
    let large = |x: &NdArray| {
        let series = chebyshev(&umath::subtract(umath::divide(32.0, x)?, 2.0)?, &I0_B)?;
        umath::divide(umath::multiply(umath::exp(x)?, series)?, umath::sqrt(x)?)
    };
    piecewise(&x, vec![x.le(8.0)?], &[Piece::func(small), Piece::func(large)])
}

/// The first number after 0.0 in `np.array([0.0, m, ..])`: at least `float64`.
fn at_least_double(values: &[&Operand]) -> Result<Vec<NdArray>> {
    if values.iter().any(|v| !v.shape().is_empty()) {
        bail!(
            Value,
            "setting an array element with a sequence. The requested array has an inhomogeneous \
             shape after 1 dimensions. The detected shape was ({},) + inhomogeneous part.",
            values.len() + 1
        );
    }
    let arrays: Vec<NdArray> = values.iter().map(|v| v.to_array()).collect::<Result<_>>()?;
    let mut dtype = DType::F64;
    for a in &arrays {
        dtype = promote_types(&dtype, a.dtype())?;
    }
    arrays.iter().map(|a| a.astype(&dtype)).collect()
}

/// The window of `m` points that `shape` makes of the numbers `1 - m, 3 - m, .., m - 1` and
/// of `m - 1`.
fn window(m: Operand, shape: impl FnOnce(NdArray, Operand) -> Result<NdArray>) -> Result<NdArray> {
    let m = at_least_double(&[&m])?.remove(0);
    if let kind @ ('S' | 'U') = m.dtype().kind() {
        let name = if kind == 'S' { "bytes_" } else { "str_" };
        bail!(Type, "'<' not supported between instances of 'numpy.{name}' and 'int'");
    }
    if truth(&m.lt(1)?.into())? {
        return NdArray::zeros(0, m.dtype());
    }
    if truth(&m.eq(1)?.into())? {
        return rustynumpy_core::create::ones(1, m.dtype());
    }
    shape(arange(sub(1, &m)?, &m, 2)?, sub(&m, 1)?)
}

/// `cos(factor * n / width)`
fn cosine(factor: f64, n: &NdArray, width: &Operand) -> Result<NdArray> {
    umath::cos(umath::divide(umath::multiply(factor, n)?, width)?)
}

/// Blackman window of `m` points: `np.blackman(m)`.
pub fn blackman(m: impl Into<Operand>) -> Result<NdArray> {
    window(m.into(), |n, width| {
        let first = umath::add(0.42, umath::multiply(0.5, cosine(PI, &n, &width)?)?)?;
        umath::add(first, umath::multiply(0.08, cosine(2.0 * PI, &n, &width)?)?)
    })
}

/// Triangular window of `m` points that ends at zero: `np.bartlett(m)`.
pub fn bartlett(m: impl Into<Operand>) -> Result<NdArray> {
    window(m.into(), |n, width| {
        let ratio = umath::divide(&n, &width)?;
        where_(umath::less_equal(&n, 0)?, umath::add(1, &ratio)?, umath::subtract(1, &ratio)?)
    })
}

/// Hanning window of `m` points: `np.hanning(m)`.
///
/// ```
/// use rustynumpy_lib::functions::hanning;
/// assert_eq!(hanning(3)?.to_vec::<f64>()?, [0.0, 1.0, 0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn hanning(m: impl Into<Operand>) -> Result<NdArray> {
    window(m.into(), |n, width| umath::add(0.5, umath::multiply(0.5, cosine(PI, &n, &width)?)?))
}

/// Hamming window of `m` points: `np.hamming(m)`.
pub fn hamming(m: impl Into<Operand>) -> Result<NdArray> {
    window(m.into(), |n, width| umath::add(0.54, umath::multiply(0.46, cosine(PI, &n, &width)?)?))
}

/// Kaiser window of `m` points with the shape parameter `beta`: `np.kaiser(m, beta)`.
pub fn kaiser(m: impl Into<Operand>, beta: impl Into<Operand>) -> Result<NdArray> {
    let values = at_least_double(&[&m.into(), &beta.into()])?;
    let (m, beta) = (&values[0], &values[1]);
    if truth(&m.eq(1)?.into())? {
        return rustynumpy_core::create::ones(1, m.dtype());
    }
    let center = || div(sub(m, 1)?, 2.0);
    if m.dtype().kind() == 'O' {
        // `arange(0, None)` is not an error, but this.
        center()?;
    }
    let n = arange(0, m, 1)?;
    let alpha = center()?;
    let position = umath::divide(umath::subtract(n, &alpha)?, &alpha)?;
    let root = umath::sqrt(umath::subtract(1, umath::square(position)?)?)?;
    umath::divide(i0(umath::multiply(beta, root)?)?, i0(beta)?)
}
