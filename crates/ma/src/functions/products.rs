//! Products of vectors and matrices, shifts of bits, and comparisons of whole arrays (`dot`,
//! `inner`, `correlate`, `allclose` and their neighbours in `ma/core.py`).

use rustynumpy_core::args::normalize_axis_tuple;
use rustynumpy_core::create::{self, Nested};
use rustynumpy_core::dtype::{ResultArg, result_type};
use rustynumpy_core::linear::products::{
    self, CorrelateMode, CorrelateOpts, DotOpts, convolve_with as np_convolve,
    correlate_with as np_correlate,
};
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::reductions::AnyOpts;
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{DType, NdArray, Operand, Result, bail, ufuncs, umath};

use super::args::{MaOut, any, data_of, filled_default_of, filled_of, not, type_name, viewed};
use super::ufuncs::{self as masked};
use super::wrap::apply;
use crate::array::{MaskedArrayOpts, masked_array, masked_array_with};
use crate::masks::{Mask, getmaskarray, make_mask, mask_or, or_into};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`dot_with`].
#[derive(Clone, Debug, Default)]
pub struct MaDotOpts {
    /// Mask every element of the result that has a masked element in its row or column. By default
    /// they count as 0, and only elements without any valid product are masked.
    pub strict: bool,
    /// Masked array for the result, with the right shape and dtype. As in NumPy, a plain array is
    /// an error, and a single element needs an array that has a mask.
    pub out: Option<MaOut>,
    #[doc(hidden)]
    pub __more: (),
}

/// A copy with everything masked along the axis where something is (`_mask_propagate`).
fn propagate(a: &MaArg, axis: isize) -> Result<MaArg> {
    let copy = MaskedArrayOpts { copy: true, ..Default::default() };
    let mut a = masked_array_with(a, &copy)?;
    let Mask::Array(m) = a.mask() else { return Ok(a.into()) };
    if !any(m)? {
        return Ok(a.into());
    }
    let mask = m.copy()?;
    for axis in normalize_axis_tuple(&[axis], a.ndim(), None, false)? {
        let keepdims = AnyOpts { keepdims: true, ..Default::default() };
        or_into(&mask, &m.any_with(axis as isize, &keepdims)?)?;
    }
    a.set_raw_mask(mask);
    Ok(a.into())
}

/// `a.ndim`, which lists and plain numbers do not have.
fn attribute_ndim(a: &MaArg) -> Result<isize> {
    match a {
        MaArg::Masked => Ok(0),
        MaArg::Array(a) => Ok(a.ndim() as isize),
        MaArg::Nested(Nested::Array(a) | Nested::Scalars(a)) => Ok(a.ndim() as isize),
        a => bail!(Attribute, "'{}' object has no attribute 'ndim'", type_name(a, true)),
    }
}

/// The product of two arrays as [`NdArray::dot`] defines it, with 0 for masked elements:
/// `np.ma.dot(a, b)`. An element of the result is masked if none of its products is valid.
///
/// ```
/// use rustynumpy_ma::MaskedArray;
/// use rustynumpy_ma::functions::dot;
/// let a = MaskedArray::with_mask([[1, 2], [3, 4]], [[true, false], [true, true]])?;
/// let c = dot(&a, [[1, 0], [0, 1]])?;
/// assert_eq!(c.filled(-1)?.to_vec::<i64>()?, [0, 2, -1, -1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn dot(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedArray> {
    dot_with(a, b, &MaDotOpts::default())
}
/// `np.ma.dot(a, b, strict, out)`
pub fn dot_with(a: impl Into<MaArg>, b: impl Into<MaArg>, opts: &MaDotOpts) -> Result<MaskedArray> {
    let (mut a, mut b) = (a.into(), b.into());
    let MaDotOpts { strict, out, __more: () } = opts;
    if *strict && data_of(&a)?.ndim() > 0 && data_of(&b)?.ndim() > 0 {
        let columns = if attribute_ndim(&b)? == 1 { 1 } else { 2 };
        a = propagate(&a, attribute_ndim(&a)? - 1)?;
        b = propagate(&b, attribute_ndim(&b)? - columns)?;
    }
    let valid = |a: &MaArg| not(&getmaskarray(a)?);
    let (va, vb) = (valid(&a)?, valid(&b)?);
    let (da, db) = (filled_of(&a, 0)?, filled_of(&b, 0)?);
    let mut out = match out.clone() {
        None => {
            let mut result = MaskedArray::from_ndarray(da.dot(&db)?)?;
            let mask = not(&va.dot(&vb)?)?;
            if mask.ndim() > 0 || any(&mask)? {
                result.set_mask(mask)?;
            }
            return Ok(result);
        }
        Some(MaOut::Array(_)) => {
            bail!(Attribute, "'numpy.ndarray' object has no attribute '_data'")
        }
        Some(MaOut::Masked(out)) => out,
    };
    let into = |out: &NdArray| DotOpts { out: Some(out.clone()), ..Default::default() };
    let data = da.dot_with(&db, &into(out.data()))?;
    let mask = match out.mask() {
        Mask::NoMask if data.ndim() == 0 => bail!(Type, "'out' must be an array"),
        Mask::Array(m) if m.shape() == data.shape() => m.clone(),
        _ => {
            let mask = create::empty(data.shape(), DType::BOOL)?;
            out.set_raw_mask(mask.clone());
            mask
        }
    };
    va.dot_with(&vb, &into(&mask))?;
    ufuncs::LOGICAL_NOT.call_into([(&mask).into()], &mask)?;
    Ok(out)
}

impl MaskedArray {
    /// The product of two arrays: see [`dot`].
    pub fn dot(&self, b: impl Into<MaArg>) -> Result<MaskedArray> {
        dot(self, b)
    }
    /// `x.dot(b, out, strict)`
    pub fn dot_with(&self, b: impl Into<MaArg>, opts: &MaDotOpts) -> Result<MaskedArray> {
        dot_with(self, b, opts)
    }
    /// `x ** exponent`: see [`power`](super::power).
    pub fn pow(&self, exponent: impl Into<MaArg>) -> Result<MaskedValue> {
        super::power(self, exponent)
    }
    /// `x @ other`, NumPy's `matmul`. As in NumPy, this fails if something is masked: its
    /// masks have the wrong shape. See [`dot`] for a product that works.
    pub fn matmul(&self, other: impl Into<MaArg>) -> Result<MaskedValue> {
        apply(&ufuncs::MATMUL, &[self.into(), other.into()])
    }
}

/// The inner product over the last axes, with 0 for masked elements: `np.ma.inner(a, b)`. Nothing
/// is masked in the result.
pub fn inner(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
    let vector = |a: MaArg| -> Result<NdArray> {
        let a = filled_of(&a, 0)?;
        if a.ndim() == 0 { a.reshape(1) } else { Ok(a) }
    };
    let (a, b) = (vector(a.into())?, vector(b.into())?);
    viewed(products::inner(a, b)?)
}
/// Another name of [`inner`].
pub fn innerproduct(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
    inner(a, b)
}

/// The products of all pairs of elements of two flattened arrays: `np.ma.outer(a, b)`. The result
/// is masked, with 0 below the mask, where one of the elements is.
pub fn outer(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedArray> {
    let (a, b) = (a.into(), b.into());
    let data = products::outer(filled_of(&a, 0)?, filled_of(&b, 0)?)?;
    if a.mask().is_nomask() && b.mask().is_nomask() {
        return masked_array(data);
    }
    let (ma, mb) = (getmaskarray(&a)?.ravel()?, getmaskarray(&b)?.ravel()?);
    MaskedArray::with_mask(data, make_mask(ufuncs::LOGICAL_OR.outer(ma, mb)?)?)
}
/// Another name of [`outer`].
pub fn outerproduct(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedArray> {
    outer(a, b)
}

/// Keyword arguments of [`correlate_with`] and [`convolve_with`].
#[derive(Clone, Debug)]
pub struct MaCorrelateOpts {
    /// By default `Valid` for `correlate` and `Full` for `convolve`.
    pub mode: Option<CorrelateMode>,
    /// Mask every element that has something masked among its products. Otherwise masked elements
    /// count as 0, and only elements without any valid product are masked.
    pub propagate_mask: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaCorrelateOpts {
    fn default() -> Self {
        MaCorrelateOpts { mode: None, propagate_mask: true, __more: () }
    }
}

/// `_convolve_or_correlate`
fn convolve_or_correlate(
    f: impl Fn(NdArray, NdArray, &CorrelateOpts) -> Result<NdArray>,
    a: MaArg,
    v: MaArg,
    opts: &MaCorrelateOpts,
) -> Result<MaskedArray> {
    let MaCorrelateOpts { mode, propagate_mask, __more: () } = *opts;
    let f = |a, v| f(a, v, &CorrelateOpts { mode, ..Default::default() });
    let (ma, mv) = (getmaskarray(&a)?, getmaskarray(&v)?);
    let (data, mask) = if propagate_mask {
        let first = f(ma.clone(), create::ones(mv.shape(), DType::BOOL)?)?;
        let second = f(create::ones(ma.shape(), DType::BOOL)?, mv)?;
        (f(data_of(&a)?, data_of(&v)?)?, umath::bitwise_or(first, second)?)
    } else {
        let mask = not(&f(not(&ma)?, not(&mv)?)?)?;
        (f(filled_of(&a, 0)?, filled_of(&v, 0)?)?, mask)
    };
    MaskedArray::with_mask(data, mask)
}

/// Cross-correlation of two sequences where they overlap completely: `np.ma.correlate(a, v)`. See
/// [`correlate`](products::correlate) for plain arrays.
pub fn correlate(a: impl Into<MaArg>, v: impl Into<MaArg>) -> Result<MaskedArray> {
    correlate_with(a, v, &MaCorrelateOpts::default())
}
/// `np.ma.correlate(a, v, mode, propagate_mask)`
pub fn correlate_with(
    a: impl Into<MaArg>,
    v: impl Into<MaArg>,
    opts: &MaCorrelateOpts,
) -> Result<MaskedArray> {
    convolve_or_correlate(np_correlate, a.into(), v.into(), opts)
}

/// Convolution of two sequences wherever they overlap: `np.ma.convolve(a, v)`. See
/// [`convolve`](products::convolve) for plain arrays.
pub fn convolve(a: impl Into<MaArg>, v: impl Into<MaArg>) -> Result<MaskedArray> {
    convolve_with(a, v, &MaCorrelateOpts::default())
}
/// `np.ma.convolve(a, v, mode, propagate_mask)`
pub fn convolve_with(
    a: impl Into<MaArg>,
    v: impl Into<MaArg>,
    opts: &MaCorrelateOpts,
) -> Result<MaskedArray> {
    convolve_or_correlate(np_convolve, a.into(), v.into(), opts)
}

fn shift(ufunc: &UFunc, a: MaArg, n: MaArg) -> Result<MaskedArray> {
    let (data, mask) = match a.mask() {
        Mask::NoMask => (filled_default_of(&a)?, None),
        mask => (filled_of(&a, 0)?, Some(mask)),
    };
    let shifted = apply(ufunc, &[data.into(), n])?;
    match mask {
        None => masked_array(shifted),
        Some(mask) => MaskedArray::with_mask(shifted, mask),
    }
}

/// `a << n` for all elements: `np.ma.left_shift(a, n)`. Masked elements have the data 0.
pub fn left_shift(a: impl Into<MaArg>, n: impl Into<MaArg>) -> Result<MaskedArray> {
    shift(&ufuncs::LEFT_SHIFT, a.into(), n.into())
}
/// `a >> n` for all elements: `np.ma.right_shift(a, n)`. Masked elements have the data 0.
pub fn right_shift(a: impl Into<MaArg>, n: impl Into<MaArg>) -> Result<MaskedArray> {
    shift(&ufuncs::RIGHT_SHIFT, a.into(), n.into())
}

/// Are all elements equal? `fill_value` tells whether masked elements count as equal, which is the
/// default in NumPy; otherwise arrays with a mask are never equal.
pub fn allequal(a: impl Into<MaArg>, b: impl Into<MaArg>, fill_value: bool) -> Result<bool> {
    let (a, b) = (a.into(), b.into());
    let mask = mask_or(a.mask(), b.mask())?;
    if !mask.is_nomask() && !fill_value {
        return Ok(false);
    }
    let equal = umath::equal(data_of(&a)?, data_of(&b)?)?;
    let equal = match mask {
        Mask::NoMask => equal,
        mask => MaskedArray::with_mask(equal, mask)?.filled(true)?,
    };
    equal.all(None)?.item()
}

/// Keyword arguments of [`allclose_with`].
#[derive(Clone, Debug)]
pub struct MaAllcloseOpts {
    /// Do masked elements count as equal?
    pub masked_equal: bool,
    /// Tolerance relative to the elements of `b`.
    pub rtol: MaArg,
    /// Absolute tolerance. Time spans need one with a unit.
    pub atol: MaArg,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaAllcloseOpts {
    fn default() -> Self {
        MaAllcloseOpts { masked_equal: true, rtol: 1e-5.into(), atol: 1e-8.into(), __more: () }
    }
}

/// Are all elements equal within a tolerance: `abs(a - b) <= atol + rtol * abs(b)`? Infinities
/// have to be at the same places. Masked elements count as equal.
pub fn allclose(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<bool> {
    allclose_with(a, b, &MaAllcloseOpts::default())
}
/// `np.ma.allclose(a, b, masked_equal, rtol, atol)`
pub fn allclose_with(
    a: impl Into<MaArg>,
    b: impl Into<MaArg>,
    opts: &MaAllcloseOpts,
) -> Result<bool> {
    let all = |a: &NdArray| -> Result<bool> { a.all(None)?.item() };
    let x = masked_array(a)?;
    let mut y = masked_array(b)?;
    if y.dtype().kind() != 'm' {
        let dtype = result_type([ResultArg::from(y.data()), 1.0.into()])?;
        if *y.dtype() != dtype {
            let dtype = MaskedArrayOpts { dtype: Some(dtype), ..Default::default() };
            y = masked_array_with(&y, &dtype)?;
        }
    }
    let mask = mask_or(x.mask(), y.mask())?;
    let hidden = MaskedArray::with_mask(&x, mask)?;
    let infinite = |x: &MaskedArray| filled_of(&apply(&ufuncs::ISINF, &[x.into()])?.into(), false);
    let inf = infinite(&hidden)?;
    if !all(&inf.rich_compare(&infinite(&y)?.into(), CmpOp::Eq)?)? {
        return Ok(false);
    }
    if !any(&inf)? {
        return all(&within(&x, &y, opts)?);
    }
    let at = |x: &MaskedArray, positions: &NdArray| x.index(&[positions.into()])?.into_array();
    let same = at(&x, &inf)?.eq(at(&y, &inf)?)?;
    if !all(&filled_of(&same.into(), opts.masked_equal)?)? {
        return Ok(false);
    }
    let finite = not(&inf)?;
    all(&within(&at(&x, &finite)?, &at(&y, &finite)?, opts)?)
}

/// `absolute(x - y) <= atol + rtol * absolute(y)` with a truth value for masked elements.
fn within(x: &MaskedArray, y: &MaskedArray, opts: &MaAllcloseOpts) -> Result<NdArray> {
    // Scalars follow the rules of NumPy's numbers, for which the tolerances are weak.
    let combine = |ufunc: &UFunc, op: &masked::MaskedBinary, a: &MaArg, b: MaskedValue| {
        Ok(match b {
            MaskedValue::Value(b) => {
                let operands: [Operand; 2] = [a.to_operand()?, b.into()];
                MaskedValue::Value(ufunc.call(operands)?)
            }
            b => op.call(a, b)?,
        })
    };
    let limit =
        combine(&ufuncs::MULTIPLY, &masked::MULTIPLY, &opts.rtol, masked::ABSOLUTE.call(y)?)?;
    let limit: Result<MaskedValue> = combine(&ufuncs::ADD, &masked::ADD, &opts.atol, limit);
    let distance = masked::ABSOLUTE.call(masked::SUBTRACT.call(x, y)?)?;
    let close = masked::LESS_EQUAL.call(distance, limit?)?;
    filled_of(&close.into(), opts.masked_equal)
}
