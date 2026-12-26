//! Functions of NumPy that make masked arrays here (`_convert2ma` in `ma/core.py`), and `clip`.

use std::path::Path;

use rustynumpy_core::args::{Dims, IntoShape, SignedArg};
use rustynumpy_core::compare::reaches_end;
use rustynumpy_core::create::{self, ArangeOpts, LikeOpts};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::manip::{self, FromFunctionOpts, IdentityOpts, IndicesOpts};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::raw::{self, Buffer, FrombufferOpts};
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{DType, NdArray, Operand, Order, Result, bail, ufuncs, umath};

use super::args::{MaOut, data_of};
use super::ufuncs::unary;
use super::wrap::{MaUFuncOpts, call_ufunc};
use crate::{MASKED, MaArg, MaskedArray, MaskedValue};

/// Properties of the new masked array, which many functions have as keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct MaWrapOpts {
    /// By default that of the dtype, or that of the argument.
    pub fill_value: Option<MaArg>,
    /// Is the mask [hard](MaskedArray::harden_mask)? By default as for the argument, and soft for
    /// new arrays.
    pub hard_mask: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl MaWrapOpts {
    pub(super) fn apply(&self, mut a: MaskedArray) -> Result<MaskedArray> {
        if let Some(value) = &self.fill_value {
            a.set_fill_value(value)?;
        }
        match self.hard_mask {
            Some(true) => {
                a.harden_mask();
            }
            Some(false) => {
                a.soften_mask();
            }
            None => {}
        }
        Ok(a)
    }

    fn view(&self, a: NdArray) -> Result<MaskedArray> {
        self.apply(MaskedArray::from_ndarray(a)?)
    }
}

/// Keyword arguments of [`zeros_with`], [`ones_with`] and [`empty_with`].
#[derive(Clone, Debug)]
pub struct MaZerosOpts {
    pub dtype: DType,
    pub order: Order,
    /// The attributes of the masked array.
    pub wrap: MaWrapOpts,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaZerosOpts {
    fn default() -> Self {
        MaZerosOpts { dtype: DType::F64, order: Order::C, wrap: MaWrapOpts::default(), __more: () }
    }
}

macro_rules! filled {
    ($($name:ident $name_with:ident $create:ident $doc:literal;)*) => {$(
        #[doc = $doc]
        pub fn $name(shape: impl IntoShape, dtype: impl IntoDType) -> Result<MaskedArray> {
            let dtype = dtype.into_dtype()?;
            $name_with(shape, &MaZerosOpts { dtype, ..Default::default() })
        }
        #[doc = concat!("`np.ma.", stringify!($name), "(shape, dtype, order, \
                         fill_value=fill_value, hardmask=hard_mask)`")]
        pub fn $name_with(shape: impl IntoShape, opts: &MaZerosOpts) -> Result<MaskedArray> {
            let MaZerosOpts { dtype, order, wrap, __more: () } = opts;
            wrap.view(create::$create(shape, dtype, *order)?)
        }
    )*};
}
filled! {
    zeros zeros_with zeros_order "Array of zeros without a mask.";
    ones ones_with ones_order "Array of ones without a mask.";
    empty empty_with empty_order "Array without a mask whose elements have no particular value. As \
        for plain arrays, they are zero in fact.";
}

/// Keyword arguments of [`zeros_like_with`], [`ones_like_with`] and [`empty_like_with`]. What is not
/// given comes from the array.
#[derive(Clone, Debug)]
pub struct MaLikeOpts {
    pub dtype: Option<DType>,
    /// Memory order; `K` follows the array as closely as possible.
    pub order: Order,
    /// Take over the mask, the fill value and the hardness of the mask. The mask is dropped if it
    /// does not fit the shape.
    pub subok: bool,
    pub shape: Option<Vec<usize>>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaLikeOpts {
    fn default() -> Self {
        MaLikeOpts { dtype: None, order: Order::K, subok: true, shape: None, __more: () }
    }
}

macro_rules! like {
    ($($name:ident $name_with:ident $doc:literal;)*) => {$(
        #[doc = $doc]
        pub fn $name(a: impl Into<MaArg>) -> Result<MaskedArray> {
            $name_with(a, &MaLikeOpts::default())
        }
        #[doc = concat!("`np.ma.", stringify!($name), "(a, dtype, order, subok, shape)`")]
        pub fn $name_with(a: impl Into<MaArg>, opts: &MaLikeOpts) -> Result<MaskedArray> {
            let a = a.into();
            let MaLikeOpts { dtype, order, subok, shape, __more: () } = opts.clone();
            let opts = LikeOpts { dtype, order, shape, ..Default::default() };
            let data = create::$name_with(&data_of(&a)?, &opts)?;
            match a.as_masked_array() {
                // The view gives single fields a mask again if that of `a` does not fit.
                Some(a) if subok => MaskedArray::finalize(data, &a)?.view(),
                _ => MaskedArray::from_ndarray(data),
            }
        }
    )*};
}
like! {
    zeros_like zeros_like_with "Array of zeros with the shape, the dtype and the mask of another one.";
    ones_like ones_like_with "Array of ones with the shape, the dtype and the mask of another one.";
    empty_like empty_like_with "Array with the shape, the dtype and the mask of another one, whose \
        elements have no particular value.";
}

/// Keyword arguments of [`arange_with`].
#[derive(Clone, Debug, Default)]
pub struct MaArangeOpts {
    /// How to compute the values.
    pub arange: ArangeOpts,
    /// The attributes of the masked array.
    pub wrap: MaWrapOpts,
    #[doc(hidden)]
    pub __more: (),
}

/// Evenly spaced values from `start` to before `stop`, without a mask: `np.ma.arange(start, stop,
/// step)`.
pub fn arange(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    step: impl Into<Operand>,
) -> Result<MaskedArray> {
    arange_with(start, stop, step, &MaArangeOpts::default())
}
/// `np.ma.arange(start, stop, step, dtype, fill_value=fill_value, hardmask=hard_mask)`
pub fn arange_with(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    step: impl Into<Operand>,
    opts: &MaArangeOpts,
) -> Result<MaskedArray> {
    opts.wrap.view(create::arange_with(start, stop, step, &opts.arange)?)
}

/// Keyword arguments of [`identity_with`].
#[derive(Clone, Debug, Default)]
pub struct MaIdentityOpts {
    /// `float64` if there is none.
    pub dtype: Option<DType>,
    /// The attributes of the masked array.
    pub wrap: MaWrapOpts,
    #[doc(hidden)]
    pub __more: (),
}

/// The identity matrix of `n` rows and columns, without a mask.
pub fn identity(n: impl SignedArg) -> Result<MaskedArray> {
    identity_with(n, &MaIdentityOpts::default())
}
/// `np.ma.identity(n, dtype, fill_value=fill_value, hardmask=hard_mask)`
pub fn identity_with(n: impl SignedArg, opts: &MaIdentityOpts) -> Result<MaskedArray> {
    let dtype = opts.dtype.clone().unwrap_or(DType::F64);
    opts.wrap.view(manip::identity_with(n, &IdentityOpts { dtype, ..Default::default() })?)
}

/// Keyword arguments of [`indices_with`].
#[derive(Clone, Debug, Default)]
pub struct MaIndicesOpts {
    /// `int64` if there is none.
    pub dtype: Option<DType>,
    /// The attributes of the masked array.
    pub wrap: MaWrapOpts,
    #[doc(hidden)]
    pub __more: (),
}

/// The positions of all elements of an array of the given shape, without a mask: entry `i` of the
/// result has that shape and contains the positions along axis `i`.
pub fn indices(dimensions: impl IntoShape) -> Result<MaskedArray> {
    indices_with(dimensions, &MaIndicesOpts::default())
}
/// `np.ma.indices(dimensions, dtype, fill_value=fill_value, hardmask=hard_mask)`. With
/// `sparse=True`, NumPy only raises an exception.
pub fn indices_with(dimensions: impl IntoShape, opts: &MaIndicesOpts) -> Result<MaskedArray> {
    let dtype = opts.dtype.clone().unwrap_or(DType::I64);
    opts.wrap.view(manip::indices_with(dimensions, &IndicesOpts { dtype, ..Default::default() })?)
}

/// Memory as a masked array with one axis and without a mask: see
/// [`frombuffer`](raw::frombuffer) for plain arrays.
pub fn frombuffer(buffer: impl Into<Buffer>, dtype: impl IntoDType) -> Result<MaskedArray> {
    MaskedArray::from_ndarray(raw::frombuffer(buffer, dtype)?)
}
/// `np.ma.frombuffer(buffer, dtype, count, offset)`
pub fn frombuffer_with(buffer: impl Into<Buffer>, opts: &FrombufferOpts) -> Result<MaskedArray> {
    MaskedArray::from_ndarray(raw::frombuffer_with(buffer, opts)?)
}

/// Call a function once with the positions of all elements of an array of the given shape, one
/// plain array for each axis. The result becomes a masked array.
pub fn fromfunction<R: Into<MaArg>>(
    function: impl FnOnce(&[NdArray]) -> Result<R>,
    shape: impl IntoShape,
) -> Result<MaskedArray> {
    fromfunction_with(function, shape, &FromFunctionOpts::default())
}
/// `np.ma.fromfunction(function, shape, dtype=dtype)`
pub fn fromfunction_with<R: Into<MaArg>>(
    function: impl FnOnce(&[NdArray]) -> Result<R>,
    shape: impl IntoShape,
    opts: &FromFunctionOpts,
) -> Result<MaskedArray> {
    let shape: Dims = shape.into_shape();
    let result: MaArg = manip::fromfunction_with(function, &shape, opts)?.into();
    match result.as_masked_array() {
        Some(a) => a.view(),
        None => MaskedArray::from_ndarray(data_of(&result)?),
    }
}

/// Always an error, as in NumPy: there are no masked arrays in files of raw data.
pub fn fromfile(_file: impl AsRef<Path>, _dtype: impl IntoDType) -> Result<MaskedArray> {
    bail!(NotImplemented, "fromfile() not yet implemented for a MaskedArray.")
}

/// A bound of [`clip`]. Anything that converts to a [`MaArg`] converts to a bound.
#[derive(Clone, Debug, Default)]
// Bounds are few and do not live long.
#[allow(clippy::large_enum_variant)]
pub enum MaBound {
    /// Not given.
    #[default]
    Missing,
    /// `None`: no bound on this side.
    None,
    /// Masked bounds mask the elements.
    Value(MaArg),
}

impl<T: Into<MaArg>> From<T> for MaBound {
    fn from(value: T) -> MaBound {
        MaBound::Value(value.into())
    }
}

/// The bounds of [`clip_with`]: either `a_min` and `a_max`, or `min`, `max` or none of them.
#[derive(Clone, Debug, Default)]
pub struct MaClipBounds {
    pub a_min: MaBound,
    pub a_max: MaBound,
    pub min: MaBound,
    pub max: MaBound,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`clip_with`].
#[derive(Clone, Debug, Default)]
pub struct MaClipOpts {
    /// These go to the ufunc that does the work.
    pub ufunc: MaUFuncOpts,
    /// The attributes of the masked array.
    pub wrap: MaWrapOpts,
    #[doc(hidden)]
    pub __more: (),
}

/// `a` with the values outside of an interval replaced by its ends: `np.ma.clip(a, a_min, a_max)`.
///
/// The data below the mask changes, too. The mask is a new array, and shows up even if `a` has
/// none, unless there is no more than one operand with elements that are masked.
pub fn clip(
    a: impl Into<MaArg>,
    a_min: impl Into<MaBound>,
    a_max: impl Into<MaBound>,
) -> Result<MaskedValue> {
    let bounds = MaClipBounds { a_min: a_min.into(), a_max: a_max.into(), ..Default::default() };
    clip_with(a, &bounds, &MaClipOpts::default())
}
/// `np.ma.clip(a, a_min, a_max, out, min=min, max=max, fill_value=fill_value,
/// hardmask=hard_mask, ...)`
pub fn clip_with(
    a: impl Into<MaArg>,
    bounds: &MaClipBounds,
    opts: &MaClipOpts,
) -> Result<MaskedValue> {
    let MaClipBounds { a_min, a_max, min, max, __more: () } = bounds;
    let missing = |bound: &MaBound| matches!(bound, MaBound::Missing);
    let (min, max) = match (missing(a_min), missing(a_max)) {
        (true, true) => (min, max),
        (true, false) => bail!(Type, "clip() missing 1 required positional argument: 'a_min'"),
        (false, true) => bail!(Type, "clip() missing 1 required positional argument: 'a_max'"),
        _ if !missing(min) || !missing(max) => bail!(
            Value,
            "Passing `min` or `max` keyword argument when `a_min` and `a_max` are provided is \
             forbidden."
        ),
        _ => (a_min, a_max),
    };
    let a = a.into();
    let a = if matches!(a, MaArg::Masked | MaArg::Array(_)) { a } else { data_of(&a)?.into() };
    let result = match clip_method(&a, min, max, &opts.ufunc)? {
        MaskedValue::Array(result) => result.view()?,
        MaskedValue::Masked => MASKED.to_array().view()?,
        MaskedValue::Value(result) if result.ndim() > 0 || opts.ufunc.out.is_some() => {
            MaskedArray::from_ndarray(result)?
        }
        // The attributes of NumPy's scalars cannot be set.
        result => {
            if opts.wrap.fill_value.is_some() || opts.wrap.hard_mask.is_some() {
                let name = match opts.wrap.fill_value {
                    Some(_) => "fill_value",
                    None => "_hardmask",
                };
                let object = result.data();
                let object = super::args::scalar_type_name(object.dtype(), true);
                bail!(
                    Attribute,
                    "'{object}' object has no attribute '{name}' and no __dict__ for setting \
                     new attributes"
                );
            }
            return Ok(result);
        }
    };
    Ok(opts.wrap.apply(result)?.into())
}

/// `ndarray.clip` for operands of which some are masked (`_core._methods._clip`).
fn clip_method(a: &MaArg, min: &MaBound, max: &MaBound, opts: &MaUFuncOpts) -> Result<MaskedValue> {
    let dtype = data_of(a)?.dtype().clone();
    let value = |bound: &MaBound, upper: bool| -> Result<Option<MaArg>> {
        let MaBound::Value(value) = bound else { return Ok(None) };
        // A Python integer beyond the range of the dtype is no bound.
        if let Operand::Weak(WeakScalar::Int(v)) = value.to_operand()?
            && reaches_end(&v, dtype.num(), upper)
        {
            return Ok(None);
        }
        Ok(Some(value.clone()))
    };
    let (min, max) = (value(min, false)?, value(max, true)?);
    let ufunc: &UFunc = match (&min, &max) {
        (None, None) => &ufuncs::POSITIVE,
        (None, Some(_)) => &ufuncs::MINIMUM,
        (Some(_), None) => &ufuncs::MAXIMUM,
        (Some(_), Some(_)) => &ufuncs::CLIP,
    };
    let inputs: Vec<MaArg> = [Some(a.clone()), min, max].into_iter().flatten().collect();
    let mut out = call_ufunc(ufunc, &inputs, opts)?;
    Ok(out.pop().expect("a ufunc returns all outputs"))
}

impl MaskedArray {
    /// The array with the values outside of an interval replaced by its ends: see [`clip`]. A bound
    /// may be [`MaBound::None`].
    pub fn clip(&self, min: impl Into<MaBound>, max: impl Into<MaBound>) -> Result<MaskedValue> {
        self.clip_with(min, max, &MaUFuncOpts::default())
    }
    /// `x.clip(min, max, out=..., where=..., ...)`
    pub fn clip_with(
        &self,
        min: impl Into<MaBound>,
        max: impl Into<MaBound>,
        opts: &MaUFuncOpts,
    ) -> Result<MaskedValue> {
        clip_method(&self.into(), &min.into(), &max.into(), opts)
    }
}

/// The angle of complex numbers in the plane, in radians or in degrees: `np.ma.angle(z, deg)`.
pub fn angle(z: impl Into<MaArg>, deg: bool) -> Result<MaskedValue> {
    unary(&z.into(), None, |z| {
        let angle = if z.dtype().num().is_complex() {
            umath::arctan2(z.imag()?, z.real()?)?
        } else {
            umath::arctan2(0, z)?
        };
        if deg {
            ufuncs::MULTIPLY
                .call_into([(&angle).into(), (180.0 / std::f64::consts::PI).into()], &angle)?;
        }
        Ok(MaOut::Array(angle))
    })
}
