//! Masking what meets a condition: `masked_where`, `masked_equal`, `masked_values`,
//! `masked_invalid`, `fix_invalid` and the like (`ma/core.py`).

use rustynumpy_core::create::{ArrayOpts, Nested};
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::reductions::{IscloseOpts, isclose_with};
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{Index, NdArray, Operand, Result, bail, ufuncs, umath};

use crate::array::{MaArg, MaskedArray, MaskedArrayOpts, filled, filled_default, is_less, truth};
use crate::masks::{
    MakeMaskOpts, Mask, MaskArg, getmask, getmaskarray, is_structured, make_mask_with, mask_or,
    none_like,
};

/// The option of functions that mask elements where a condition is met.
#[derive(Clone, Debug)]
pub struct CopyOpts {
    /// Copy the data. Without a copy, the result shares the memory of data and mask with the
    /// argument, whose elements are then masked too if it has a mask already. To mask elements of
    /// an array without a mask, see [`MaskedArray::mask_where`].
    pub copy: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CopyOpts {
    fn default() -> Self {
        CopyOpts { copy: true, __more: () }
    }
}

/// A copy of `a` with the elements masked for which `condition` is true. What `a` or `condition`
/// have masked is masked too.
///
/// ```
/// use rustynumpy_core::{NdArray, umath};
/// use rustynumpy_ma::array::masked_where;
/// let a = NdArray::from([1i64, 2, 3, 4]);
/// let x = masked_where(umath::less(&a, 3)?, &a)?;
/// assert_eq!(x.to_string(), "[-- -- 3 4]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
///
/// An `IndexError` if the shapes are different, unless `condition` is a single value.
pub fn masked_where(condition: impl Into<MaskArg>, a: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_where_with(condition, a, &CopyOpts::default())
}

/// `np.ma.masked_where(condition, a, copy)`
pub fn masked_where_with(
    condition: impl Into<MaskArg>,
    a: impl Into<MaArg>,
    opts: &CopyOpts,
) -> Result<MaskedArray> {
    let condition =
        make_mask_with(condition, &MakeMaskOpts { shrink: false, ..Default::default() })?;
    let a = a.into();
    let masked = a.as_masked_array();
    let data = match (&masked, opts.copy) {
        // There is nothing to convert.
        (Some(a), false) => a.data().clone(),
        (_, copy) => a.to_ndarray_with(&ArrayOpts { copy: Some(copy), ..Default::default() })?,
    };
    if let Mask::Array(c) = &condition
        && c.ndim() > 0
        && c.shape() != data.shape()
    {
        bail!(
            Index,
            "Inconsistent shape between the condition and the input (got {} and {})",
            rustynumpy_core::args::fmt_tuple(c.shape()),
            rustynumpy_core::args::fmt_tuple(data.shape())
        );
    }
    let (mut result, condition) = match masked {
        Some(a) => {
            let result = MaskedArray::finalize(data, &a)?;
            let hidden = if opts.copy { result.mask() } else { a.mask() };
            let condition = mask_or(condition, hidden)?;
            (result, condition)
        }
        None => (MaskedArray::from_ndarray(data)?, condition),
    };
    result.set_mask(condition.shrunk()?)?;
    Ok(result)
}

impl MaskedArray {
    /// Mask elements of this array where `condition` is true
    /// (`np.ma.masked_where(condition, x, copy=False)`). What is masked already stays so. A hard
    /// mask is no obstacle, and other arrays that share the mask change too.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let mut x = MaskedArray::new([1i64, 2, 3])?;
    /// x.mask_where([true, false, false])?;
    /// assert_eq!(x.to_string(), "[-- 2 3]");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn mask_where(&mut self, condition: impl Into<MaskArg>) -> Result<()> {
        let result =
            masked_where_with(condition, &*self, &CopyOpts { copy: false, ..Default::default() })?;
        if self.mask().is_nomask() {
            self.set_raw_mask(result.mask().clone());
        }
        Ok(())
    }
}

/// `ufunc(x, value)` for the data, true where one of them is masked: a comparison of `numpy.ma`
/// as a condition.
fn compared(ufunc: &UFunc, x: &MaArg, value: &MaArg) -> Result<Mask> {
    let quiet =
        ErrState { divide: ErrMode::Ignore, invalid: ErrMode::Ignore, ..errstate::current()? };
    let result =
        errstate::with(quiet, || ufunc.call([x.to_ndarray()?.into(), value.to_ndarray()?.into()]))?;
    let mask = match (getmask(x), getmask(value)) {
        (Mask::NoMask, Mask::NoMask) => return Ok(Mask::Array(result)),
        // Trues of a `nomask` next to a mask do not count.
        _ => umath::logical_or(getmaskarray(x)?, getmaskarray(value)?)?,
    };
    Ok(Mask::Array(umath::logical_or(result, mask)?))
}

macro_rules! comparisons {
    ($($(#[$doc:meta])* $name:ident, $with:ident: $ufunc:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(x: impl Into<MaArg>, value: impl Into<MaArg>) -> Result<MaskedArray> {
            $with(x, value, &CopyOpts::default())
        }

        #[doc = concat!("[`", stringify!($name), "`] with the option `copy`.")]
        pub fn $with(
            x: impl Into<MaArg>,
            value: impl Into<MaArg>,
            opts: &CopyOpts,
        ) -> Result<MaskedArray> {
            let (x, value) = (x.into(), value.into());
            masked_where_with(compared(&ufuncs::$ufunc, &x, &value)?, x, opts)
        }
    )*};
}

comparisons! {
    /// A copy of `x` with the elements masked that are greater than `value`.
    ///
    /// ```
    /// use rustynumpy_ma::array::masked_greater;
    /// assert_eq!(masked_greater([0i64, 1, 2, 3], 2)?.to_string(), "[0 1 2 --]");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    masked_greater, masked_greater_with: GREATER;
    /// A copy of `x` with the elements masked that are greater than or equal to `value`.
    masked_greater_equal, masked_greater_equal_with: GREATER_EQUAL;
    /// A copy of `x` with the elements masked that are less than `value`.
    masked_less, masked_less_with: LESS;
    /// A copy of `x` with the elements masked that are less than or equal to `value`.
    masked_less_equal, masked_less_equal_with: LESS_EQUAL;
    /// A copy of `x` with the elements masked that are not equal to `value`.
    masked_not_equal, masked_not_equal_with: NOT_EQUAL;
}

/// A copy of `x` with the elements masked that are equal to `value`, which becomes the fill
/// value. For floating point numbers see [`masked_values`].
///
/// ```
/// use rustynumpy_ma::array::masked_equal;
/// let x = masked_equal([0i64, 1, 2, 3], 2)?;
/// assert_eq!(x.to_string(), "[0 1 -- 3]");
/// assert_eq!(x.fill_value()?.item::<i64>()?, 2);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn masked_equal(x: impl Into<MaArg>, value: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_equal_with(x, value, &CopyOpts::default())
}

/// [`masked_equal`] with the option `copy`.
pub fn masked_equal_with(
    x: impl Into<MaArg>,
    value: impl Into<MaArg>,
    opts: &CopyOpts,
) -> Result<MaskedArray> {
    let (x, value) = (x.into(), value.into());
    let out = masked_where_with(compared(&ufuncs::EQUAL, &x, &value)?, x, opts)?;
    out.set_fill_value(value)?;
    Ok(out)
}

/// A copy of `x` with the elements masked from `v1` to `v2`, both included. The limits can come
/// in any order.
///
/// ```
/// use rustynumpy_ma::array::{masked_inside, masked_outside};
/// let x = [0.31, 1.2, 0.01, 0.2, -0.4, -1.1];
/// assert_eq!(masked_inside(x, -0.3, 0.3)?.to_string(), "[0.31 1.2 -- -- -0.4 -1.1]");
/// assert_eq!(masked_outside(x, 0.3, -0.3)?.to_string(), "[-- -- 0.01 0.2 -- --]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn masked_inside(
    x: impl Into<MaArg>,
    v1: impl Into<MaArg>,
    v2: impl Into<MaArg>,
) -> Result<MaskedArray> {
    masked_inside_with(x, v1, v2, &CopyOpts::default())
}

/// [`masked_inside`] with the option `copy`.
pub fn masked_inside_with(
    x: impl Into<MaArg>,
    v1: impl Into<MaArg>,
    v2: impl Into<MaArg>,
    opts: &CopyOpts,
) -> Result<MaskedArray> {
    let x = x.into();
    let condition =
        compare_limits(&x, v1.into(), v2.into(), [CmpOp::Ge, CmpOp::Le], &ufuncs::BITWISE_AND)?;
    masked_where_with(condition, x, opts)
}

/// A copy of `x` with the elements masked that are smaller than both limits or larger than both.
/// See [`masked_inside`].
pub fn masked_outside(
    x: impl Into<MaArg>,
    v1: impl Into<MaArg>,
    v2: impl Into<MaArg>,
) -> Result<MaskedArray> {
    masked_outside_with(x, v1, v2, &CopyOpts::default())
}

/// [`masked_outside`] with the option `copy`.
pub fn masked_outside_with(
    x: impl Into<MaArg>,
    v1: impl Into<MaArg>,
    v2: impl Into<MaArg>,
    opts: &CopyOpts,
) -> Result<MaskedArray> {
    let x = x.into();
    let condition =
        compare_limits(&x, v1.into(), v2.into(), [CmpOp::Lt, CmpOp::Gt], &ufuncs::BITWISE_OR)?;
    masked_where_with(condition, x, opts)
}

/// The filled `x` compared with the smaller limit and with the larger one, combined with `join`,
/// and true where a limit is masked.
fn compare_limits(
    x: &MaArg,
    v1: MaArg,
    v2: MaArg,
    ops: [CmpOp; 2],
    join: &UFunc,
) -> Result<NdArray> {
    let limits = if is_less(&v2, &v1)? { [v2, v1] } else { [v1, v2] };
    let x = match x {
        // Not of a copy: the array remembers its fill value from now on.
        MaArg::Array(a) => a.filled_default()?,
        x => filled_default(x)?,
    };
    let compare = |limit: &MaArg, op| -> Result<NdArray> {
        let result = match limit.as_masked_array() {
            // Python asks the operand of the more special type first.
            Some(limit) if !is_structured(limit.dtype()) => {
                limit.data().rich_compare(&(&x).into(), mirrored(op))?
            }
            _ => x.rich_compare(&limit.to_operand()?, op)?,
        };
        match limit.mask() {
            // The constant `masked` is a float, for which `join` has an error.
            Mask::Array(m) if result.ndim() == 0 && m.item::<bool>()? => {
                Ok(NdArray::from_elem(0.0))
            }
            _ => Ok(result),
        }
    };
    let mut out =
        join.call([compare(&limits[0], ops[0])?.into(), compare(&limits[1], ops[1])?.into()])?;
    for limit in &limits {
        if let Mask::Array(m) = limit.mask() {
            out = umath::logical_or(out, m)?;
        }
    }
    Ok(out)
}

/// The operator for operands that have changed places.
fn mirrored(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        CmpOp::Eq | CmpOp::Ne => op,
    }
}

/// Options of [`masked_object_with`].
#[derive(Clone, Debug)]
pub struct MaskedObjectOpts {
    /// Copy the data. Otherwise they are shared if possible.
    pub copy: bool,
    /// Have no mask at all if nothing is equal.
    pub shrink: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaskedObjectOpts {
    fn default() -> Self {
        MaskedObjectOpts { copy: true, shrink: true, __more: () }
    }
}

/// A copy of `x` with the elements masked that are equal to `value`, which becomes the fill
/// value. This is meant for arrays of Python objects.
pub fn masked_object(x: impl Into<MaArg>, value: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_object_with(x, value, &MaskedObjectOpts::default())
}

/// `np.ma.masked_object(x, value, copy, shrink)`
pub fn masked_object_with(
    x: impl Into<MaArg>,
    value: impl Into<MaArg>,
    opts: &MaskedObjectOpts,
) -> Result<MaskedArray> {
    let (x, value) = (x.into(), value.into());
    let mut condition = ufuncs::EQUAL.call([x.to_ndarray()?.into(), value.to_operand()?])?;
    if let Mask::Array(m) = value.mask() {
        condition = umath::logical_or(condition, m)?;
    }
    let shrink = MakeMaskOpts { shrink: opts.shrink, ..Default::default() };
    let mask = mask_or(x.mask(), make_mask_with(as_result(condition)?, &shrink)?)?;
    let opts = MaskedArrayOpts {
        mask: as_mask(mask)?,
        copy: opts.copy,
        fill_value: Some(value),
        ..Default::default()
    };
    MaskedArray::new_with(x, &opts)
}

/// Results without dimensions are scalars in Python, and `False` is `nomask`.
fn as_result(a: NdArray) -> Result<MaskArg> {
    Ok(if a.ndim() == 0 { MaskArg::from(&a.to_scalar()?) } else { a.into() })
}

/// See [`as_result`].
fn as_mask(mask: Mask) -> Result<MaskArg> {
    match mask {
        Mask::NoMask => Ok(MaskArg::NoMask),
        Mask::Array(m) => as_result(m),
    }
}

/// Options of [`masked_values_with`].
#[derive(Clone, Debug)]
pub struct MaskedValuesOpts {
    /// Tolerance relative to the value.
    pub rtol: Operand,
    /// Absolute tolerance.
    pub atol: Operand,
    /// Copy the data. Otherwise they are shared if possible.
    pub copy: bool,
    /// Have no mask at all if nothing is masked.
    pub shrink: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaskedValuesOpts {
    fn default() -> Self {
        let IscloseOpts { rtol, atol, .. } = IscloseOpts::default();
        MaskedValuesOpts { rtol, atol, copy: true, shrink: true, __more: () }
    }
}

/// A copy of `x` with the elements masked that are close to `value`, or equal to it if they are no
/// floating point numbers. Elements masked in `x` stay masked. They get `value` as data, which
/// also becomes the fill value.
///
/// ```
/// use rustynumpy_ma::array::masked_values;
/// let x = masked_values([1.0, 1.1, 2.0, 1.1 + 1e-9, 3.0], 1.1)?;
/// assert_eq!(x.to_string(), "[1.0 -- 2.0 -- 3.0]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn masked_values(x: impl Into<MaArg>, value: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_values_with(x, value, &MaskedValuesOpts::default())
}

/// `np.ma.masked_values(x, value, rtol, atol, copy, shrink)`
pub fn masked_values_with(
    x: impl Into<MaArg>,
    value: impl Into<MaArg>,
    opts: &MaskedValuesOpts,
) -> Result<MaskedArray> {
    let value = value.into();
    let x = filled(x, &value)?;
    let operand = value.to_operand()?;
    let hidden = value.mask();
    let is_hidden = value.has_masked_elements()?;
    let mask = if x.dtype().num().is_float() {
        if is_hidden {
            return Err(no_loop("bitwise_and"));
        }
        let (rtol, atol) = (opts.rtol.clone(), opts.atol.clone());
        let close = IscloseOpts { rtol, atol, ..Default::default() };
        let mut mask = isclose_with(&x, operand, &close)?;
        if let Mask::Array(m) = &hidden {
            // The difference to a masked value is `x` itself, and the tolerance is `atol`.
            let small = umath::less_equal(umath::absolute(&x)?, opts.atol.clone())?;
            let small = umath::logical_and(small, umath::isfinite(value.to_ndarray()?)?)?;
            mask = umath::logical_or(
                umath::logical_and(&mask, umath::logical_not(m)?)?,
                umath::logical_and(small, m)?,
            )?;
        }
        mask
    } else {
        ufuncs::EQUAL.call([(&x).into(), operand])?
    };
    let mask = if is_hidden && mask.ndim() == 0 {
        // The result is the constant `masked`, whose value is false.
        NdArray::from_elem(false).into()
    } else if !x.dtype().num().is_float() && value.as_masked_array().is_some() {
        // The result of the comparison is a masked array and no scalar.
        mask.into()
    } else {
        as_result(mask)?
    };
    let array_opts =
        MaskedArrayOpts { mask, copy: opts.copy, fill_value: Some(value), ..Default::default() };
    let mut out = MaskedArray::new_with(x, &array_opts)?;
    if opts.shrink {
        out.shrink_mask()?;
    }
    Ok(out)
}

/// What NumPy's operators for integers say about the constant `masked`, a `float64`.
fn no_loop(ufunc: &str) -> rustynumpy_core::Error {
    rustynumpy_core::err!(
        Type,
        "ufunc '{ufunc}' not supported for the input types, and the inputs could not be safely \
         coerced to any supported types according to the casting rule ''safe''"
    )
}

/// A copy of `a` with NaNs and infinities masked, next to what is masked already. The result
/// always has a mask.
///
/// ```
/// use rustynumpy_ma::array::masked_invalid;
/// let x = masked_invalid([0.0, 1.0, f64::NAN, f64::INFINITY])?;
/// assert_eq!(x.to_string(), "[0.0 1.0 -- --]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn masked_invalid(a: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_invalid_with(a, &CopyOpts::default())
}

/// [`masked_invalid`] with the option `copy`. Lists are always copied.
pub fn masked_invalid_with(a: impl Into<MaArg>, opts: &CopyOpts) -> Result<MaskedArray> {
    let a = match a.into() {
        a @ (MaArg::Masked | MaArg::Array(_)) => a,
        a => a.to_ndarray()?.into(),
    };
    let finite = umath::isfinite(a.to_ndarray()?)?;
    if finite.ndim() == 0 && getmask(&a).any()? {
        return Err(no_loop("invert"));
    }
    let mut condition = umath::bitwise_not(finite)?;
    if let Mask::Array(m) = getmask(&a) {
        condition = umath::logical_or(condition, m)?;
    }
    let mut out = masked_where_with(condition, a, opts)?;
    if out.mask().is_nomask() {
        out.set_raw_mask(none_like(out.data())?);
    }
    Ok(out)
}

/// Options of [`fix_invalid_with`].
#[derive(Clone, Debug)]
pub struct FixInvalidOpts {
    /// More elements to mask.
    pub mask: MaskArg,
    /// Copy the data. Otherwise the data and the mask of the argument change if possible.
    pub copy: bool,
    /// The new value of invalid elements, by default the fill value of the argument.
    pub fill_value: Option<MaArg>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FixInvalidOpts {
    fn default() -> Self {
        FixInvalidOpts { mask: MaskArg::NoMask, copy: true, fill_value: None, __more: () }
    }
}

/// A copy of `a` with NaNs and infinities masked and their data replaced by the fill value, so
/// that no operation meets them any more.
///
/// ```
/// use rustynumpy_ma::array::fix_invalid;
/// let x = fix_invalid([1.0, f64::NAN, f64::INFINITY])?;
/// assert_eq!(x.to_string(), "[1.0 -- --]");
/// assert_eq!(x.data().to_vec::<f64>()?, [1.0, 1e20, 1e20]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fix_invalid(a: impl Into<MaArg>) -> Result<MaskedArray> {
    fix_invalid_with(a, &FixInvalidOpts::default())
}

/// `np.ma.fix_invalid(a, mask, copy, fill_value)`
pub fn fix_invalid_with(a: impl Into<MaArg>, opts: &FixInvalidOpts) -> Result<MaskedArray> {
    let array_opts =
        MaskedArrayOpts { mask: opts.mask.clone(), copy: opts.copy, ..Default::default() };
    let mut a = MaskedArray::new_with(a, &array_opts)?;
    let invalid = umath::logical_not(umath::isfinite(a.data())?)?;
    if !truth(&invalid.any(None)?)? {
        return Ok(a);
    }
    match a.mask() {
        Mask::NoMask => a.set_raw_mask(invalid.copy()?),
        Mask::Array(m) => ufuncs::BITWISE_OR.call_into([m.into(), (&invalid).into()], m)?,
    }
    let value = match opts.fill_value.as_ref().filter(|v| !v.is_none()) {
        Some(value) => value.to_nested(a.dtype())?,
        None => Nested::Scalars(a.fill_value()?),
    };
    a.data().set_index(&[Index::Array(invalid)], value)?;
    Ok(a)
}
