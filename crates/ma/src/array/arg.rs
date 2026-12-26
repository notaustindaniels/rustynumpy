//! Arguments of functions on masked arrays (`ma/core.py`).

use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::create::{self, ArrayOpts, IntoArray, Nested};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, NdArray, Operand, Result, Scalar, TypeNum, bail};

use super::fill::entries;
use super::{MASKED, MaskedArray, MaskedConstant, MaskedValue};
use crate::masks::{Mask, is_structured, mask_or, type_name};

/// What functions of `numpy.ma` take as data: a masked array, the constant [`MASKED`], or
/// anything that converts to an array ([`IntoArray`]).
///
/// Python lists can hold masked arrays or the constant next to other values. In Rust these are
/// made with [`MaArg::list`]:
///
/// ```
/// use rustynumpy_ma::{MaArg, MaskedArray};
/// let x = MaskedArray::new(MaArg::list([1.5.into(), MaArg::Masked, 2.5.into()]))?;
/// assert_eq!(x.count(None)?.item::<i64>()?, 2);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant, reason = "arguments live as long as one call")]
pub enum MaArg {
    /// `np.ma.masked`
    Masked,
    /// A masked array.
    Array(MaskedArray),
    /// Values without a mask. Arrays are `Nested::Array`.
    Nested(Nested),
    /// A list that may have masked values in it.
    List(Vec<MaArg>),
    /// Like `List`, or a record if the dtype has fields.
    Tuple(Vec<MaArg>),
}

impl<T: IntoArray> From<T> for MaArg {
    fn from(v: T) -> MaArg {
        MaArg::Nested(v.into_nested())
    }
}
impl From<MaskedArray> for MaArg {
    fn from(v: MaskedArray) -> MaArg {
        MaArg::Array(v)
    }
}
impl From<&MaskedArray> for MaArg {
    fn from(v: &MaskedArray) -> MaArg {
        MaArg::Array(v.clone())
    }
}
impl From<MaskedConstant> for MaArg {
    fn from(_: MaskedConstant) -> MaArg {
        MaArg::Masked
    }
}
impl From<MaskedValue> for MaArg {
    fn from(v: MaskedValue) -> MaArg {
        match v {
            MaskedValue::Masked => MaArg::Masked,
            MaskedValue::Value(a) => MaArg::Nested(Nested::Scalars(a)),
            MaskedValue::Array(a) => MaArg::Array(a),
            MaskedValue::Record(r) => MaArg::Array(r.into_array()),
        }
    }
}
impl From<&MaskedValue> for MaArg {
    fn from(v: &MaskedValue) -> MaArg {
        v.clone().into()
    }
}
impl From<&MaArg> for MaArg {
    fn from(v: &MaArg) -> MaArg {
        v.clone()
    }
}

impl MaArg {
    /// A list of masked arrays and other values.
    pub fn list<T: Into<MaArg>>(items: impl IntoIterator<Item = T>) -> MaArg {
        MaArg::List(items.into_iter().map(Into::into).collect())
    }

    /// A tuple of masked arrays and other values.
    pub fn tuple<T: Into<MaArg>>(items: impl IntoIterator<Item = T>) -> MaArg {
        MaArg::Tuple(items.into_iter().map(Into::into).collect())
    }

    /// `v is np.ma.masked`
    pub fn is_masked_constant(&self) -> bool {
        matches!(self, MaArg::Masked)
    }

    /// The masked array, if it is one. The constant counts, as `isinstance` says.
    pub fn as_masked_array(&self) -> Option<MaskedArray> {
        match self {
            MaArg::Masked => Some(MASKED.to_array()),
            MaArg::Array(a) => Some(a.clone()),
            _ => None,
        }
    }

    /// The mask of a masked array, `nomask` for everything else (`np.ma.getmask`).
    pub fn mask(&self) -> Mask {
        match self {
            MaArg::Masked => Mask::Array(NdArray::from_elem(true)),
            MaArg::Array(a) => a.mask().clone(),
            _ => Mask::NoMask,
        }
    }

    /// The dtype of arrays, masked arrays and NumPy scalars. Lists and plain numbers have none.
    pub fn array_dtype(&self) -> Option<DType> {
        match self {
            MaArg::Masked => Some(DType::F64),
            MaArg::Array(a) => Some(a.dtype().clone()),
            MaArg::Nested(Nested::Array(a) | Nested::Scalars(a)) => Some(a.dtype().clone()),
            _ => None,
        }
    }

    /// The data without the mask, as an array (`np.ma.getdata`, `np.asarray`). Arrays share
    /// their memory. Masked values in lists become NaN, with a warning.
    pub fn to_ndarray(&self) -> Result<NdArray> {
        self.to_ndarray_with(&ArrayOpts { copy: None, ..Default::default() })
    }

    /// `np.array(self, ...)`, without the mask.
    pub fn to_ndarray_with(&self, opts: &ArrayOpts) -> Result<NdArray> {
        match self {
            MaArg::Masked => create::array_with(MASKED.to_array().data(), opts),
            MaArg::Array(a) => create::array_with(a.data(), opts),
            MaArg::Nested(v) => create::array_with(v.clone(), opts),
            MaArg::List(_) | MaArg::Tuple(_) => {
                let dtype = match &opts.dtype {
                    Some(dtype) => dtype.clone(),
                    None if !self.has_masked_elements()? => {
                        return create::array_with(self.plain(), opts);
                    }
                    None => create::array(self.plain())?.dtype().clone(),
                };
                if opts.copy == Some(false) {
                    // An error, which comes before the warnings for masked elements.
                    create::array_with(Nested::List(Vec::new()), opts)?;
                }
                create::array_with(self.to_nested_within(&dtype, MAXDIMS)?, opts)
            }
        }
    }

    /// The data for a ufunc: plain numbers stay weak (NEP 50).
    pub fn to_operand(&self) -> Result<Operand> {
        if let MaArg::Nested(v) = self {
            match v {
                Nested::Int(v) => return Ok(v.clone().into()),
                Nested::Values(a) if a.ndim() == 0 => match a.dtype().kind() {
                    'i' => return Ok(a.item::<i64>()?.into()),
                    'f' => return Ok(a.item::<f64>()?.into()),
                    'c' => return Ok(a.item::<rustynumpy_core::c128>()?.into()),
                    _ => {}
                },
                _ => {}
            }
        }
        Ok(self.to_ndarray()?.into())
    }

    /// The value to assign to elements of the given dtype, without its mask.
    pub(crate) fn to_nested(&self, dtype: &DType) -> Result<Nested> {
        Ok(match self {
            MaArg::Masked => Nested::Array(MASKED.to_array().data().clone()),
            MaArg::Array(a) => Nested::Array(a.data().clone()),
            MaArg::Nested(v) => v.clone(),
            MaArg::List(_) | MaArg::Tuple(_) => self.converted(dtype)?,
        })
    }

    /// [`to_nested`](MaArg::to_nested) for a target with `ndim` axes. Lists of different lengths are
    /// an error before the conversion of masked elements.
    pub(super) fn to_nested_within(&self, dtype: &DType, ndim: usize) -> Result<Nested> {
        if self.as_list().is_some() && self.has_masked_elements()? {
            create::check_regular(&self.plain(), dtype, ndim)?;
        }
        self.to_nested(dtype)
    }

    /// The first level of a list.
    pub(crate) fn as_list(&self) -> Option<&[MaArg]> {
        match self {
            MaArg::List(v) | MaArg::Tuple(v) => Some(v),
            _ => None,
        }
    }

    /// Is there a masked array without dimensions in this list whose element is masked?
    pub(crate) fn has_masked_elements(&self) -> Result<bool> {
        Ok(match self {
            MaArg::Masked => true,
            MaArg::Array(a) => a.ndim() == 0 && any_true(a.mask())?,
            MaArg::Nested(_) => false,
            MaArg::List(v) | MaArg::Tuple(v) => {
                for item in v {
                    if item.has_masked_elements()? {
                        return Ok(true);
                    }
                }
                false
            }
        })
    }

    /// The values without their masks.
    pub(super) fn plain(&self) -> Nested {
        match self {
            MaArg::Masked => Nested::Array(MASKED.to_array().data().clone()),
            MaArg::Array(a) => Nested::Array(a.data().clone()),
            MaArg::Nested(v) => v.clone(),
            MaArg::List(v) => Nested::List(v.iter().map(MaArg::plain).collect()),
            MaArg::Tuple(v) => Nested::Tuple(v.iter().map(MaArg::plain).collect()),
        }
    }

    /// The values, with NaN for each masked element.
    pub(super) fn plain_or_nan(&self) -> Result<Nested> {
        let list = |v: &[MaArg]| v.iter().map(MaArg::plain_or_nan).collect::<Result<_>>();
        Ok(match self {
            MaArg::List(v) => Nested::List(list(v)?),
            MaArg::Tuple(v) => Nested::Tuple(list(v)?),
            v if v.has_masked_elements()? => f64::NAN.into_nested(),
            v => v.plain(),
        })
    }

    /// Python's `None`, which is no value for most arguments.
    pub(crate) fn is_none(&self) -> bool {
        matches!(self, MaArg::Nested(Nested::Values(a) | Nested::Scalars(a))
            if a.ndim() == 0
                && matches!(a.to_scalar(), Ok(Scalar::Object(v)) if v.as_raw().is_null()))
    }

    /// Is this a masked array of one element that is no time, but wanted as one?
    fn is_no_time(&self, dtype: &DType) -> bool {
        let dtype = dtype.subarray_parts().map_or(dtype, |(base, _)| base);
        let (ndim, own) = match self {
            MaArg::Array(a) => (a.ndim(), a.dtype().num()),
            _ => (0, TypeNum::Double),
        };
        dtype.num().is_datetime() && ndim == 0 && !own.is_datetime()
    }

    /// The values on their way into an array of the given dtype. `np.array` asks masked elements
    /// for a Python number, which gives NaN or an error, unless the dtype can do without.
    pub(super) fn converted(&self, dtype: &DType) -> Result<Nested> {
        let list = |items: &[MaArg], tuple: bool| -> Result<Vec<Nested>> {
            let fields = dtype.fields().filter(|_| tuple);
            if fields.is_some_and(|f| f.len() != items.len()) {
                // The error for the wrong length comes before all others.
                return Ok(items.iter().map(MaArg::plain).collect());
            }
            let mut out = Vec::with_capacity(items.len());
            let mut checked = fields.is_some();
            for (i, item) in items.iter().enumerate() {
                if !checked && item.has_masked_elements()? {
                    // An error of an earlier element comes first.
                    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
                    create::array_with(Nested::List(out.clone()), &opts)?;
                    checked = true;
                }
                out.push(item.converted(fields.as_ref().map_or(dtype, |f| &f[i].dtype))?);
            }
            Ok(out)
        };
        match self {
            MaArg::List(v) => return Ok(Nested::List(list(v, false)?)),
            MaArg::Tuple(v) => return Ok(Nested::Tuple(list(v, true)?)),
            // Dates and time spans are not made of masked arrays with other elements. This number
            // of Python has the same error, at the time when it is written.
            MaArg::Masked | MaArg::Array(_) if self.is_no_time(dtype) => {
                return Ok(0.0.into_nested());
            }
            _ if !self.has_masked_elements()? => return Ok(self.plain()),
            _ => {}
        }
        match dtype.kind() {
            'f' if dtype.num() != TypeNum::LongDouble => {
                warnings::warn(Category::User, "Warning: converting a masked element to nan.")?;
                Ok(f64::NAN.into_nested())
            }
            'i' | 'u' => bail!(Mask, "Cannot convert masked element to a Python int."),
            // The text of a masked array is that of the constant.
            'T' => Ok("--".into_nested()),
            _ => Ok(self.plain()),
        }
    }
}

/// `bool(a)`: an error unless there is exactly one element. That can have fields, of which one has
/// to be true.
pub(crate) fn truth(a: &NdArray) -> Result<bool> {
    truth_value(a)
}

/// `bool(a < b)`
pub(crate) fn is_less(a: &MaArg, b: &MaArg) -> Result<bool> {
    compare_values(a, b, CmpOp::Lt)
}

/// Is this an array or a scalar of NumPy, which decide themselves how they are compared?
fn is_numpy(v: &MaArg) -> bool {
    match v {
        MaArg::Masked | MaArg::Array(_) | MaArg::Nested(Nested::Array(_)) => true,
        MaArg::Nested(Nested::Scalars(a)) => a.ndim() > 0 || a.dtype().kind() != 'O',
        _ => false,
    }
}

/// Is the type of `b` a special case of that of `a`? Python asks such an operand first. Scalars of
/// NumPy count as arrays, which they become for the comparison.
fn is_subtype(b: &MaArg, a: &MaArg) -> bool {
    match (a, b) {
        (MaArg::Nested(_), MaArg::Masked | MaArg::Array(_)) => is_numpy(a),
        (MaArg::Array(_), MaArg::Masked) => true,
        _ => false,
    }
}

/// `a.__lt__(b)` and the like for the other operators. `None` stands for `NotImplemented`.
fn ask(a: &MaArg, b: &MaArg, op: CmpOp) -> Result<Option<NdArray>> {
    if let Some(x) = a.as_masked_array() {
        // Masks with fields have no order.
        let mask = mask_or(x.mask(), b.mask())?;
        let has_fields = mask.as_array().is_some_and(|m| is_structured(m.dtype()));
        if has_fields && !matches!(op, CmpOp::Eq | CmpOp::Ne) {
            return Ok(None);
        }
        return x.data().rich_compare(&b.to_ndarray()?.into(), op).map(Some);
    }
    let kind = |v: &MaArg| match v {
        MaArg::Nested(Nested::Values(a) | Nested::Scalars(a)) if a.ndim() == 0 => a.dtype().kind(),
        _ => '-',
    };
    // Texts leave everything but texts to the other operand.
    if !is_numpy(a) || matches!(kind(a), 'S' | 'U') && kind(a) != kind(b) {
        return Ok(None);
    }
    a.to_ndarray()?.rich_compare(&b.to_operand()?, op).map(Some)
}

/// The entries of a list or a tuple.
fn items(v: &MaArg) -> Result<Option<Vec<MaArg>>> {
    Ok(match v {
        MaArg::List(v) | MaArg::Tuple(v) => Some(v.clone()),
        MaArg::Nested(v) => {
            entries(v)?.map(|v| v.into_iter().map(MaArg::Nested).collect::<Vec<_>>())
        }
        _ => None,
    })
}

/// `bool(a < b)` or `bool(a == b)` for anything that Python can compare.
fn compare_values(a: &MaArg, b: &MaArg, op: CmpOp) -> Result<bool> {
    if is_numpy(a) || is_numpy(b) {
        let mirrored = if op == CmpOp::Lt { CmpOp::Gt } else { op };
        let result = if is_subtype(b, a) {
            ask(b, a, mirrored)?.map_or_else(|| ask(a, b, op), |v| Ok(Some(v)))?
        } else {
            ask(a, b, op)?.map_or_else(|| ask(b, a, mirrored), |v| Ok(Some(v)))?
        };
        let Some(result) = result else {
            return not_comparable(a, b, op);
        };
        // An array of masked elements still counts with their values, a single one is `masked`.
        let masked = result.ndim() == 0 && (any_true(&a.mask())? || any_true(&b.mask())?);
        return Ok(!masked && truth(&result)?);
    }
    if let (Some(a), Some(b)) = (items(a)?, items(b)?) {
        // Lists: the first entries that differ decide.
        for (a, b) in a.iter().zip(&b) {
            let same = matches!((a, b), (MaArg::Masked, MaArg::Masked));
            if !same && !compare_values(a, b, CmpOp::Eq)? {
                return if op == CmpOp::Eq { Ok(false) } else { compare_values(a, b, op) };
            }
        }
        return Ok(if op == CmpOp::Eq { a.len() == b.len() } else { a.len() < b.len() });
    }
    let (plain_a, plain_b) = (a.plain(), b.plain());
    let (less, equal) = match (constant(&plain_a), constant(&plain_b)) {
        (Some(Scalar::Str(a)), Some(Scalar::Str(b))) => (a < b, a == b),
        (Some(Scalar::Bytes(a)), Some(Scalar::Bytes(b))) => (a < b, a == b),
        (x, y) => {
            let (x, y) = (type_of(&plain_a, x), type_of(&plain_b, y));
            let known = |t| matches!(t, "bool" | "int" | "float" | "object");
            let known = |t| known(t) || op == CmpOp::Eq && t == "complex";
            if known(x) && known(y) {
                return truth(&a.to_ndarray()?.rich_compare(&b.to_operand()?, op)?);
            }
            return not_comparable(a, b, op);
        }
    };
    Ok(if op == CmpOp::Eq { equal } else { less })
}

/// The result for operands of which none knows the other.
fn not_comparable(a: &MaArg, b: &MaArg, op: CmpOp) -> Result<bool> {
    if op == CmpOp::Eq {
        return Ok(false);
    }
    let name = |v: &MaArg| match v {
        MaArg::Masked => "MaskedConstant",
        MaArg::Array(_) => "MaskedArray",
        MaArg::Nested(Nested::Array(_)) => "numpy.ndarray",
        MaArg::Nested(Nested::Scalars(a)) if a.ndim() == 0 && a.dtype().kind() == 'U' => {
            "numpy.str_"
        }
        MaArg::Nested(Nested::Scalars(a)) if a.ndim() == 0 && a.dtype().kind() == 'S' => {
            "numpy.bytes_"
        }
        v => {
            let v = v.plain();
            type_of(&v, constant(&v))
        }
    };
    bail!(Type, "'<' not supported between instances of '{}' and '{}'", name(a), name(b))
}

/// A value of Python that is no list.
fn constant(v: &Nested) -> Option<Scalar> {
    match v {
        Nested::Values(a) | Nested::Scalars(a) if a.ndim() == 0 => a.to_scalar().ok(),
        _ => None,
    }
}

/// Name of the Python type of a value, and `object` for a type that is not known here.
fn type_of(v: &Nested, constant: Option<Scalar>) -> &'static str {
    match (v, constant) {
        (Nested::List(_), _) => "list",
        (Nested::Tuple(_), _) => "tuple",
        (Nested::Values(a), _) if a.ndim() > 0 => "list",
        (_, Some(Scalar::Object(v))) if v.as_raw().is_null() => "NoneType",
        (_, Some(Scalar::Object(_))) => "object",
        (Nested::Values(a), _) => type_name(a),
        _ => "int",
    }
}

/// Is anything in the mask true, in any field?
pub(crate) fn any_true(mask: &Mask) -> Result<bool> {
    match mask {
        Mask::NoMask => Ok(false),
        Mask::Array(m) if m.dtype().num().is_bool() => m.any(None)?.item(),
        Mask::Array(m) => crate::masks::flatten_mask(m)?.any(None)?.item(),
    }
}
