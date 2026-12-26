//! Arguments of functions on masked arrays (`ma/core.py`).

use rustynumpy_core::create::{self, ArrayOpts, IntoArray, Nested};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, NdArray, Operand, Result, TypeNum, bail};

use super::{MASKED, MaskedArray, MaskedConstant, MaskedValue};
use crate::masks::Mask;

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
            MaskedValue::Value(a) if a.ndim() > 0 => MaArg::Nested(Nested::Array(a)),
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
                create::array_with(self.converted(&dtype)?, opts)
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
            MaArg::List(_) | MaArg::Tuple(_) if self.has_masked_elements()? => {
                self.converted(dtype)?
            }
            MaArg::List(_) | MaArg::Tuple(_) => self.plain(),
        })
    }

    /// Is this a masked array or an array, in contrast to values and lists?
    pub(super) fn is_array(&self) -> bool {
        matches!(self, MaArg::Masked | MaArg::Array(_) | MaArg::Nested(Nested::Array(_)))
    }

    /// The first level of a list.
    pub(crate) fn as_list(&self) -> Option<&[MaArg]> {
        match self {
            MaArg::List(v) | MaArg::Tuple(v) => Some(v),
            _ => None,
        }
    }

    /// Is there a masked array without dimensions in this list whose element is masked?
    pub(super) fn has_masked_elements(&self) -> Result<bool> {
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

    /// The values on their way into an array of the given dtype. `np.array` asks masked elements
    /// for a Python number, which gives NaN or an error, unless the dtype can do without.
    pub(super) fn converted(&self, dtype: &DType) -> Result<Nested> {
        let list = |items: &[MaArg], tuple: bool| -> Result<Vec<Nested>> {
            let fields = dtype.fields().filter(|f| tuple && f.len() == items.len());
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

/// Is anything in the mask true, in any field?
pub(crate) fn any_true(mask: &Mask) -> Result<bool> {
    match mask {
        Mask::NoMask => Ok(false),
        Mask::Array(m) if m.dtype().num().is_bool() => m.any(None)?.item(),
        Mask::Array(m) => crate::masks::flatten_mask(m)?.any(None)?.item(),
    }
}
