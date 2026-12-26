//! `np.copyto` (`multiarraymodule.c`, `npy_update_operand_for_scalar`).

use super::setitem::{python_type, weak_to_array};
use crate::args::Casting;
use crate::array::{NdArray, assign_with, require_cast};
use crate::dtype::{DType, TypeNum, common_class};
use crate::error::{Error, Result};
use crate::operand::{Operand, WeakScalar};

/// Options of [`copyto_with`].
#[derive(Clone, Debug)]
pub struct CopytoOpts {
    /// Which conversions are allowed.
    pub casting: Casting,
    /// Copy only where this is true. It is broadcast to the target.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CopytoOpts {
    fn default() -> Self {
        CopytoOpts { casting: Casting::SameKind, where_: None, __more: () }
    }
}

/// Copy values into an array, broadcasting them: `np.copyto(dst, src)`. Fails if
/// the conversion loses more than precision.
///
/// ```
/// use rustynumpy_core::{NdArray, create::copyto};
/// let a = NdArray::from_vec(vec![1, 2, 3]);
/// copyto(&a, 7)?;
/// assert_eq!(a.to_vec::<i32>()?, [7, 7, 7]);
/// assert!(copyto(&a, &NdArray::from_vec(vec![1.5])).is_err());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn copyto(dst: &NdArray, src: impl Into<Operand>) -> Result<()> {
    copyto_with(dst, src, &CopytoOpts::default())
}

/// `np.copyto(dst, src, casting, where)`
pub fn copyto_with(dst: &NdArray, src: impl Into<Operand>, opts: &CopytoOpts) -> Result<()> {
    opts.casting.reject_same_value()?;
    let src = match src.into() {
        Operand::Array(a) => a,
        Operand::Weak(v) => number_for(&v, dst.dtype(), opts.casting)?,
    };
    let mask = match &opts.where_ {
        Some(m) if !m.dtype().num().is_bool() => {
            require_cast(m.dtype(), &DType::BOOL, Casting::Safe, m.ndim() == 0)?;
            Some(m.astype(DType::BOOL)?)
        }
        m => m.clone(),
    };
    assign_with(dst, &src, opts.casting, mask.as_ref())
}

/// `npy_find_descr_for_scalar`: the dtype a plain number takes next to `other`.
fn dtype_beside(value: &WeakScalar, other: &DType) -> DType {
    let own = value.discovered_dtype();
    if own.class() == other.class() {
        return own;
    }
    match common_class(value.class(), other.class()) {
        Ok(common) if common != own.class() => common.default_dtype(),
        _ => own,
    }
}

/// The array a plain number becomes on its way into an array of `dtype`.
pub(crate) fn number_for(value: &WeakScalar, dtype: &DType, casting: Casting) -> Result<NdArray> {
    let is_nan = matches!(value, WeakScalar::Float(v) if v.is_nan());
    let to = if dtype.num() == TypeNum::TimeDelta && !is_nan {
        dtype.clone()
    } else {
        dtype_beside(value, dtype)
    };
    if casting == Casting::Equiv
        && to.num() != TypeNum::Object
        && !to.is_equivalent(&value.discovered_dtype())
    {
        return Err(Error::type_(format!(
            "cannot cast Python {} to {to} under the casting rule 'equiv'",
            python_type(value)
        )));
    }
    weak_to_array(value, &to)
}
