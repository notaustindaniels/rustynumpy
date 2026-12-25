//! Dtypes from text: type strings, comma strings and scalar type names
//! (`descriptor.c`, `_core/_internal.py`).

use super::{DType, TypeNum};
use crate::error::{Error, Result};

/// Everything that names a dtype: a [`DType`], a [`TypeNum`] or text such as
/// `"f8"`, `">i4, S3"` or `"datetime64[ns]"`.
pub trait IntoDType {
    fn into_dtype(self) -> Result<DType>;
}
impl IntoDType for DType {
    fn into_dtype(self) -> Result<DType> {
        Ok(self)
    }
}
impl IntoDType for &DType {
    fn into_dtype(self) -> Result<DType> {
        Ok(self.clone())
    }
}
impl IntoDType for TypeNum {
    fn into_dtype(self) -> Result<DType> {
        Ok(DType::builtin(self))
    }
}
impl IntoDType for &str {
    fn into_dtype(self) -> Result<DType> {
        self.parse()
    }
}

impl std::str::FromStr for DType {
    type Err = Error;
    fn from_str(text: &str) -> Result<DType> {
        // Single type characters only; the full syntax is still missing.
        let mut chars = text.chars();
        match (chars.next().and_then(TypeNum::from_char), chars.next()) {
            (Some(num), None) if num.is_number() => Ok(DType::builtin(num)),
            _ => crate::bail!(NotImplemented, "np.dtype({text:?}) is not implemented yet"),
        }
    }
}
