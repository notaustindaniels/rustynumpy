//! Layout and checks of structured dtypes (`_convert_from_array_descr`,
//! `_convert_from_dict`, `ensure_dtype_nbo`, ...).

use super::{DType, Field};
use crate::error::Result;

impl DType {
    /// Structured dtype with explicit offsets. Checks what
    /// [`DType::struct_unchecked`] assumes.
    pub fn structured(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        aligned: bool,
    ) -> Result<DType> {
        let _ = (fields, itemsize, alignment, aligned);
        crate::bail!(NotImplemented, "structured dtypes are not implemented yet")
    }
}
