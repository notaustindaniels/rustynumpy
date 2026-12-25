//! Indexing with arrays, masks and field names (`mapping.c`).

use super::Index;
use crate::array::NdArray;
use crate::error::Result;
use crate::operand::Operand;

/// `a[index]`
pub fn get(a: &NdArray, index: &[Index]) -> Result<NdArray> {
    crate::bail!(NotImplemented, "{a:?}[{index:?}] is not implemented yet")
}

/// `a[index] = value`
pub fn set(a: &NdArray, index: &[Index], value: &Operand) -> Result<()> {
    crate::bail!(NotImplemented, "{a:?}[{index:?}] = {value:?} is not implemented yet")
}
