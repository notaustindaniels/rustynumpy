//! Creation of arrays: `np.array` on Rust values, `full`, `arange`,
//! `concatenate`, `copyto`, ...

use crate::array::NdArray;
use crate::cast::{self, CastOpts};
use crate::dtype::DType;
use crate::error::Result;
use crate::operand::WeakScalar;

/// See [`WeakScalar::to_array`].
pub(crate) fn weak_to_array(value: &WeakScalar, dtype: &DType) -> Result<NdArray> {
    // Range checks and objects are still missing.
    let natural = match value {
        WeakScalar::Int(v) => match (v.as_i64(), v.as_u64()) {
            (Some(v), _) => NdArray::from_elem(v),
            (_, Some(v)) => NdArray::from_elem(v),
            _ => crate::bail!(NotImplemented, "{v} as {dtype:?} is not implemented yet"),
        },
        WeakScalar::Float(v) => NdArray::from_elem(*v),
        WeakScalar::Complex(v) => NdArray::from_elem(*v),
    };
    if natural.dtype().is_same(dtype) {
        return Ok(natural);
    }
    let out = NdArray::zeros((), dtype)?;
    let kernel = cast::get_cast(natural.dtype(), dtype, CastOpts::default())?;
    unsafe { kernel.call(natural.data_ptr(), 0, out.data_ptr(), 0, 1)? };
    Ok(out)
}
