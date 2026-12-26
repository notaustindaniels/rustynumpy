//! Conversions from and to objects, one element at a time through the runtime:
//! `object_to_any`, `any_to_object` of `dtype_transfer.c`, their resolvers in
//! `convert_datatype.c`, and `find_descriptor_from_array` of `array_coercion.c`.

use super::{CastInfo, CastLevel, CastLoop, CastOpts};
use crate::array::NdArray;
use crate::bail;
use crate::create::Nested;
use crate::dtype::{DType, DTypeClass, TypeNum, promote_types};
use crate::error::Result;
use crate::object::{ObjectRef, runtime};

/// See [`super::cast_info`].
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    if to == TypeNum::Object {
        let level = if from.num() == TypeNum::Object { CastLevel::No } else { CastLevel::Safe };
        return Ok(Some(CastInfo::new(DType::OBJECT, level)));
    }
    let to = match given {
        Some(given) => given.clone(),
        // The objects would have to be looked at. `StringDType` holds texts of any length.
        None if to.is_parametric() && to != TypeNum::VString => bail!(
            Type,
            "casting from object to the parametric DType {to} requires the specified output dtype \
             instance. This may be a NumPy issue, since the correct instance should be discovered \
             automatically, however."
        ),
        None => to.default_dtype(),
    };
    Ok(Some(CastInfo::new(to, CastLevel::Unsafe)))
}

/// See [`super::get_cast`].
pub(super) fn cast_loop(from: &DType, to: &DType, opts: CastOpts) -> Result<CastLoop> {
    if opts.same_value {
        bail!(NotImplemented, "'same_value' casting not supported yet for {from:?} to {to:?}");
    }
    let is_source = from.num() == TypeNum::Object;
    let dtype = if is_source { to.clone() } else { from.clone() };
    let kernel = move |src: *const u8, src_stride, dst: *mut u8, dst_stride, n| {
        let runtime = runtime();
        for i in 0..n as isize {
            let (src, dst) =
                (src.wrapping_offset(i * src_stride), dst.wrapping_offset(i * dst_stride));
            // SAFETY: both are initialised elements, according to the contract of `CastFn`. The
            // object is a reference of our own, because its conversion may run any code.
            unsafe {
                if is_source {
                    runtime.store(&ObjectRef::load(src), &dtype, dst)?;
                } else {
                    runtime.load(&dtype, src)?.store(dst);
                }
            }
        }
        Ok(())
    };
    // What a conversion finds, it reports itself.
    Ok(CastLoop::from_closure(kernel).no_fpe())
}

/// `a.astype(dtype)` for a subarray dtype and an array of objects: every object is taken apart,
/// or repeated, to fill a whole subarray. The memory of the result is in C order.
pub(crate) fn to_subarrays(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    let runtime = runtime();
    let out = NdArray::zeros(a.shape(), dtype)?;
    for i in 0..a.size() {
        // SAFETY: an element of an array of objects, and the subarray at the same position of a
        // new array.
        let (mut object, dst) =
            unsafe { (ObjectRef::load(a.ptr_flat(i)), out.data_ptr().add(i * dtype.itemsize())) };
        match Nested::from_object(&object)?.content() {
            Nested::Array(value) if value.ndim() == 0 && value.dtype().fields().is_some() => {
                bail!(Type, "Cannot cast array data from {:?} to {dtype:?}.", value.dtype());
            }
            // Conversions of NumPy scalars start from their value, those of `void` do not.
            Nested::Scalars(value) if value.ndim() == 0 && value.dtype().num() != TypeNum::Void => {
                // SAFETY: the only element of the array.
                object = unsafe { runtime.load(value.dtype(), value.data_ptr())? };
            }
            _ => {}
        }
        // SAFETY: as above.
        unsafe { runtime.store(&object, dtype, dst)? };
    }
    Ok(out)
}

/// Dtype of class `to` that can hold all objects in `a`
/// (`find_descriptor_from_array`).
pub(super) fn discover_dtype(a: &NdArray, to: DTypeClass) -> Result<DType> {
    let mut found: Option<DType> = None;
    for i in 0..a.size() {
        // SAFETY: an element of an array of objects.
        let object = unsafe { ObjectRef::load(a.ptr_flat(i)) };
        let dtype = runtime().discover_dtype(&object, to)?;
        found = Some(match found {
            None => dtype,
            Some(old) if old.is_same(&dtype) => old,
            Some(old) => promote_types(&dtype, &old)?,
        });
    }
    Ok(found.unwrap_or_else(|| match to.type_num() {
        // Without any length there would be nothing to look at.
        Some(TypeNum::String) => DType::bytes(1),
        Some(TypeNum::Unicode) => DType::str_(1),
        Some(TypeNum::Void) => DType::void(8),
        _ => to.default_dtype(),
    }))
}
