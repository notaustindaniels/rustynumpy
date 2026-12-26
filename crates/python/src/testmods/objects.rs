//! Casts between objects and the dtypes of the test modules (`object_to_any_get_loop` and
//! `any_to_object_get_loop` of `_core/src/multiarray/dtype_transfer.c`), which NumPy adds to every
//! registered dtype.

use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop};
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::object::{ObjectRef, runtime};

/// The cast if one of the dtypes is that of objects.
pub fn cast_info(from: &DType, to: &DType) -> Option<CastInfo> {
    let level = match (from.num(), to.num()) {
        (_, TypeNum::Object) => CastLevel::Safe,
        (TypeNum::Object, _) => CastLevel::Unsafe,
        _ => return None,
    };
    Some(CastInfo::new(to.clone(), level))
}

/// The kernel for [`cast_info`].
pub fn cast_loop(from: &DType, to: &DType) -> Option<CastLoop> {
    cast_info(from, to)?;
    let (from, to) = (from.clone(), to.clone());
    let kernel = move |src: *const u8, src_stride, dst: *mut u8, dst_stride, n| {
        let runtime = runtime();
        for i in 0..n as isize {
            let (src, dst) =
                (src.wrapping_offset(i * src_stride), dst.wrapping_offset(i * dst_stride));
            // SAFETY: the caller passes `n` elements on each side. The object is a reference of our
            // own, because its conversion may run any code.
            unsafe {
                match from.num() {
                    TypeNum::Object => runtime.store(&ObjectRef::load(src), &to, dst)?,
                    _ => runtime.load(&from, src)?.store(dst),
                }
            }
        }
        Ok(())
    };
    Some(CastLoop::from_closure(kernel).no_fpe())
}
