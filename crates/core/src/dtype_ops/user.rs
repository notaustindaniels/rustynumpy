//! Registered dtypes: what their class provides (`usertypes.c`).

use std::cmp::Ordering;

use smallvec::{SmallVec, smallvec};

use super::{DTypeOps, text};
use crate::cast::{self, CastOpts};
use crate::dtype::{DType, DTypeClass};
use crate::error::Result;

/// The operations of the class. Elements in foreign byte order are converted
/// first, as NumPy does before it calls them. A dtype without `nonzero` is true if any
/// byte is set (`_default_nonzero`), in whatever order.
pub(super) fn ops(dtype: &DType) -> DTypeOps {
    let own = provided(dtype);
    if !dtype.is_swapped() {
        return DTypeOps { nonzero: own.nonzero.or(Some(text::any_byte)), ..own };
    }
    DTypeOps {
        compare: own.compare.map(|_| compare as _),
        nonzero: Some(if own.nonzero.is_some() { nonzero } else { text::any_byte }),
        argmax: own.argmax.map(|_| argmax as _),
        argmin: own.argmin.map(|_| argmin as _),
    }
}

fn provided(dtype: &DType) -> DTypeOps {
    match dtype.class() {
        DTypeClass::User(class) => *class.get().ops(),
        _ => DTypeOps::default(),
    }
}

/// Memory for converted elements, on the stack if it is only one.
type Buffer = SmallVec<[u8; 32]>;

/// `n` elements converted to the native dtype.
unsafe fn native(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<(DType, Buffer)> {
    let to = dtype.to_native();
    let size = to.itemsize();
    let mut buffer: Buffer = smallvec![0; n * size];
    let kernel = cast::get_cast(dtype, &to, CastOpts::default())?;
    unsafe { kernel.call(p, stride, buffer.as_mut_ptr(), size as isize, n) }?;
    Ok((to, buffer))
}

const PROVIDED: &str = "only offered if the class has it";

unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    unsafe {
        let ((to, a), (_, b)) = (native(dtype, a, 0, 1)?, native(dtype, b, 0, 1)?);
        provided(dtype).compare.expect(PROVIDED)(&to, a.as_ptr(), b.as_ptr())
    }
}
unsafe fn nonzero(dtype: &DType, p: *const u8) -> Result<bool> {
    unsafe {
        let (to, a) = native(dtype, p, 0, 1)?;
        provided(dtype).nonzero.expect(PROVIDED)(&to, a.as_ptr())
    }
}
unsafe fn argmax(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<usize> {
    unsafe {
        let (to, a) = native(dtype, p, stride, n)?;
        provided(dtype).argmax.expect(PROVIDED)(&to, a.as_ptr(), to.itemsize() as isize, n)
    }
}
unsafe fn argmin(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<usize> {
    unsafe {
        let (to, a) = native(dtype, p, stride, n)?;
        provided(dtype).argmin.expect(PROVIDED)(&to, a.as_ptr(), to.itemsize() as isize, n)
    }
}
