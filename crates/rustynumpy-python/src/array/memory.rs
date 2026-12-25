//! Array memory and `np.core.multiarray.set_handler` (`alloc.c`).

use super::ArrayObject;
use crate::prelude::*;

pub unsafe fn free_data(_py: Python<'_>, array: *mut ArrayObject) {
    // SAFETY: the array owns the block.
    unsafe { libc::free((*array).data.cast()) };
}
