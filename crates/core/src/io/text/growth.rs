//! How much memory to add when a row, a line or an array gets longer (`growth.c`).

/// `grow_size_and_multiply`: a size that is larger than `size` by at least `min_grow`, a power of
/// two, and by about a quarter, but not by more than 2^20 or so. Also returns the number of bytes
/// of that many items; `None` if these are too many.
pub(super) fn grow(size: usize, min_grow: usize, itemsize: usize) -> Option<(usize, usize)> {
    debug_assert!(min_grow.is_power_of_two());
    let growth = size >> 2;
    let new = if growth <= min_grow {
        size.checked_add(min_grow)?
    } else {
        // This clears one bit and does not round down to a multiple, as in NumPy.
        size.checked_add(growth.min(1 << 20) + min_grow - 1)? & !min_grow
    };
    let bytes = new.checked_mul(itemsize)?;
    (new <= isize::MAX as usize && bytes <= isize::MAX as usize).then_some((new, bytes))
}
