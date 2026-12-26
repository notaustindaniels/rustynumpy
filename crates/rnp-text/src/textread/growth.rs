//! Growth of buffers, ported from `textreading/growth.c`.

/// `grow_size_and_multiply`: enlarges a number of elements by 25%, but by at
/// least `min_grow`, which must be a power of two, and by at most about 2^20.
///
/// Returns the new number of elements and the number of bytes for elements of
/// size `itemsize`, or `None` if they do not fit into an `isize`.
pub fn grow_size_and_multiply(
    size: usize,
    min_grow: usize,
    itemsize: usize,
) -> Option<(usize, usize)> {
    debug_assert!(min_grow.is_power_of_two());
    let growth = size >> 2;
    let new_size = if growth <= min_grow {
        size.checked_add(min_grow)?
    } else {
        // Even huge pages are not larger than some MiB.
        let growth = growth.min(1 << 20);
        // This clears a single bit, so it does not really round the size.
        size.checked_add(growth + min_grow - 1)? & !min_grow
    };
    let bytes = new_size.checked_mul(itemsize)?;
    (new_size.max(bytes) <= isize::MAX as usize).then_some((new_size, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth() {
        assert_eq!(grow_size_and_multiply(0, 4, 16), Some((4, 64)));
        assert_eq!(grow_size_and_multiply(16, 4, 1), Some((20, 20)));
        assert_eq!(grow_size_and_multiply(20, 4, 1), Some((24, 24)));
        assert_eq!(
            grow_size_and_multiply(1000, 32, 2),
            Some((1281 & !32, 2 * (1281 & !32)))
        );
        let large = 1 << 30;
        assert_eq!(
            grow_size_and_multiply(large, 512, 1),
            Some((large + (1 << 20) + 511, large + (1 << 20) + 511))
        );
        assert_eq!(grow_size_and_multiply(1 << 40, 4, 1 << 30), None);
        assert_eq!(grow_size_and_multiply(isize::MAX as usize, 4, 1), None);
        assert_eq!(grow_size_and_multiply(usize::MAX, 4, 0), None);
    }
}
