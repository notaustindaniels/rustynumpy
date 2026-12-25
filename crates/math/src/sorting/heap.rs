//! Heapsort (`npysort/npysort_heapsort.h`, `npysort/heapsort.cpp`).

use super::items::{Hole, Items, Less};

/// Sort `n` items in place in O(n log n) steps, whatever their order.
pub(super) unsafe fn heapsort<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    for root in (0..n / 2).rev() {
        sift_down(a, Hole::new(a, root), n, less)?;
    }
    for last in (1..n).rev() {
        let mut hole = Hole::new(a, last);
        hole.fill_from(0);
        sift_down(a, hole, last, less)?;
    }
    Ok(())
}

/// Move the gap down the heap of `n` items to where its item belongs.
#[inline(always)]
unsafe fn sift_down<I: Items, L: Less<I::Key>>(
    a: I,
    mut hole: Hole<I>,
    n: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    loop {
        let mut child = 2 * hole.at + 1;
        if child >= n {
            break;
        }
        if child + 1 < n && less.lt(a.key(child), a.key(child + 1))? {
            child += 1;
        }
        if !less.lt(hole.key(), a.key(child))? {
            break;
        }
        hole.fill_from(child);
    }
    Ok(())
}
