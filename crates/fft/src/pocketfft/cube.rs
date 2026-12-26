//! Three-dimensional index arithmetic of the butterflies (the `CC` and `CH` lambdas of
//! `fft/pocketfft/pocketfft_hdronly.h`).

use super::num::Columns;

/// Position in three dimensions.
pub(super) type Index = (usize, usize, usize);

/// Read access to elements `a + n0 * (b + n1 * c)` of a slice.
#[derive(Clone, Copy)]
pub(super) struct Source<'a, V> {
    data: &'a [V],
    n0: usize,
    n1: usize,
}

impl<'a, V: Copy> Source<'a, V> {
    #[inline(always)]
    pub(super) fn new(data: &'a [V], n0: usize, n1: usize) -> Self {
        Source { data, n0, n1 }
    }

    /// # Safety
    /// The index must be inside the slice.
    #[inline(always)]
    pub(super) unsafe fn at(&self, a: usize, b: usize, c: usize) -> V {
        *self.data.get_unchecked(a + self.n0 * (b + self.n1 * c))
    }
}

/// Write access to elements `a + n0 * (b + n1 * c)` of a slice.
pub(super) struct Target<'a, V> {
    data: &'a mut [V],
    n0: usize,
    n1: usize,
}

impl<'a, V: Copy> Target<'a, V> {
    #[inline(always)]
    pub(super) fn new(data: &'a mut [V], n0: usize, n1: usize) -> Self {
        Target { data, n0, n1 }
    }

    /// # Safety
    /// The index must be inside the slice.
    #[inline(always)]
    pub(super) unsafe fn set(&mut self, a: usize, b: usize, c: usize, v: V) {
        *self.data.get_unchecked_mut(a + self.n0 * (b + self.n1 * c)) = v;
    }
}

/// Access to `W::COUNT` columns, pairs of neighbouring elements.
impl<'a, V: Copy> Source<'a, V> {
    /// Columns whose first element is `[a, b, c]`.
    ///
    /// # Safety
    /// The columns must be inside the slice.
    #[inline(always)]
    pub(super) unsafe fn columns<T, W: Columns<T, V>>(&self, (a, b, c): Index) -> (W, W) {
        let first = a + self.n0 * (b + self.n1 * c);
        debug_assert!(first + 2 * W::COUNT <= self.data.len());
        W::load(self.data.as_ptr().add(first))
    }

    /// Columns in descending order that start with the one at `[a, b, c]`.
    ///
    /// # Safety
    /// The columns must be inside the slice.
    #[inline(always)]
    pub(super) unsafe fn columns_reversed<T, W: Columns<T, V>>(&self, (a, b, c): Index) -> (W, W) {
        let first = a + self.n0 * (b + self.n1 * c);
        debug_assert!(first + 2 <= self.data.len() && first + 2 >= 2 * W::COUNT);
        W::load_reversed(self.data.as_ptr().add(first))
    }
}

impl<'a, V: Copy> Target<'a, V> {
    /// Opposite of [`Source::columns`].
    ///
    /// # Safety
    /// The columns must be inside the slice.
    #[inline(always)]
    pub(super) unsafe fn set_columns<T, W: Columns<T, V>>(&mut self, (a, b, c): Index, r: W, i: W) {
        let first = a + self.n0 * (b + self.n1 * c);
        debug_assert!(first + 2 * W::COUNT <= self.data.len());
        W::store(self.data.as_mut_ptr().add(first), r, i)
    }

    /// Opposite of [`Source::columns_reversed`].
    ///
    /// # Safety
    /// The columns must be inside the slice.
    #[inline(always)]
    pub(super) unsafe fn set_columns_reversed<T, W: Columns<T, V>>(
        &mut self,
        (a, b, c): Index,
        r: W,
        i: W,
    ) {
        let first = a + self.n0 * (b + self.n1 * c);
        debug_assert!(first + 2 <= self.data.len() && first + 2 >= 2 * W::COUNT);
        W::store_reversed(self.data.as_mut_ptr().add(first), r, i)
    }
}

/// Twiddle factors of `W::COUNT` columns that start at `table[first]`.
///
/// # Safety
/// The factors must be inside the slice.
#[inline(always)]
pub(super) unsafe fn factors<T, V, W: Columns<T, V>>(
    table: &[T],
    first: usize,
) -> (W::Factor, W::Factor) {
    debug_assert!(first + 2 * W::COUNT <= table.len());
    W::load_factor(table.as_ptr().add(first))
}
