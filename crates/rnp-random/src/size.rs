//! The `size` argument of the methods that draw variates.

/// How many variates to draw, and where to put them.
///
/// | argument                              | result                         |
/// |---------------------------------------|--------------------------------|
/// | `()`                                  | one value, like `size=None`    |
/// | a `usize`                             | a `Vec` of that length         |
/// | a mutable slice, array or `Vec`       | `()`, all its elements are set |
///
/// The stream does not depend on which one is used: a call for ten variates
/// returns the same numbers as ten calls for one.
pub trait Size<T>: sealed::Sealed + Sized {
    /// What the method returns.
    type Output;

    /// The number of variates.
    fn count(&self) -> usize;

    /// Calls `next` exactly [`count`](Size::count) times and stores the results
    /// in order.
    fn generate(self, next: impl FnMut() -> T) -> Self::Output;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for () {}
    impl Sealed for usize {}
    impl<T> Sealed for &mut [T] {}
    impl<T, const N: usize> Sealed for &mut [T; N] {}
    impl<T> Sealed for &mut Vec<T> {}
}

impl<T> Size<T> for () {
    type Output = T;

    fn count(&self) -> usize {
        1
    }

    #[inline]
    fn generate(self, mut next: impl FnMut() -> T) -> T {
        next()
    }
}

impl<T> Size<T> for usize {
    type Output = Vec<T>;

    fn count(&self) -> usize {
        *self
    }

    #[inline]
    fn generate(self, mut next: impl FnMut() -> T) -> Vec<T> {
        (0..self).map(|_| next()).collect()
    }
}

impl<T> Size<T> for &mut [T] {
    type Output = ();

    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn generate(self, mut next: impl FnMut() -> T) {
        for x in self {
            *x = next();
        }
    }
}

impl<T, const N: usize> Size<T> for &mut [T; N] {
    type Output = ();

    fn count(&self) -> usize {
        N
    }

    #[inline]
    fn generate(self, next: impl FnMut() -> T) {
        self.as_mut_slice().generate(next);
    }
}

impl<T> Size<T> for &mut Vec<T> {
    type Output = ();

    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn generate(self, next: impl FnMut() -> T) {
        self.as_mut_slice().generate(next);
    }
}
