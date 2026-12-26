//! Arrays that a function writes its result to: `out=` in Python.

use super::Operand;
use crate::array::{Elements, has_separate_elements};
use crate::{Array, ArrayViewMut};
use rustynumpy_core as engine;

/// Where a function can write its result: an [`Array`](crate::Array), or a part of one, which
/// is an [`ArrayViewMut`].
///
/// ```
/// # use rustynumpy as np;
/// let mut sums = np::zeros((2, 3), ())?;
/// np::ufunc::ADD.call_into(([1, 2, 3], 10), sums.slice_mut(1)?, ())?;
/// assert_eq!(sums, [[0, 0, 0], [11, 12, 13]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "results cannot be written to `{Self}`",
    label = "expected `&mut` of an array, or of an `ArrayViewMut`"
)]
pub trait Writable {
    /// Memory that nobody else uses. Unless `keep` is set, the elements may be lost.
    #[doc(hidden)]
    fn target(&mut self, keep: bool) -> engine::Result<ArrayViewMut<'_>>;

    /// Copies a value that was given away and shares the memory, so that this array does not
    /// have to be copied.
    #[doc(hidden)]
    fn detach(&self, _value: &mut Operand<'_>) -> engine::Result<()> {
        Ok(())
    }

    /// The array as it is, if [`target`](Self::target) replaces it by another one.
    #[doc(hidden)]
    fn before(&self) -> Option<Array> {
        None
    }

    /// Brings that array back.
    #[doc(hidden)]
    fn restore(&mut self, _array: Array) {}
}

impl Writable for Array {
    fn target(&mut self, keep: bool) -> engine::Result<ArrayViewMut<'_>> {
        match keep {
            true => self.0.elements_mut(),
            false => self.0.elements_to_replace(),
        }
    }

    fn detach(&self, value: &mut Operand<'_>) -> engine::Result<()> {
        Array::detach(self, value)
    }

    fn before(&self) -> Option<Array> {
        // As in `target`, which makes a new array of one that repeats its elements.
        let moves = self.is_shared() || !has_separate_elements(self.raw());
        moves.then(|| self.clone())
    }

    fn restore(&mut self, array: Array) {
        *self = array;
    }
}

impl Writable for Elements<'_> {
    fn target(&mut self, _keep: bool) -> engine::Result<ArrayViewMut<'_>> {
        Ok(self.view_mut())
    }
}

impl Writable for ArrayViewMut<'_> {
    fn target(&mut self, _keep: bool) -> engine::Result<ArrayViewMut<'_>> {
        Ok(self.view_mut())
    }
}

impl<W: Writable + ?Sized> Writable for &mut W {
    fn target(&mut self, keep: bool) -> engine::Result<ArrayViewMut<'_>> {
        (**self).target(keep)
    }

    fn detach(&self, value: &mut Operand<'_>) -> engine::Result<()> {
        (**self).detach(value)
    }

    fn before(&self) -> Option<Array> {
        (**self).before()
    }

    fn restore(&mut self, array: Array) {
        (**self).restore(array);
    }
}

/// One output: `&mut c`, or an [`ArrayViewMut`], but not an [`Array`] itself, which would be
/// dropped with the results.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "results cannot be written to `{Self}`",
    label = "expected `&mut` of an array, or an `ArrayViewMut`"
)]
pub trait Output: Writable {}

impl<W: Writable + ?Sized> Output for &mut W {}
impl Output for ArrayViewMut<'_> {}

/// The outputs of a ufunc: `&mut c` for one, and a tuple `(&mut q, &mut r)` for two. Each of
/// them can also be an [`ArrayViewMut`].
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not {N} arrays to write to",
    label = "expected `&mut` of an array, or a tuple of {N} of these"
)]
pub trait Outputs<const N: usize> {
    #[doc(hidden)]
    fn targets(&mut self, keep: bool) -> engine::Result<[ArrayViewMut<'_>; N]>;

    #[doc(hidden)]
    fn all_before(&self) -> [Option<Array>; N];

    #[doc(hidden)]
    fn restore_all(&mut self, arrays: [Option<Array>; N]);
}

impl<A: Output> Outputs<1> for A {
    fn targets(&mut self, keep: bool) -> engine::Result<[ArrayViewMut<'_>; 1]> {
        Ok([self.target(keep)?])
    }

    fn all_before(&self) -> [Option<Array>; 1] {
        [Writable::before(self)]
    }

    fn restore_all(&mut self, [a]: [Option<Array>; 1]) {
        a.into_iter().for_each(|a| Writable::restore(self, a));
    }
}

impl<A: Output, B: Output> Outputs<2> for (A, B) {
    fn targets(&mut self, keep: bool) -> engine::Result<[ArrayViewMut<'_>; 2]> {
        Ok([self.0.target(keep)?, self.1.target(keep)?])
    }

    fn all_before(&self) -> [Option<Array>; 2] {
        [Writable::before(&self.0), Writable::before(&self.1)]
    }

    fn restore_all(&mut self, [a, b]: [Option<Array>; 2]) {
        a.into_iter()
            .for_each(|a| Writable::restore(&mut self.0, a));
        b.into_iter()
            .for_each(|b| Writable::restore(&mut self.1, b));
    }
}
