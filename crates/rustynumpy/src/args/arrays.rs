//! Lists of arrays.

use super::Operand;
use crate::{Array, ArrayLike, ArrayView, Arrays};

/// Several arrays, for functions like [`np::concatenate`](crate::concatenate): a slice, a `Vec`
/// or a `[T; N]` of things that are [`ArrayLike`], or a tuple of up to 8 different ones. An
/// array is the list of its parts along the first axis, as in Python.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// let rows = vec![a.get(0)?, a.get(1)?];
/// assert_eq!(np::stack(&rows, 0)?, a);
/// assert_eq!(np::concatenate((a.get(0)?, [5, 6, 7]), 0)?, [1, 2, 5, 6, 7]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of arrays",
    label = "expected a slice, a `Vec`, an array or a tuple of arrays"
)]
pub trait ArrayList {
    #[doc(hidden)]
    fn operands(&self) -> Vec<Operand<'_>>;

    /// `np.asarray` of each of them.
    #[doc(hidden)]
    fn views(&self) -> Vec<ArrayView<'_>> {
        self.operands()
            .into_iter()
            .map(Operand::into_view)
            .collect()
    }

    /// The same for functions with the parameter `*operands`, where an array is one of them, not
    /// a list of its parts.
    #[doc(hidden)]
    fn arguments(&self) -> Vec<ArrayView<'_>> {
        self.views()
    }

    /// The array itself if this is one, whose parts make up the list.
    #[doc(hidden)]
    fn whole(&self) -> Option<ArrayView<'_>> {
        None
    }
}

impl<L: ArrayList + ?Sized> ArrayList for &L {
    fn operands(&self) -> Vec<Operand<'_>> {
        (**self).operands()
    }

    fn arguments(&self) -> Vec<ArrayView<'_>> {
        (**self).arguments()
    }

    fn whole(&self) -> Option<ArrayView<'_>> {
        (**self).whole()
    }
}

impl<T: ArrayLike> ArrayList for [T] {
    fn operands(&self) -> Vec<Operand<'_>> {
        self.iter().map(T::operand).collect()
    }
}

impl<T: ArrayLike> ArrayList for Vec<T> {
    fn operands(&self) -> Vec<Operand<'_>> {
        self[..].operands()
    }
}

impl<T: ArrayLike, const N: usize> ArrayList for [T; N] {
    fn operands(&self) -> Vec<Operand<'_>> {
        self[..].operands()
    }
}

/// The parts along the first axis.
///
/// # Panics
/// If the array has no dimensions.
impl ArrayList for ArrayView<'_> {
    #[track_caller]
    fn operands(&self) -> Vec<Operand<'_>> {
        self.into_iter().map(Operand::View).collect()
    }

    fn arguments(&self) -> Vec<ArrayView<'_>> {
        vec![self.view()]
    }

    fn whole(&self) -> Option<ArrayView<'_>> {
        Some(self.view())
    }
}

/// The parts along the first axis.
///
/// # Panics
/// If the array has no dimensions.
impl ArrayList for Array {
    #[track_caller]
    fn operands(&self) -> Vec<Operand<'_>> {
        (**self).operands()
    }

    fn arguments(&self) -> Vec<ArrayView<'_>> {
        (**self).arguments()
    }

    fn whole(&self) -> Option<ArrayView<'_>> {
        Some(self.view())
    }
}

impl<A: ArrayLike> ArrayList for Arrays<A> {
    fn operands(&self) -> Vec<Operand<'_>> {
        self[..].operands()
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: ArrayLike),*> ArrayList for ($($T,)*) {
            fn operands(&self) -> Vec<Operand<'_>> {
                vec![$(self.$i.operand()),*]
            }
        }
    )*};
}

tuples! {
    (A 0)
    (A 0 B 1)
    (A 0 B 1 C 2)
    (A 0 B 1 C 2 D 3)
    (A 0 B 1 C 2 D 3 E 4)
    (A 0 B 1 C 2 D 3 E 4 F 5)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7)
}
