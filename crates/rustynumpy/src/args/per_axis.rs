//! One value for all axes, or one for each of them.

use super::Single;
use crate::{Array, ArrayLike, ArrayView, Arrays};

/// What can be given once for all axes, or once for each of them, like the bins of
/// [`np::histogram2d`](crate::histogram2d) and the spacing of [`np::gradients`](crate::gradients).
///
/// Whatever is [`ArrayLike`] stands for all axes. A tuple or a list of arrays has something for
/// each of them.
///
/// ```
/// # use rustynumpy as np;
/// let (x, y) = (np::array([0.5, 1.5, 2.5]), np::array([1, 2, 3]));
/// let edges = np::array([0, 1, 2, 4]);
/// assert_eq!(np::histogram2d(&x, &y, 5)?.h.shape(), [5, 5]);
/// assert_eq!(np::histogram2d(&x, &y, (5, &edges))?.h.shape(), [5, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can be used neither for all axes nor for each of them",
    label = "expected a number, a string, an array, or a tuple or a list of arrays"
)]
pub trait PerAxis {
    #[doc(hidden)]
    fn into_axis_values(self) -> AxisValues;
}

/// See [`PerAxis`].
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct AxisValues(pub(crate) ForAxes);

#[derive(Clone, Debug)]
pub(crate) enum ForAxes {
    All(Single),
    Each(Vec<Single>),
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike> PerAxis for T {
    fn into_axis_values(self) -> AxisValues {
        AxisValues(ForAxes::All(Single::new(self.operand())))
    }
}

fn each<T: ArrayLike>(values: &[T]) -> AxisValues {
    let values = values.iter().map(|value| Single::new(value.operand()));
    AxisValues(ForAxes::Each(values.collect()))
}

macro_rules! lists {
    ($($t:ty)*) => {$(
        impl<const N: usize> PerAxis for [$t; N] {
            fn into_axis_values(self) -> AxisValues {
                each(&self)
            }
        }

        impl PerAxis for &[$t] {
            fn into_axis_values(self) -> AxisValues {
                each(self)
            }
        }

        impl PerAxis for Vec<$t> {
            fn into_axis_values(self) -> AxisValues {
                each(&self)
            }
        }

        impl PerAxis for &Vec<$t> {
            fn into_axis_values(self) -> AxisValues {
                each(self)
            }
        }
    )*};
}

lists!(Array &Array ArrayView<'_> &ArrayView<'_>);

impl PerAxis for Arrays {
    fn into_axis_values(self) -> AxisValues {
        each(&self)
    }
}

impl PerAxis for &Arrays {
    fn into_axis_values(self) -> AxisValues {
        each(self)
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: ArrayLike),*> PerAxis for ($($T,)*) {
            fn into_axis_values(self) -> AxisValues {
                AxisValues(ForAxes::Each(vec![$(Single::new(self.$i.operand())),*]))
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
