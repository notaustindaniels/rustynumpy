//! Arguments that are arrays, but usually written as tuples.

use crate::{ArrayLike, ArrayView};
use rustynumpy_core as engine;

/// What is [`ArrayLike`], and tuples, for arguments that people write as tuples in Python:
/// `(1, 2)`, `((1, 2), (3, 4))`, `[(1, 2), (3, 4)]`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a sequence of numbers",
    label = "expected a number, an array, or a list or tuple of these"
)]
pub trait Sequence {
    #[doc(hidden)]
    fn sequence(&self) -> engine::Result<ArrayView<'_>>;
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike + ?Sized> Sequence for T {
    fn sequence(&self) -> engine::Result<ArrayView<'_>> {
        Ok(self.asarray())
    }
}

/// `np.asarray(tuple)`
fn joined(items: &[ArrayView<'_>]) -> engine::Result<ArrayView<'static>> {
    Ok(crate::stack(items, 0)?.0)
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: Sequence),*> Sequence for ($($T,)*) {
            fn sequence(&self) -> engine::Result<ArrayView<'_>> {
                joined(&[$(self.$i.sequence()?),*])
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

/// Lists of pairs, like the widths for [`np::pad`](crate::pad). There is no impl for all lists,
/// since those of numbers are arrays already.
macro_rules! pairs {
    ($([$($n:tt)*] $t:ty;)*) => {$(
        impl<A: Sequence, B: Sequence, $($n)*> Sequence for $t {
            fn sequence(&self) -> engine::Result<ArrayView<'_>> {
                let pairs: Vec<ArrayView<'_>> = self
                    .iter()
                    .map(|pair| pair.sequence())
                    .collect::<engine::Result<_>>()?;
                joined(&pairs)
            }
        }
    )*};
}

pairs! {
    [] [(A, B)];
    [] &[(A, B)];
    [] Vec<(A, B)>;
    [] &Vec<(A, B)>;
    [const N: usize] [(A, B); N];
    [const N: usize] &[(A, B); N];
}
