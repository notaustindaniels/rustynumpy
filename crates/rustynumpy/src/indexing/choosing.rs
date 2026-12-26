//! Elements that come from different places, depending on conditions.

use crate::args::{
    ArrayList, ClipMode, IntoValue, Number, Operand, Single, Value, options::options,
};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, calls};
use rustynumpy_core::Error;
use rustynumpy_core::flags::Casting;

/// `np.choose(a, choices, mode)`: `a` contains for each place the number of the array from which to
/// take the element.
///
/// ```
/// # use rustynumpy as np;
/// let which = np::array([0, 1, 2, 1]);
/// let choices = ([10, 11, 12, 13], [20, 21, 22, 23], -1);
/// assert_eq!(np::choose(&which, choices, ())?, [10, 21, -1, 23]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a number is out of bounds, unless the mode allows that, or the shapes do not fit together.
#[track_caller]
pub fn choose(
    a: impl ArrayLike,
    choices: impl ArrayList,
    mode: impl Into<ClipMode>,
) -> Result<Array> {
    let (choices, mode) = (choices.operands(), mode.into().engine());
    if choices.is_empty() {
        return Err(Error::value("0-length sequence."))?;
    }
    Ok(calls::choose(&a.asarray(), &choices, mode)?)
}

/// `np.extract(condition, arr)`: the elements for which the condition is true, in one dimension.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2, 3], [4, 5, 6]]);
/// assert_eq!(np::extract((&a % 3).equal(0), &a)?, [3, 6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// An index does the same, if both have the same shape: `a.get(&condition)`.
/// [`np::place`](crate::place) is the opposite.
///
/// # Errors
/// If the condition is true for more elements than there are.
#[track_caller]
pub fn extract(condition: impl ArrayLike, arr: impl ArrayLike) -> Result<Array> {
    crate::take(arr, crate::flatnonzero(condition)?, ())
}

options! {
    /// Options of [`np::select`](crate::select). The default can also be given directly.
    Select from array(default) {
        /// `default=`: the elements for which no condition is true: a number, or an array. This is
        /// 0 if nothing is given.
        default: number;
    }
}

/// `np.select(condlist, choicelist, default)`: takes each element from the array that belongs to
/// the first condition which is true there.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::arange(6)?;
/// let result = np::select([x.less(2), x.greater(3)], [&x, &x.pow(2)], -1)?;
/// assert_eq!(result, [0, 1, -1, -1, 16, 25]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If the conditions or choices have different types, use a tuple: `(&x, 0)`.
///
/// # Errors
/// If there are not as many choices as conditions, these are not boolean, the shapes do not fit
/// together, or there is no common dtype.
#[track_caller]
pub fn select(
    condlist: impl ArrayList,
    choicelist: impl ArrayList,
    default: impl Into<Select>,
) -> Result<Array> {
    let default = default
        .into()
        .default
        .unwrap_or(Single::Number(Number::Int(0)));
    let (conditions, mut choices) = (condlist.views(), choicelist.operands());
    if conditions.len() != choices.len() {
        return Err(Error::value(
            "list of cases must be same length as list of conditions",
        ))?;
    }
    if conditions.is_empty() {
        return Err(Error::value(
            "select with an empty condition list is not possible",
        ))?;
    }
    choices.push(default.operand());
    let dtype = match calls::result_type(&choices) {
        Ok(dtype) => dtype,
        Err(error) => {
            return Err(Error::type_(format!(
                "Choicelist and default value do not have a common dtype: {error}"
            )))?;
        }
    };
    let conditions = crate::broadcast_arrays(&conditions)?;
    let choices = crate::broadcast_arrays(
        choices
            .into_iter()
            .map(Operand::into_view)
            .collect::<Vec<_>>(),
    )?;
    for (i, condition) in conditions.iter().enumerate() {
        if condition.dtype() != crate::bool_ {
            return Err(Error::type_(format!(
                "invalid entry {i} in condlist: should be boolean ndarray"
            )))?;
        }
    }
    let shape = calls::broadcast_shape(&[&conditions[0], &choices[0]])?;
    let mut result = Array::zeroed(&shape, &dtype)?;
    let (default, choices) = choices.split_last().expect("there is the default at least");
    result.assign(default)?;
    let mut elements = result.elements_mut()?;
    // The first choice comes last, since it is the most important one.
    for (choice, condition) in choices.iter().zip(&conditions).rev() {
        let choice = Operand::Borrowed(choice);
        calls::copy_to(&mut elements, &choice, Casting::SameKind, Some(condition))?;
    }
    Ok(result)
}

/// The functions for [`np::piecewise`](piecewise), each of which can also be a number: a tuple, or
/// a list if they have the same type.
///
/// A function gets an [`Array`] with some of the elements, and returns an array, a number, or a
/// `Result` with one of these. For closures, this has to be written down: `|x: Array| x + 1`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of functions",
    label = "expected a tuple of functions and numbers, like `(|x: Array| -x, np::sqrt, 0)`"
)]
pub trait PiecewiseFunctions<Kinds> {
    #[doc(hidden)]
    fn count(&self) -> usize;

    /// Stores the results for the elements that each of the conditions selects.
    #[doc(hidden)]
    fn store(self, x: &ArrayView<'_>, conditions: &[Array], y: &mut Array) -> Result<()>;
}

/// A function or a number.
#[doc(hidden)]
#[diagnostic::on_unimplemented(
    message = "`{Self}` is neither a function of an array, nor a number",
    label = "expected a number, or a function like `|x: Array| -x`"
)]
pub trait PiecewiseFunction<Kind> {
    fn store_piece(self, x: &ArrayView<'_>, condition: &Array, y: &mut Array) -> Result<()>;
}

/// These keep the two impls of [`PiecewiseFunction`] apart, since a type could be a function and a value.
mod kinds {
    use std::marker::PhantomData;

    #[derive(Debug)]
    pub struct Constant;

    #[derive(Debug)]
    pub struct Function<V>(PhantomData<V>);
}

impl<V: Value> PiecewiseFunction<kinds::Constant> for V {
    fn store_piece(self, _x: &ArrayView<'_>, condition: &Array, y: &mut Array) -> Result<()> {
        y.set(condition, self)
    }
}

impl<F: FnOnce(Array) -> V, V: IntoValue> PiecewiseFunction<kinds::Function<V>> for F {
    fn store_piece(self, x: &ArrayView<'_>, condition: &Array, y: &mut Array) -> Result<()> {
        let selected = x.get(condition)?.into_owned();
        if selected.size() > 0 {
            y.set(condition, self(selected).into_value()?)?;
        }
        Ok(())
    }
}

macro_rules! lists_of_pieces {
    ($([$($n:tt)*] $t:ty;)*) => {$(
        impl<K, P: PiecewiseFunction<K>, $($n)*> PiecewiseFunctions<K> for $t {
            fn count(&self) -> usize {
                self.len()
            }

            fn store(self, x: &ArrayView<'_>, conditions: &[Array], y: &mut Array) -> Result<()> {
                for (piece, condition) in self.into_iter().zip(conditions) {
                    piece.store_piece(x, condition, y)?;
                }
                Ok(())
            }
        }
    )*};
}

lists_of_pieces! {
    [] Vec<P>;
    [const N: usize] [P; N];
}

macro_rules! tuples_of_pieces {
    ($($n:literal: $($P:ident $K:ident $i:tt)*;)*) => {$(
        impl<$($K, $P: PiecewiseFunction<$K>),*> PiecewiseFunctions<($($K,)*)> for ($($P,)*) {
            fn count(&self) -> usize {
                $n
            }

            fn store(self, x: &ArrayView<'_>, conditions: &[Array], y: &mut Array) -> Result<()> {
                $(self.$i.store_piece(x, &conditions[$i], y)?;)*
                Ok(())
            }
        }
    )*};
}

tuples_of_pieces! {
    1: A K0 0;
    2: A K0 0 B K1 1;
    3: A K0 0 B K1 1 C K2 2;
    4: A K0 0 B K1 1 C K2 2 D K3 3;
    5: A K0 0 B K1 1 C K2 2 D K3 3 E K4 4;
    6: A K0 0 B K1 1 C K2 2 D K3 3 E K4 4 F K5 5;
    7: A K0 0 B K1 1 C K2 2 D K3 3 E K4 4 F K5 5 G K6 6;
    8: A K0 0 B K1 1 C K2 2 D K3 3 E K4 4 F K5 5 G K6 6 H K7 7;
}

/// `np.piecewise(x, condlist, funclist)`: applies a different function to the elements for which each
/// of the conditions is true. One more function than there are conditions is for all others.
///
/// ```
/// # use rustynumpy as np;
/// use rustynumpy::prelude::*;
/// let x = np::array([-4.0, -1.0, 0.0, 9.0]);
/// let y = np::piecewise(&x, [x.less(0), x.greater(0)], (|x: Array| -x, np::sqrt, 100))?;
/// assert_eq!(y, [4.0, 1.0, 100.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The result has the dtype of `x`. If several conditions are true, the last one counts.
///
/// # Errors
/// If the number of functions does not fit, a condition has another shape than `x`, or a function
/// fails.
#[track_caller]
pub fn piecewise<Kinds>(
    x: impl ArrayLike,
    condlist: impl ArrayList,
    funclist: impl PiecewiseFunctions<Kinds>,
) -> Result<Array> {
    let x = x.asarray();
    let conditions = condlist.views();
    if conditions.is_empty() {
        return Err(Error::index("list index out of range"))?;
    }
    let mut conditions = crate::stack(&conditions, 0)?.astype(crate::bool_)?;
    if conditions.ndim() == 1 && x.ndim() != 0 {
        // A single condition is the list of its elements.
        conditions = crate::expand_dims(conditions, 0)?.into_owned();
    }
    let (count, functions) = (conditions.shape()[0], funclist.count());
    if functions == count + 1 {
        let others = conditions.any(crate::axis(0).keepdims(true))?;
        conditions = crate::concatenate((conditions, !others), 0)?;
    } else if functions != count {
        return Err(Error::value(format!(
            "with {count} condition(s), either {count} or {} functions are expected",
            count + 1
        )))?;
    }
    let conditions: Vec<Array> = conditions.rows()?.map(ArrayView::into_owned).collect();
    let mut y = x.zeroed_like()?;
    funclist.store(&x, &conditions, &mut y)?;
    Ok(y)
}

/// # Choosing elements
impl ArrayView<'_> {
    /// `a.choose(choices, mode)`, see [`np::choose`](crate::choose).
    #[track_caller]
    pub fn choose(&self, choices: impl ArrayList, mode: impl Into<ClipMode>) -> Result<Array> {
        choose(self, choices, mode)
    }
}
