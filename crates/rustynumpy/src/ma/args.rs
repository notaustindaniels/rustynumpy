//! What the functions of `np.ma` accept.

use super::{MASKED, Masked, MaskedArray, fill_values, masks};
use crate::args::{Index, IntoIndex, Operand};
use crate::{Array, ArrayLike, ArrayView, ListItem, Value};
use rustynumpy_core as engine;

/// Whatever can be used as a masked array: a [`MaskedArray`], [`np::ma::masked`](super::masked),
/// everything that is [`ArrayLike`], and lists with `Some(value)` for the elements that there are
/// and `None` for those that are missing.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([1, 2, 3], [false, true, false])?;
/// assert_eq!(np::ma::add(&m, [10, 20, 30])?, [Some(11), None, Some(33)]);
/// assert_eq!(np::ma::sum([Some(1.5), None, Some(2.5)], ())?, 4.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A number is an array without dimensions here, like in NumPy: `np::ma::add(&m, 2.0)` calculates
/// with `np::float64`, even if `m` has the dtype `np::float32`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a masked array",
    label = "neither an array, nor a masked array, nor a number, nor a list of these",
    note = "a `Result` needs a `?`; `a == b` compares whole arrays, `a.equal(&b)` the elements"
)]
pub trait MaskedLike {
    #[doc(hidden)]
    fn argument(&self) -> Argument<'_>;
}

/// What can be stored in a masked array: everything that is [`MaskedLike`], and a single `bool`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be stored in a masked array",
    label = "neither an array, nor a masked array, nor a number or `bool`, nor a list of these",
    note = "a `Result` needs a `?`"
)]
pub trait MaskedValue {
    #[doc(hidden)]
    fn masked_value(&self) -> Argument<'_>;
}

/// Several arrays, some of them masked: a slice, a `Vec` or a `[T; N]` of things that are
/// [`MaskedLike`], or a tuple of up to 8 different ones.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of masked arrays",
    label = "expected a slice, a `Vec`, an array or a tuple of arrays"
)]
pub trait MaskedArrayList {
    #[doc(hidden)]
    fn arguments(&self) -> Vec<Argument<'_>>;
}

/// An index of a masked array: everything that is an index of other arrays, and a masked array,
/// like the result of a comparison.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as an index",
    label = "expected an integer, a range, `NewAxis`, `Ellipsis`, an array, a masked array or a list of integers or booleans, or a tuple of these"
)]
pub trait IntoMaskedIndex<'a> {
    /// The index, and whether it is a masked array.
    #[doc(hidden)]
    fn into_masked_index(self) -> (Index<'a>, bool);
}

/// What replaces the masked elements: a value, or `()` for the fill value of the array.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a fill value",
    label = "expected a value, or `()` for the one that the array has"
)]
pub trait FillValue {
    #[doc(hidden)]
    fn fill_value(&self) -> Option<Operand<'_>>;
}

/// An argument of a function: elements, and what a masked array has besides them.
#[doc(hidden)]
#[derive(Debug)]
pub struct Argument<'a> {
    operand: Operand<'a>,
    mask: Option<Array>,
    /// The masked array, if this is one.
    source: Option<&'a MaskedArray>,
}

impl<'a> Argument<'a> {
    fn unmasked(operand: Operand<'a>) -> Argument<'a> {
        Argument {
            operand,
            mask: None,
            source: None,
        }
    }

    /// The elements of a list, and which of them there are.
    fn list(data: Array, is_masked: Vec<bool>) -> Argument<'a> {
        let mask = Array::of_vec(is_masked)
            .reshaped(&data.raw().shape)
            .expect("one for each element")
            .into_owned();
        Argument {
            operand: Operand::View(data.into()),
            mask: Some(mask),
            source: None,
        }
    }

    /// The elements, also the masked ones.
    pub(super) fn data(&self) -> ArrayView<'_> {
        self.operand.asarray()
    }

    /// The elements, or a number that adapts to the dtype of the other operands.
    pub(super) fn operand(&self) -> Operand<'_> {
        self.operand.operand()
    }

    /// `getmask(x)`
    pub(super) fn mask(&self) -> Option<&Array> {
        self.mask.as_ref()
    }

    /// `getmaskarray(x)`
    pub(super) fn full_mask(&self) -> engine::Result<Array> {
        masks::full(self.mask(), &self.data())
    }

    /// The masked array, if this is one.
    pub(super) fn source(&self) -> Option<&'a MaskedArray> {
        self.source
    }

    /// `np.ma.asanyarray(x)`
    pub(super) fn into_masked_array(self) -> MaskedArray {
        match self.source {
            Some(array) => array.clone(),
            None => MaskedArray::from_parts(self.operand.into_array(), self.mask),
        }
    }

    /// `np.ma.filled(x, fill_value)`
    pub(super) fn filled(&self, fill_value: Option<&Operand<'_>>) -> engine::Result<Array> {
        let Some(mask) = &self.mask else {
            return Ok(self.operand().into_array());
        };
        let data = self.data();
        let fill_value = match (fill_value, self.source) {
            (Some(value), _) => fill_values::checked(value, &data.dtype())?,
            (None, Some(array)) => array.fill()?,
            (None, None) => fill_values::default(&data.dtype())?,
        };
        masks::filled(&data, mask, &fill_value)
    }

    /// Whether this is a single element that is masked.
    pub(super) fn is_masked_element(&self) -> engine::Result<bool> {
        match &self.mask {
            Some(mask) if mask.ndim() == 0 => masks::all(mask),
            _ => Ok(false),
        }
    }
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike + ?Sized> MaskedLike for T {
    fn argument(&self) -> Argument<'_> {
        Argument::unmasked(self.operand())
    }
}

impl MaskedLike for MaskedArray {
    fn argument(&self) -> Argument<'_> {
        Argument {
            operand: self.data().operand(),
            mask: self.known_mask().cloned(),
            source: Some(self),
        }
    }
}

impl MaskedLike for &MaskedArray {
    fn argument(&self) -> Argument<'_> {
        (**self).argument()
    }
}

impl MaskedLike for &mut MaskedArray {
    fn argument(&self) -> Argument<'_> {
        (**self).argument()
    }
}

impl MaskedLike for Masked {
    fn argument(&self) -> Argument<'_> {
        MASKED.argument()
    }
}

/// The items of a list. Those that are missing get the default of the type.
fn unpacked<'a, T: Clone + Default + 'a>(
    list: impl Iterator<Item = &'a Option<T>> + Clone,
) -> (Vec<T>, Vec<bool>) {
    let is_masked = list.clone().map(Option::is_none).collect();
    (
        list.map(|item| item.clone().unwrap_or_default()).collect(),
        is_masked,
    )
}

impl<T: ListItem + Clone + Default> MaskedLike for [Option<T>] {
    fn argument(&self) -> Argument<'_> {
        let (items, is_masked) = unpacked(self.iter());
        Argument::list(T::array(items), is_masked)
    }
}

impl<T: ListItem + Clone + Default> MaskedLike for Vec<Option<T>> {
    fn argument(&self) -> Argument<'_> {
        self[..].argument()
    }
}

impl<T: ListItem + Clone + Default, const N: usize> MaskedLike for [Option<T>; N] {
    fn argument(&self) -> Argument<'_> {
        let (items, is_masked) = unpacked(self.iter());
        Argument::list(T::literal(&items).into_owned(), is_masked)
    }
}

impl<T: ListItem + Clone + Default, const M: usize, const N: usize> MaskedLike
    for [[Option<T>; N]; M]
{
    fn argument(&self) -> Argument<'_> {
        let (items, is_masked) = unpacked(self.iter().flatten());
        let data = T::literal(&items);
        let mut shape = engine::dims::Dims::from_slice(&[M as isize, N as isize]);
        shape.extend_from_slice(&data.raw().shape[1..]);
        let data = data.reshaped(&shape).expect("as many as before");
        Argument::list(data.into_owned(), is_masked)
    }
}

macro_rules! references {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> MaskedLike for &$t {
            fn argument(&self) -> Argument<'_> {
                (**self).argument()
            }
        }
    )*};
}

references! {
    [T: ListItem + Clone + Default] [Option<T>];
    [T: ListItem + Clone + Default] Vec<Option<T>>;
    [T: ListItem + Clone + Default, const N: usize] [Option<T>; N];
    [T: ListItem + Clone + Default, const M: usize, const N: usize] [[Option<T>; N]; M];
}

#[diagnostic::do_not_recommend]
impl<T: MaskedLike + ?Sized> MaskedValue for T {
    fn masked_value(&self) -> Argument<'_> {
        self.argument()
    }
}

impl MaskedValue for bool {
    fn masked_value(&self) -> Argument<'_> {
        Argument::unmasked(self.value())
    }
}

impl<L: MaskedArrayList + ?Sized> MaskedArrayList for &L {
    fn arguments(&self) -> Vec<Argument<'_>> {
        (**self).arguments()
    }
}

impl<T: MaskedLike> MaskedArrayList for [T] {
    fn arguments(&self) -> Vec<Argument<'_>> {
        self.iter().map(T::argument).collect()
    }
}

impl<T: MaskedLike> MaskedArrayList for Vec<T> {
    fn arguments(&self) -> Vec<Argument<'_>> {
        self[..].arguments()
    }
}

impl<T: MaskedLike, const N: usize> MaskedArrayList for [T; N] {
    fn arguments(&self) -> Vec<Argument<'_>> {
        self[..].arguments()
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: MaskedLike),*> MaskedArrayList for ($($T,)*) {
            fn arguments(&self) -> Vec<Argument<'_>> {
                vec![$(self.$i.argument()),*]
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

#[diagnostic::do_not_recommend]
impl<'a, I: IntoIndex<'a>> IntoMaskedIndex<'a> for I {
    fn into_masked_index(self) -> (Index<'a>, bool) {
        (self.into_index(), false)
    }
}

/// The elements of the index count, not its mask, like in NumPy.
impl<'a> IntoMaskedIndex<'a> for &MaskedArray {
    fn into_masked_index(self) -> (Index<'a>, bool) {
        (self.data().into_index(), true)
    }
}

/// The elements of the index count, not its mask, like in NumPy.
impl<'a> IntoMaskedIndex<'a> for MaskedArray {
    fn into_masked_index(self) -> (Index<'a>, bool) {
        (&self).into_masked_index()
    }
}

#[diagnostic::do_not_recommend]
impl<T: Value + ?Sized> FillValue for T {
    fn fill_value(&self) -> Option<Operand<'_>> {
        Some(self.value())
    }
}

impl FillValue for () {
    fn fill_value(&self) -> Option<Operand<'_>> {
        None
    }
}
