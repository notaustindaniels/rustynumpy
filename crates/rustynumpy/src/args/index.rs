//! Indices: `a.get((0, ..))`, `a.get(s![.., 1..;2])`.

use super::{Integer, ListItem};
use crate::{Array, ArrayView};
use std::ops::{Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

/// `np.newaxis` in an index: adds an axis of length 1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct NewAxis;

/// `...` in an index: as many `..` as are necessary to select all axes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Ellipsis;

/// `start:stop:step` in an index. Every Rust range can be used instead if there is no step, and
/// [`s![start:stop:step]`](crate::s) makes one with a step.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Slice {
    /// The first index. Negative ones count from the end.
    pub start: Option<isize>,
    /// The index before which it ends.
    pub stop: Option<isize>,
    /// The distance between two indices. It may be negative, but not 0.
    pub step: Option<isize>,
}

impl Slice {
    /// `slice(start, stop, step)`. Use `()` for what is to be left out.
    pub fn new(start: impl Bound, stop: impl Bound, step: impl Bound) -> Slice {
        Slice {
            start: start.bound(),
            stop: stop.bound(),
            step: step.bound(),
        }
    }

    /// The same with another step.
    pub fn step(self, step: impl Integer) -> Slice {
        Slice {
            step: Some(step.to_isize()),
            ..self
        }
    }
}

/// One entry of an index.
///
/// Usually these are made for you. To build an index at run time, collect them in a `Vec`:
///
/// ```
/// use rustynumpy as np;
/// use np::Item;
///
/// // The first element along the last axis, whatever number of dimensions there are.
/// let a = np::arange(12)?.reshape((3, 4))?;
/// let mut index: Vec<Item<'_>> = vec![Item::from(..); a.ndim()];
/// index[a.ndim() - 1] = Item::from(0);
/// assert_eq!(a.get(index)?, [0, 4, 8]);
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Item<'a> {
    /// Negative numbers count from the end.
    Integer(isize),
    /// Every index of a range.
    Slice(Slice),
    /// All axes that the other parts do not mention.
    Ellipsis,
    /// An additional axis with the length 1.
    NewAxis,
    /// An array of integers or booleans.
    Array(ArrayView<'a>),
}

/// An index: what `s![]` makes.
///
/// ```
/// use rustynumpy as np;
/// use rustynumpy::s;
///
/// let a = np::arange(12)?.reshape((3, 4))?;
/// let every_other = s![:, ::2];
/// assert_eq!(a.get(&every_other)?.shape(), [3, 2]);
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Index<'a>(pub(crate) Vec<Item<'a>>);

impl<'a> Index<'a> {
    #[doc(hidden)]
    pub fn new<const N: usize>(items: [Item<'a>; N]) -> Index<'a> {
        Index(items.into())
    }

    /// The entries.
    pub fn items(&self) -> &[Item<'a>] {
        &self.0
    }
}

/// What can be an entry of an index.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as an index",
    label = "expected an integer, a range, `NewAxis`, `Ellipsis`, or an array or list of integers or booleans",
    note = "`a == b` compares whole arrays and is one `bool`; `a.equal(&b)` is a mask",
    note = "indices for several axes are a tuple or `s![]`: `a.get((0, ..))`, `a.get(s![:, ::2])`"
)]
pub trait IndexItem<'a> {
    #[doc(hidden)]
    fn into_item(self) -> Item<'a>;

    /// If this is an integer.
    #[doc(hidden)]
    #[inline]
    fn integer(&self) -> Option<isize> {
        None
    }
}

/// An index: an integer, a range, `..`, [`NewAxis`], [`Ellipsis`], an array or a list of
/// integers or of booleans, or a tuple of these. [`s![]`](crate::s) makes one, too.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as an index",
    label = "expected an integer, a range, `NewAxis`, `Ellipsis`, an array or a list of integers or booleans, or a tuple of these"
)]
pub trait IntoIndex<'a> {
    #[doc(hidden)]
    fn into_index(self) -> Index<'a>;

    /// Where the element is that this selects, in bytes from the first one. `None` if it selects
    /// something else, or does not fit.
    ///
    /// Unsafe code relies on this. That is what the last argument is for: other crates cannot
    /// name its type, and so they cannot implement this method.
    #[doc(hidden)]
    #[inline]
    fn offset(&self, _shape: &[isize], _strides: &[isize], _: Trusted) -> Option<isize> {
        None
    }
}

/// See [`IntoIndex::offset`].
#[derive(Clone, Copy, Debug)]
pub struct Trusted;

/// The offset of the element at `index` along one axis.
#[inline]
fn offset_along(index: isize, len: isize, stride: isize) -> Option<isize> {
    let index = if index < 0 { index + len } else { index };
    (0 <= index && index < len).then(|| index * stride)
}

impl<'a, T: IndexItem<'a>> IntoIndex<'a> for T {
    fn into_index(self) -> Index<'a> {
        Index(vec![self.into_item()])
    }

    #[inline]
    fn offset(&self, shape: &[isize], strides: &[isize], _: Trusted) -> Option<isize> {
        let ([len], [stride]) = (shape, strides) else {
            return None;
        };
        offset_along(self.integer()?, *len, *stride)
    }
}

impl<'a> IntoIndex<'a> for Index<'a> {
    fn into_index(self) -> Index<'a> {
        self
    }

    fn offset(&self, shape: &[isize], strides: &[isize], _: Trusted) -> Option<isize> {
        if self.0.len() != shape.len() {
            return None;
        }
        let mut offset = 0;
        for ((item, &len), &stride) in self.0.iter().zip(shape).zip(strides) {
            let Item::Integer(index) = *item else {
                return None;
            };
            offset += offset_along(index, len, stride)?;
        }
        Some(offset)
    }
}

impl<'a> IntoIndex<'a> for &Index<'a> {
    fn into_index(self) -> Index<'a> {
        self.clone()
    }

    fn offset(&self, shape: &[isize], strides: &[isize], _: Trusted) -> Option<isize> {
        (**self).offset(shape, strides, Trusted)
    }
}

/// An index that is put together at run time, for any number of dimensions.
macro_rules! lists {
    ($([$($n:tt)*] $t:ty;)*) => {$(
        impl<'a, $($n)*> IntoIndex<'a> for $t {
            fn into_index(self) -> Index<'a> {
                Index(self.into())
            }
        }
    )*};
}

lists! {
    [] Vec<Item<'a>>;
    [] &[Item<'a>];
    [const N: usize] [Item<'a>; N];
    [const N: usize] &[Item<'a>; N];
}

impl<'a> IntoIndex<'a> for &Vec<Item<'a>> {
    fn into_index(self) -> Index<'a> {
        Index(self.clone())
    }
}

/// Selects everything, or the element of an array without dimensions.
impl<'a> IntoIndex<'a> for () {
    fn into_index(self) -> Index<'a> {
        Index(Vec::new())
    }

    #[inline]
    fn offset(&self, shape: &[isize], _strides: &[isize], _: Trusted) -> Option<isize> {
        shape.is_empty().then_some(0)
    }
}

macro_rules! tuples {
    ($($n:literal: $($T:ident $i:tt)*;)*) => {$(
        impl<'a, $($T: IndexItem<'a>),*> IntoIndex<'a> for ($($T,)*) {
            fn into_index(self) -> Index<'a> {
                Index(vec![$(self.$i.into_item()),*])
            }

            #[inline]
            fn offset(&self, shape: &[isize], strides: &[isize], _: Trusted) -> Option<isize> {
                let shape = <&[isize; $n]>::try_from(shape).ok()?;
                let strides = <&[isize; $n]>::try_from(strides).ok()?;
                Some(0 $(+ offset_along(self.$i.integer()?, shape[$i], strides[$i])?)*)
            }
        }
    )*};
}

tuples! {
    1: A 0;
    2: A 0 B 1;
    3: A 0 B 1 C 2;
    4: A 0 B 1 C 2 D 3;
    5: A 0 B 1 C 2 D 3 E 4;
    6: A 0 B 1 C 2 D 3 E 4 F 5;
    7: A 0 B 1 C 2 D 3 E 4 F 5 G 6;
    8: A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7;
}

#[diagnostic::do_not_recommend]
impl<'a, T: IndexItem<'a>> From<T> for Item<'a> {
    fn from(item: T) -> Item<'a> {
        item.into_item()
    }
}

macro_rules! numbers {
    ($($t:ty)*) => {$(
        impl<'a> IndexItem<'a> for $t {
            #[inline]
            fn into_item(self) -> Item<'a> {
                Item::Integer(self.to_isize())
            }

            #[inline]
            fn integer(&self) -> Option<isize> {
                Some(self.to_isize())
            }
        }

        impl<'a> IndexItem<'a> for &$t {
            #[inline]
            fn into_item(self) -> Item<'a> {
                Item::Integer(self.to_isize())
            }

            #[inline]
            fn integer(&self) -> Option<isize> {
                Some(self.to_isize())
            }
        }

        impl IndexListItem for $t {}
    )*};
}

numbers!(i8 i16 i32 i64 isize u8 u16 u32 u64 usize);

macro_rules! items {
    ($($t:ty: $x:ident => $item:expr;)*) => {$(
        impl<'a> IndexItem<'a> for $t {
            fn into_item(self) -> Item<'a> {
                let $x = self;
                $item
            }
        }
    )*};
}

items! {
    NewAxis: _x => Item::NewAxis;
    Ellipsis: _x => Item::Ellipsis;
    Slice: x => Item::Slice(x);
    RangeFull: _x => Item::Slice(Slice::default());
    Array: x => Item::Array(x.0);
    &Array: x => Item::Array(x.0.clone());
    ArrayView<'a>: x => Item::Array(x);
    &ArrayView<'a>: x => Item::Array(x.clone());
}

/// What lists of indices consist of: integers, or booleans. Either in a list or in a nested
/// one, like `[[0, 1], [2, 3]]`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "a list of `{Self}` cannot be used as an index",
    label = "lists in an index must consist of integers or booleans"
)]
pub trait IndexListItem: ListItem {}
impl IndexListItem for bool {}
impl<T: IndexListItem, const N: usize> IndexListItem for [T; N] {}

impl<'a, T: IndexListItem> IndexItem<'a> for &'a [T] {
    fn into_item(self) -> Item<'a> {
        Item::Array(T::view(self))
    }
}

impl<'a, T: IndexListItem> IndexItem<'a> for &'a Vec<T> {
    fn into_item(self) -> Item<'a> {
        Item::Array(T::view(self))
    }
}

impl<'a, T: IndexListItem, const N: usize> IndexItem<'a> for &'a [T; N] {
    fn into_item(self) -> Item<'a> {
        Item::Array(T::view(self))
    }
}

impl<'a, T: IndexListItem> IndexItem<'a> for Vec<T> {
    fn into_item(self) -> Item<'a> {
        Item::Array(T::array(self).0)
    }
}

impl<'a, T: IndexListItem, const N: usize> IndexItem<'a> for [T; N] {
    fn into_item(self) -> Item<'a> {
        Item::Array(T::array(Vec::from(self)).0)
    }
}

/// A bound of a [`Slice`]: an integer, or `()` or `None` if it is left out.
///
/// This trait cannot be implemented by other crates.
pub trait Bound {
    #[doc(hidden)]
    fn bound(self) -> Option<isize>;
}

impl Bound for () {
    fn bound(self) -> Option<isize> {
        None
    }
}

impl<T: Integer> Bound for T {
    fn bound(self) -> Option<isize> {
        Some(self.to_isize())
    }
}

impl<T: Integer> Bound for Option<T> {
    fn bound(self) -> Option<isize> {
        self.map(T::to_isize)
    }
}

/// The index that selects something along one axis, and everything along the others.
pub(crate) fn along<'a>(axis: usize, item: impl IndexItem<'a>) -> Index<'a> {
    let mut items = vec![Item::Slice(Slice::default()); axis];
    items.push(item.into_item());
    Index(items)
}

/// `start..stop` in `s![]`, whose bounds may have different types.
#[doc(hidden)]
pub fn slice(start: impl Bound, stop: impl Bound) -> Slice {
    Slice::new(start, stop, ())
}

/// `start..=stop`. If that is -1, the slice goes to the end: the number after it is 0.
#[doc(hidden)]
pub fn slice_inclusive(start: impl Bound, stop: impl Bound) -> Slice {
    let stop = stop.bound().filter(|&stop| stop != -1);
    Slice::new(start, stop.map(|stop| stop.saturating_add(1)), ())
}

macro_rules! ranges {
    ($($Range:ident $r:ident => $slice:expr;)*) => {$(
        impl<T: Integer> From<$Range<T>> for Slice {
            fn from($r: $Range<T>) -> Slice {
                $slice
            }
        }

        impl<'a, T: Integer> IndexItem<'a> for $Range<T> {
            fn into_item(self) -> Item<'a> {
                Item::Slice(self.into())
            }
        }
    )*};
}

ranges! {
    Range r => slice(r.start, r.end);
    RangeFrom r => slice(r.start, ());
    RangeTo r => slice((), r.end);
    RangeInclusive r => slice_inclusive(*r.start(), *r.end());
    RangeToInclusive r => slice_inclusive((), r.end);
}

impl From<RangeFull> for Slice {
    fn from(_: RangeFull) -> Slice {
        Slice::default()
    }
}

/// Makes an index in the notation of Python, or with Rust's ranges:
///
/// | Python            | here              | or                 |
/// |-------------------|-------------------|--------------------|
/// | `a[0, 1:]`        | `s![0, 1:]`       | `(0, 1..)`         |
/// | `a[1:-1]`         | `s![1:-1]`        | `s![1..-1]`        |
/// | `a[::2, 1:9:3]`   | `s![::2, 1:9:3]`  | `s![..;2, 1..9;3]` |
/// | `a[::-1]`         | `s![::-1]`        | `s![..;-1]`        |
/// | `a[..., 0]`       | `s![..., 0]`      | `(Ellipsis, 0)`    |
/// | `a[:, np.newaxis]`| `s![:, None]`     | `(.., NewAxis)`    |
/// | `a[mask, i + 1:]` | `s![&mask, i + 1:]` | `(&mask, i + 1..)` |
///
/// ```
/// use rustynumpy as np;
/// use np::s;
///
/// let a = np::arange(12)?.reshape((3, 4))?;
/// let n = 3usize;
/// assert_eq!(a.get(s![1:, ::2])?, [[4, 6], [8, 10]]);
/// assert_eq!(a.get(s![-1, 1:n])?, [9, 10]);
/// assert_eq!(a.get(s![:, None, 0])?.shape(), [3, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The bounds can be of different types. Without negative bounds and steps, a tuple does the
/// same; `clippy` complains about ranges like `1..-1` in tuples, since they are empty
/// elsewhere.
///
/// There is one difference to Python: between two names, the colons need a space, as in
/// `s![i: :step]`, since `i::step` is a path in Rust.
#[macro_export]
macro_rules! s {
    ($($index:tt)*) => {
        $crate::__index!([] [] $($index)*)
    };
}

/// Splits an index at the commas: `[finished entries] [tokens of the current entry] the rest`.
#[doc(hidden)]
#[macro_export]
macro_rules! __index {
    ([$($done:tt)*] [$($entry:tt)+] , $($rest:tt)*) => {
        $crate::__index!([$($done)* $crate::__entry!([] $($entry)+),] [] $($rest)*)
    };
    ([$($done:tt)*] [$($entry:tt)+]) => {
        $crate::Index::new([$($done)* $crate::__entry!([] $($entry)+)])
    };
    ([$($done:tt)*] []) => {
        $crate::Index::new([$($done)*])
    };
    ([$($done:tt)*] [$($entry:tt)*] $next:tt $($rest:tt)*) => {
        $crate::__index!([$($done)*] [$($entry)* $next] $($rest)*)
    };
}

/// One entry: `[tokens up to here] the rest`.
#[doc(hidden)]
#[macro_export]
macro_rules! __entry {
    ([] None) => { $crate::Item::NewAxis };
    ([] ...) => { $crate::Item::Ellipsis };
    ([$($start:tt)*] : $($rest:tt)*) => {
        $crate::__stop!(slice [$($start)*] [] $($rest)*)
    };
    // `a::b` is a path, but `a::2`, `::-1` and `::` are slices.
    ([$($start:tt)+] :: $name:ident $($rest:tt)*) => {
        $crate::__entry!([$($start)+ :: $name] $($rest)*)
    };
    ([$($start:tt)+] :: < $($rest:tt)*) => {
        $crate::__entry!([$($start)+ :: <] $($rest)*)
    };
    ([$($start:tt)+] :: ( $($step:tt)* ) $($rest:tt)*) => {
        ::core::compile_error!(
            "write `start: :step` with a space between the colons, since `cargo fmt` takes \
             `start::(step)` for a function call"
        )
    };
    ([$($start:tt)*] :: $($step:tt)*) => {
        $crate::__slice!(slice [$($start)*] [] [$($step)*])
    };
    ([$($start:tt)*] .. $($rest:tt)*) => {
        $crate::__stop!(slice [$($start)*] [] $($rest)*)
    };
    ([$($start:tt)*] ..= $($rest:tt)*) => {
        $crate::__stop!(slice_inclusive [$($start)*] [] $($rest)*)
    };
    // A range in a variable, with a step.
    ([$($range:tt)+] ; $step:expr) => {
        $crate::Item::Slice($crate::Slice::from($($range)+).step($step))
    };
    ([$($single:tt)+]) => { $crate::IndexItem::into_item($($single)+) };
    ([$($start:tt)*] $next:tt $($rest:tt)*) => {
        $crate::__entry!([$($start)* $next] $($rest)*)
    };
}

/// The end of a slice: `[start] [tokens of the end] the rest`.
#[doc(hidden)]
#[macro_export]
macro_rules! __stop {
    ($slice:ident $start:tt [$($stop:tt)*] : $($step:tt)*) => {
        $crate::__slice!($slice $start [$($stop)*] [$($step)*])
    };
    ($slice:ident $start:tt [$($stop:tt)*] ; $($step:tt)*) => {
        $crate::__slice!($slice $start [$($stop)*] [$($step)*])
    };
    ($slice:ident $start:tt [$($stop:tt)*] $next:tt $($rest:tt)*) => {
        $crate::__stop!($slice $start [$($stop)* $next] $($rest)*)
    };
    ($slice:ident $start:tt $stop:tt) => {
        $crate::__slice!($slice $start $stop [])
    };
}

/// `[start] [stop] [step]`, each of which may be empty.
#[doc(hidden)]
#[macro_export]
macro_rules! __slice {
    ($slice:ident [$($start:tt)*] [$($stop:tt)*] []) => {
        $crate::Item::Slice($crate::__private::$slice(($($start)*), ($($stop)*)))
    };
    ($slice:ident [$($start:tt)*] [$($stop:tt)*] [$($step:tt)+]) => {
        $crate::Item::Slice(
            $crate::__private::$slice(($($start)*), ($($stop)*)).step($($step)+)
        )
    };
}
