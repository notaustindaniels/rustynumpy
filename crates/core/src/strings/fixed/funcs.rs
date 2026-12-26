//! The functions of `numpy.strings` that are made of ufuncs (`_core/strings.py`).
//!
//! The ufuncs whose results can be longer than their inputs need an output, so that these
//! functions find out first how long the results get.

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use smallvec::SmallVec;

use super::arg::StringArg;
use crate::args::{Axis, Dims};
use crate::array::{NdArray, broadcast_shapes};
use crate::create::{CopytoOpts, LikeOpts, copyto_with, empty_like_with};
use crate::dtype::info::{AbstractType, issubdtype};
use crate::dtype::{DType, TypeNum, result_type};
use crate::error::Result;
use crate::operand::{Operand, WeakScalar};
use crate::pytext::repr_f64;
use crate::ufunc::table as ufuncs;
use crate::ufunc::{ReduceOpts, UFunc, UFuncOpts};
use crate::umath;
use crate::{bail, err};

macro_rules! properties {
    ($($(#[$doc:meta])* $name:ident = $ufunc:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(x: impl Into<StringArg>) -> Result<NdArray> {
            ufuncs::$ufunc.call([x.into().operand()])
        }
    )*};
}
properties! {
    /// Whether each string consists of letters and is not empty: `np.strings.isalpha`.
    isalpha = ISALPHA;
    /// Whether each string consists of letters and digits and is not empty.
    isalnum = ISALNUM;
    /// Whether each string consists of digits and is not empty.
    isdigit = ISDIGIT;
    /// Whether each string consists of whitespace and is not empty.
    isspace = ISSPACE;
    /// Whether each string has cased characters, all of them in lowercase.
    islower = ISLOWER;
    /// Whether each string has cased characters, all of them in uppercase.
    isupper = ISUPPER;
    /// Whether each string has words, all of them with an uppercase first letter and in
    /// lowercase otherwise.
    istitle = ISTITLE;
    /// Whether each string consists of decimal digits and is not empty. Not for bytes.
    isdecimal = ISDECIMAL;
    /// Whether each string consists of characters with a numeric value and is not empty. Not
    /// for bytes.
    isnumeric = ISNUMERIC;
    /// Number of characters, or of bytes for dtype `S`: `np.strings.str_len`.
    str_len = STR_LEN;
}

/// The part of each string that [`find_with`] and its relatives look at. Both bounds may be
/// arrays; negative ones count from the end.
#[derive(Clone, Debug)]
pub struct RangeOpts {
    pub start: Operand,
    /// `None` is the end of the string.
    pub end: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for RangeOpts {
    fn default() -> Self {
        RangeOpts { start: 0.into(), end: None, __more: () }
    }
}

macro_rules! searches {
    ($($(#[$doc:meta])* $name:ident, $with:ident($sub:ident) = $ufunc:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(a: impl Into<StringArg>, $sub: impl Into<StringArg>) -> Result<NdArray> {
            $with(a, $sub, &RangeOpts::default())
        }

        #[doc = concat!("[`", stringify!($name), "()`] within a part of each string.")]
        pub fn $with(
            a: impl Into<StringArg>,
            $sub: impl Into<StringArg>,
            opts: &RangeOpts,
        ) -> Result<NdArray> {
            let end = opts.end.clone().unwrap_or(i64::MAX.into());
            let (a, sub) = (a.into().operand(), $sub.into().operand());
            ufuncs::$ufunc.call([a, sub, opts.start.clone(), end])
        }
    )*};
}
searches! {
    /// Position of the first `sub` in each string, or -1.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_core::strings::fixed as strings;
    /// let a = strings::multiply("ab", &NdArray::from_vec(vec![1i64, 2]))?;
    /// assert_eq!(strings::find(&a, "ba")?.to_vec::<i64>()?, [-1, 1]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    find, find_with(sub) = FIND;
    /// Position of the last `sub` in each string, or -1.
    rfind, rfind_with(sub) = RFIND;
    /// Position of the first `sub` in each string, which must be there.
    index, index_with(sub) = INDEX;
    /// Position of the last `sub` in each string, which must be there.
    rindex, rindex_with(sub) = RINDEX;
    /// How often `sub` occurs in each string without overlap.
    count, count_with(sub) = COUNT;
    /// Whether each string begins with `prefix`.
    startswith, startswith_with(prefix) = STARTSWITH;
    /// Whether each string ends with `suffix`.
    endswith, endswith_with(suffix) = ENDSWITH;
}

/// Options of [`strip_with`] and its relatives.
#[derive(Clone, Debug, Default)]
pub struct StripOpts {
    /// The characters to remove, in any order. `None` is whitespace.
    pub chars: Option<StringArg>,
    #[doc(hidden)]
    pub __more: (),
}

macro_rules! strips {
    ($($(#[$doc:meta])* $name:ident, $with:ident = $whitespace:ident, $chars:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(a: impl Into<StringArg>) -> Result<NdArray> {
            $with(a, &StripOpts::default())
        }

        #[doc = concat!("[`", stringify!($name), "()`] for other characters.")]
        pub fn $with(a: impl Into<StringArg>, opts: &StripOpts) -> Result<NdArray> {
            let a = a.into().operand();
            match &opts.chars {
                None => ufuncs::$whitespace.call([a]),
                Some(chars) => ufuncs::$chars.call([a, chars.clone().operand()]),
            }
        }
    )*};
}
strips! {
    /// Remove whitespace at the beginning of each string.
    lstrip, lstrip_with = LSTRIP_WHITESPACE, LSTRIP_CHARS;
    /// Remove whitespace at the end of each string.
    rstrip, rstrip_with = RSTRIP_WHITESPACE, RSTRIP_CHARS;
    /// Remove whitespace at both ends of each string.
    strip, strip_with = STRIP_WHITESPACE, STRIP_CHARS;
}

/// `np.any(condition)`
fn any(condition: &NdArray) -> Result<bool> {
    let opts = ReduceOpts { axis: Axis::None, ..<_>::default() };
    ufuncs::LOGICAL_OR.reduce_with(condition, &opts)?.item::<bool>()
}

/// Array of an argument that has to have an integer dtype.
fn integers(value: Operand, name: &str) -> Result<NdArray> {
    if let Operand::Weak(WeakScalar::Int(i)) = &value
        && i.as_i64().is_none()
        && i.as_u64().is_none()
    {
        bail!(Type, "unsupported type object for operand '{name}'");
    }
    let value = value.to_array()?;
    if !issubdtype(value.dtype(), AbstractType::Integer) {
        bail!(Type, "unsupported type {} for operand '{name}'", value.dtype());
    }
    Ok(value)
}

/// The dtype like that of `a` for strings of up to `sizes.max()` characters. Sizes that were
/// calculated with floating point numbers do not make a dtype, as in NumPy.
fn wide_enough(a: &NdArray, sizes: &NdArray) -> Result<DType> {
    let opts = ReduceOpts { axis: Axis::None, ..<_>::default() };
    let max = ufuncs::MAXIMUM.reduce_with(sizes, &opts)?;
    let max = match max.dtype().num() {
        TypeNum::Double => repr_f64(max.item()?),
        _ => max.astype(DType::I64)?.item::<i64>()?.to_string(),
    };
    format!("{}{max}", a.dtype().char()).parse()
}

/// `np.empty_like(a, shape, dtype)` for a ufunc to fill.
fn output(a: &NdArray, shape: &[usize], dtype: DType) -> Result<NdArray> {
    empty_like_with(
        a,
        &LikeOpts { dtype: Some(dtype), shape: Some(shape.to_vec()), ..<_>::default() },
    )
}

fn call_into<const N: usize>(ufunc: &UFunc, args: [Operand; N], out: NdArray) -> Result<NdArray> {
    ufunc.call_into(args, &out)?;
    Ok(out)
}

fn shape_of(arrays: &[&NdArray]) -> Result<Dims> {
    let shapes: SmallVec<[&[usize]; 4]> = arrays.iter().map(|a| a.shape()).collect();
    broadcast_shapes(&shapes)
}

/// Each string repeated `i` times, or an empty one if that is negative: `np.strings.multiply`.
///
/// ```
/// use rustynumpy_core::strings::fixed as strings;
/// assert_eq!(strings::multiply("ab", 3)?.to_scalar()?.as_text().unwrap(), "ababab");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn multiply(a: impl Into<StringArg>, i: impl Into<Operand>) -> Result<NdArray> {
    let a = a.into().array()?;
    let i = umath::maximum(integers(i.into(), "i")?, 0)?;
    if a.dtype().num() == TypeNum::VString {
        return umath::multiply(a, i);
    }
    let lengths = str_len(&a)?;
    let limit = umath::divide(i64::MAX, umath::maximum(&i, 1)?)?;
    if any(&umath::greater(&lengths, limit)?)? {
        bail!(Overflow, "Overflow encountered in string multiply");
    }
    let sizes = umath::multiply(lengths, &i)?;
    let out = output(&a, sizes.shape(), wide_enough(&a, &sizes)?)?;
    call_into(&ufuncs::MULTIPLY, [a.into(), i.into()], out)
}

/// Options of [`expandtabs_with`].
#[derive(Clone, Debug)]
pub struct ExpandtabsOpts {
    /// Distance of the tab stops: an integer or an array.
    pub tabsize: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ExpandtabsOpts {
    fn default() -> Self {
        ExpandtabsOpts { tabsize: 8.into(), __more: () }
    }
}

/// Replace tabs by spaces up to the next column that is a multiple of 8.
pub fn expandtabs(a: impl Into<StringArg>) -> Result<NdArray> {
    expandtabs_with(a, &ExpandtabsOpts::default())
}

/// [`expandtabs()`] for another distance of the tab stops. Tabs vanish if it is not positive.
pub fn expandtabs_with(a: impl Into<StringArg>, opts: &ExpandtabsOpts) -> Result<NdArray> {
    let a = a.into().array()?;
    let tabsize = opts.tabsize.to_array()?;
    if a.dtype().num() == TypeNum::VString {
        return ufuncs::EXPANDTABS.call([a.into(), tabsize.into()]);
    }
    let sizes = ufuncs::EXPANDTABS_LENGTH.call([(&a).into(), (&tabsize).into()])?;
    let out = output(&a, sizes.shape(), wide_enough(&a, &sizes)?)?;
    call_into(&ufuncs::EXPANDTABS, [a.into(), tabsize.into()], out)
}

/// Options of [`center_with`] and its relatives.
#[derive(Clone, Debug)]
pub struct PadOpts {
    /// One character, or an array of them.
    pub fillchar: StringArg,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for PadOpts {
    fn default() -> Self {
        PadOpts { fillchar: " ".into(), __more: () }
    }
}

fn pad(ufunc: &UFunc, a: StringArg, width: Operand, opts: &PadOpts) -> Result<NdArray> {
    let width = integers(width, "width")?;
    let a = a.array()?;
    let fill = opts.fillchar.array()?;
    if any(&umath::not_equal(str_len(&fill)?, 1)?)? {
        bail!(Type, "The fill character must be exactly one character long");
    }
    if result_type([&a, &fill])?.num() == TypeNum::VString {
        return ufunc.call([a.into(), width.into(), fill.into()]);
    }
    let fill = fill.astype(a.dtype())?;
    let width = umath::maximum(str_len(&a)?, width)?;
    // Arrays without elements have no width. `center` finds that out before it looks whether
    // the shapes fit together, the others afterwards.
    let mut dtype = wide_enough(&a, &width);
    if std::ptr::eq(ufunc, &*ufuncs::CENTER) {
        dtype = Ok(dtype?);
    }
    let shape = shape_of(&[&a, &width, &fill])?;
    let out = output(&a, &shape, dtype?)?;
    call_into(ufunc, [a.into(), width.into(), fill.into()], out)
}

macro_rules! pads {
    ($($(#[$doc:meta])* $name:ident, $with:ident = $ufunc:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(a: impl Into<StringArg>, width: impl Into<Operand>) -> Result<NdArray> {
            $with(a, width, &PadOpts::default())
        }

        #[doc = concat!("[`", stringify!($name), "()`] with another character than a space.")]
        pub fn $with(
            a: impl Into<StringArg>,
            width: impl Into<Operand>,
            opts: &PadOpts,
        ) -> Result<NdArray> {
            pad(&ufuncs::$ufunc, a.into(), width.into(), opts)
        }
    )*};
}
pads! {
    /// Each string with spaces on both sides, so that it is `width` characters long.
    center, center_with = CENTER;
    /// Each string followed by spaces, so that it is `width` characters long.
    ljust, ljust_with = LJUST;
    /// Each string after spaces, so that it is `width` characters long.
    rjust, rjust_with = RJUST;
}

/// Each string filled up with zeros on the left, behind a sign, so that it is `width`
/// characters long.
pub fn zfill(a: impl Into<StringArg>, width: impl Into<Operand>) -> Result<NdArray> {
    let width = integers(width.into(), "width")?;
    let a = a.into().array()?;
    if a.dtype().num() == TypeNum::VString {
        return ufuncs::ZFILL.call([a.into(), width.into()]);
    }
    let width = umath::maximum(str_len(&a)?, width)?;
    let shape = shape_of(&[&a, &width])?;
    let out = output(&a, &shape, wide_enough(&a, &width)?)?;
    call_into(&ufuncs::ZFILL, [a.into(), width.into()], out)
}

/// Options of [`replace_with`].
#[derive(Clone, Debug)]
pub struct ReplaceOpts {
    /// How many occurrences to replace; all if it is negative.
    pub count: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ReplaceOpts {
    fn default() -> Self {
        ReplaceOpts { count: (-1).into(), __more: () }
    }
}

/// Replace every `old` in each string by `new`.
pub fn replace(
    a: impl Into<StringArg>,
    old: impl Into<StringArg>,
    new: impl Into<StringArg>,
) -> Result<NdArray> {
    replace_with(a, old, new, &ReplaceOpts::default())
}

/// [`replace()`] for a limited number of occurrences.
pub fn replace_with(
    a: impl Into<StringArg>,
    old: impl Into<StringArg>,
    new: impl Into<StringArg>,
    opts: &ReplaceOpts,
) -> Result<NdArray> {
    let count = integers(opts.count.clone(), "count")?;
    let a = a.into().array()?;
    let (old, new) = (old.into(), new.into());
    let (old_is_plain, new_is_plain) = (old.is_plain(), new.is_plain());
    let (old, new) = (old.array()?, new.array()?);
    if result_type([&a, &old, &new])?.num() == TypeNum::VString {
        return ufuncs::REPLACE.call([a.into(), old.into(), new.into(), count.into()]);
    }
    // Longer strings than those of `a` are cut off.
    let old = if old_is_plain { old.astype(a.dtype())? } else { old };
    let new = if new_is_plain { new.astype(a.dtype())? } else { new };
    let all = ufuncs::COUNT.call([(&a).into(), (&old).into(), 0.into(), i64::MAX.into()])?;
    let counts = umath::minimum(&all, &count)?;
    let negative = umath::less(&count, 0)?;
    copyto_with(&counts, &all, &CopytoOpts { where_: Some(negative), ..<_>::default() })?;
    let growth = umath::subtract(str_len(&new)?, str_len(&old)?)?;
    let sizes = umath::add(str_len(&a)?, umath::multiply(&counts, growth)?)?;
    let out = output(&a, sizes.shape(), wide_enough(&a, &sizes)?)?;
    call_into(&ufuncs::REPLACE, [a.into(), old.into(), new.into(), counts.into()], out)
}

/// The values of a freshly calculated array of `int64`, broadcast to `shape`.
fn values(a: &NdArray, shape: &[usize]) -> Result<Vec<i64>> {
    a.broadcast_to(shape)?.to_vec::<i64>()
}

fn split_at(a: StringArg, sep: StringArg, last: bool) -> Result<[NdArray; 3]> {
    let (a, sep) = (a.array()?, sep.array()?);
    if result_type([&a, &sep])?.num() == TypeNum::VString {
        let ufunc = if last { &ufuncs::RPARTITION } else { &ufuncs::PARTITION };
        let parts = ufunc.call_with(&[a.into(), sep.into()], &UFuncOpts::default())?;
        return parts.into_inner_array();
    }
    let sep = sep.astype(a.dtype())?;
    let find = if last { rfind } else { find };
    let position = find(&a, &sep)?;
    let shape = Dims::from_slice(position.shape());
    let a_len = values(&str_len(&a)?, &shape)?;
    let sep_len = values(&str_len(&sep)?, &shape)?;
    let (mut before, mut middle, mut after) = (None, 1, None);
    let mut found = false;
    for ((&at, &n), &m) in position.to_vec::<i64>()?.iter().zip(&a_len).zip(&sep_len) {
        let (head, tail) = match (at < 0, last) {
            (true, false) => (n, 0),
            (true, true) => (0, n),
            _ => (at, n - at - m),
        };
        before = before.max(Some(head));
        after = after.max(Some(tail));
        // The longest separator counts, even one that was not found.
        middle = middle.max(m);
        found |= at >= 0;
    }
    let (Some(before), Some(after)) = (before, after) else {
        // The error of `max()` for an empty array.
        return Err(wide_enough(&a, &position).err().unwrap_or(err!(Value, "empty array")));
    };
    let middle = if found { middle } else { 1 };
    let c = a.dtype().char();
    let dtype: DType = format!("{c}{before},{c}{middle},{c}{after}").parse()?;
    let out = output(&a, &shape, dtype)?;
    let parts = [out.field_view("f0")?, out.field_view("f1")?, out.field_view("f2")?];
    let ufunc = if last { &ufuncs::RPARTITION_INDEX } else { &ufuncs::PARTITION_INDEX };
    let opts = UFuncOpts { out: parts.iter().cloned().map(Some).collect(), ..<_>::default() };
    ufunc.call_with(&[a.into(), sep.into(), position.into()], &opts)?;
    Ok(parts)
}

/// Turns the outputs of a ufunc with three of them into an array.
trait IntoThree {
    fn into_inner_array(self) -> Result<[NdArray; 3]>;
}
impl IntoThree for SmallVec<[NdArray; 2]> {
    fn into_inner_array(self) -> Result<[NdArray; 3]> {
        self.into_vec().try_into().map_err(|_| err!(Runtime, "the ufunc has not three outputs"))
    }
}

/// Split each string at the first `sep` into what comes before it, `sep` itself and what comes
/// after it. Strings without `sep` are followed by two empty ones.
///
/// ```
/// use rustynumpy_core::strings::fixed as strings;
/// let parts = strings::partition("key=value", "=")?;
/// let parts = parts.map(|part| part.to_scalar().unwrap().as_text().unwrap());
/// assert_eq!(parts, ["key", "=", "value"]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn partition(a: impl Into<StringArg>, sep: impl Into<StringArg>) -> Result<[NdArray; 3]> {
    split_at(a.into(), sep.into(), false)
}

/// [`partition()`] at the last `sep`. Strings without `sep` come after two empty ones.
pub fn rpartition(a: impl Into<StringArg>, sep: impl Into<StringArg>) -> Result<[NdArray; 3]> {
    split_at(a.into(), sep.into(), true)
}

/// Bounds of [`slice()`]: integers or arrays of them, with the meaning they have in Python.
/// Ranges of integers convert to it.
#[derive(Clone, Debug, Default)]
pub struct StrSlice {
    pub start: Option<Operand>,
    pub stop: Option<Operand>,
    /// Distance of the characters, 1 by default. If it is negative, the characters come in
    /// reverse order.
    pub step: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

macro_rules! slice_from {
    ($($t:ty),*) => {$(
        impl From<Range<$t>> for StrSlice {
            fn from(r: Range<$t>) -> StrSlice {
                let (start, stop) = (Some(r.start.into()), Some(r.end.into()));
                StrSlice { start, stop, ..<_>::default() }
            }
        }
        impl From<RangeFrom<$t>> for StrSlice {
            fn from(r: RangeFrom<$t>) -> StrSlice {
                StrSlice { start: Some(r.start.into()), ..<_>::default() }
            }
        }
        impl From<RangeTo<$t>> for StrSlice {
            fn from(r: RangeTo<$t>) -> StrSlice {
                StrSlice { stop: Some(r.end.into()), ..<_>::default() }
            }
        }
    )*};
}
slice_from!(i32, i64, isize);
impl From<RangeFull> for StrSlice {
    fn from(_: RangeFull) -> StrSlice {
        StrSlice::default()
    }
}
impl From<&StrSlice> for StrSlice {
    fn from(slice: &StrSlice) -> StrSlice {
        slice.clone()
    }
}

/// A part of each string: `np.strings.slice`. The result has the dtype of `a`.
///
/// ```
/// use rustynumpy_core::strings::fixed as strings;
/// assert_eq!(strings::slice("abcdef", 1..-1)?.to_scalar()?.as_text().unwrap(), "bcde");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn slice(a: impl Into<StringArg>, bounds: impl Into<StrSlice>) -> Result<NdArray> {
    let StrSlice { start, stop, step, .. } = bounds.into();
    let step = integers(step.unwrap_or(1.into()), "step")?;
    if any(&umath::equal(&step, 0)?)? {
        bail!(Value, "slice step cannot be zero");
    }
    // Where a missing bound is depends on the direction.
    let bound = |forwards: i64, backwards: i64| -> Result<Operand> {
        let reverse = umath::less(&step, 0)?;
        let bounds = reverse.to_vec::<bool>()?;
        let bounds = bounds.into_iter().map(|r| if r { backwards } else { forwards }).collect();
        Ok(NdArray::from_vec(bounds).reshape(reverse.shape())?.into())
    };
    let start = start.map_or_else(|| bound(0, i64::MAX), Ok)?;
    let stop = stop.map_or_else(|| bound(i64::MAX, i64::MIN), Ok)?;
    ufuncs::SLICE.call([a.into().operand(), start, stop, step.into()])
}
