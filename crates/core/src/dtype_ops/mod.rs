//! Operations on single elements that sorting, searching and `nonzero` need: the
//! successor of NumPy's `PyArray_ArrFuncs` (`multiarray/arraytypes.c.src`,
//! `argfunc.dispatch.c.src`, `stringdtype/dtype.c`, `usertypes.c`).
//!
//! [`dtype_ops`] returns the functions of a dtype. The functions below it are what
//! most callers want: they take a dtype and a run of elements and pick the
//! fastest way. All of them accept unaligned and byte-swapped elements.

mod number;
mod object;
mod structured;
mod text;
mod user;
mod vector;

use std::cmp::Ordering;

use crate::array::NdArray;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::err;
use crate::error::{Error, Result};
use crate::with_number_type;
use number::{Number, Time};

/// Order of two elements of `dtype`, exactly as `np.sort` sees it: NaN and NaT
/// come last. (Half precision fields of structured elements have NaN first. NumPy
/// compares them with a function that sorting does not use otherwise.)
///
/// The answer need not be a consistent order. A missing string is `Greater` than
/// everything, itself included, and objects say what they like.
///
/// # Safety
/// Both pointers must hold initialised elements of `dtype`.
pub type CompareFn = unsafe fn(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering>;
/// Truth value of an element.
///
/// # Safety
/// The pointer must hold an initialised element of `dtype`.
pub type NonzeroFn = unsafe fn(dtype: &DType, a: *const u8) -> Result<bool>;
/// Position of the first extremum of `n` elements, or of the first NaN or NaT.
///
/// # Safety
/// `n > 0`, and there must be `n` initialised elements at distance `stride`.
pub type ArgFn = unsafe fn(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<usize>;

/// The operations of one dtype. An operation that a dtype does not have is
/// `None`; callers raise NumPy's error for it: [`no_compare`], [`not_ordered`].
///
/// A registered dtype provides these for elements in native byte order. They must
/// accept unaligned elements.
#[derive(Clone, Copy, Default)]
pub struct DTypeOps {
    pub compare: Option<CompareFn>,
    pub nonzero: Option<NonzeroFn>,
    pub argmax: Option<ArgFn>,
    pub argmin: Option<ArgFn>,
}

/// Run `$body` with `$T` bound to the [`Number`] of a numeric or datetime type
/// number and the constant `$SWAP` to whether elements are byte swapped.
macro_rules! with_number {
    ($dtype:expr, $T:ident, $SWAP:ident => $body:expr, _ => $other:expr) => {{
        let dtype: &DType = $dtype;
        if dtype.is_swapped() {
            const $SWAP: bool = true;
            with_number!(@type dtype, $T => $body, _ => $other)
        } else {
            const $SWAP: bool = false;
            with_number!(@type dtype, $T => $body, _ => $other)
        }
    }};
    (@type $dtype:expr, $T:ident => $body:expr, _ => $other:expr) => {
        match $dtype.num() {
            TypeNum::DateTime | TypeNum::TimeDelta => {
                type $T = Time;
                $body
            }
            num => with_number_type!(num, $T => $body, _ => $other),
        }
    };
}

/// The operations for elements of `dtype`. They work for any byte order.
pub fn dtype_ops(dtype: &DType) -> DTypeOps {
    let (argmax, argmin) = arg_fns(dtype);
    DTypeOps { compare: compare_fn(dtype), nonzero: nonzero_fn(dtype), argmax, argmin }
}

fn compare_fn(dtype: &DType) -> Option<CompareFn> {
    Some(match dtype.num() {
        // Sorting looks at the bytes, which can be others than 0 and 1.
        TypeNum::Bool => number::compare::<u8, false>,
        TypeNum::Object => object::compare,
        TypeNum::String => text::compare::<text::Bytes>,
        TypeNum::Unicode if dtype.is_swapped() => text::compare::<text::Ucs4<true>>,
        TypeNum::Unicode => text::compare::<text::Ucs4<false>>,
        TypeNum::VString => text::compare::<text::Variable>,
        TypeNum::Void => structured::compare,
        TypeNum::User => return user::ops(dtype).compare,
        _ => return with_number!(dtype, T, SWAP => Some(number::compare::<T, SWAP>), _ => None),
    })
}

fn nonzero_fn(dtype: &DType) -> Option<NonzeroFn> {
    Some(match dtype.num() {
        TypeNum::Object => object::nonzero,
        TypeNum::String | TypeNum::Unicode => text::any_byte,
        TypeNum::VString => text::nonzero,
        TypeNum::Void => structured::nonzero,
        TypeNum::User => return user::ops(dtype).nonzero,
        _ => return with_number!(dtype, T, SWAP => Some(number::nonzero::<T, SWAP>), _ => None),
    })
}

fn arg_fns(dtype: &DType) -> (Option<ArgFn>, Option<ArgFn>) {
    fn text<C: text::Order>() -> (Option<ArgFn>, Option<ArgFn>) {
        (Some(text::arg::<C, false>), Some(text::arg::<C, true>))
    }
    match dtype.num() {
        TypeNum::Bool => (Some(number::argmax_bool), Some(number::argmin_bool)),
        TypeNum::Object => (Some(object::arg::<false>), Some(object::arg::<true>)),
        TypeNum::String => text::<text::Bytes>(),
        TypeNum::Unicode if dtype.is_swapped() => text::<text::Ucs4<true>>(),
        TypeNum::Unicode => text::<text::Ucs4<false>>(),
        TypeNum::VString => text::<text::Variable>(),
        TypeNum::Void => (None, None),
        TypeNum::User => {
            let ops = user::ops(dtype);
            (ops.argmax, ops.argmin)
        }
        _ => with_number!(
            dtype, T, SWAP => (
                Some(number::arg::<T, SWAP, false>),
                Some(number::arg::<T, SWAP, true>),
            ),
            _ => (None, None)
        ),
    }
}

// --------------------------------------------------------------------- //
// Order
// --------------------------------------------------------------------- //

/// The order of the elements of one dtype.
#[derive(Clone, Copy)]
pub struct SortOrder<'a> {
    dtype: &'a DType,
    compare: CompareFn,
}

impl SortOrder<'_> {
    /// See [`CompareFn`].
    ///
    /// # Safety
    /// Both pointers must hold initialised elements of the dtype.
    #[inline]
    pub unsafe fn compare(&self, a: *const u8, b: *const u8) -> Result<Ordering> {
        unsafe { (self.compare)(self.dtype, a, b) }
    }
    /// Does `a` belong before `b`?
    ///
    /// # Safety
    /// Both pointers must hold initialised elements of the dtype.
    #[inline]
    pub unsafe fn is_less(&self, a: *const u8, b: *const u8) -> Result<bool> {
        Ok(unsafe { self.compare(a, b) }? == Ordering::Less)
    }
}

/// The order of elements of `dtype`, or `None` if it has none; see
/// [`require_order`].
pub fn sort_order(dtype: &DType) -> Option<SortOrder<'_>> {
    compare_fn(dtype).map(|compare| SortOrder { dtype, compare })
}

/// The order that a registered dtype has for `np.sort` and `np.argsort` alone:
/// [`UserDType::sort_loop`](crate::dtype::UserDType::sort_loop).
pub fn sort_loop_order(dtype: &DType) -> Option<SortOrder<'_>> {
    let DTypeClass::User(class) = dtype.class() else { return None };
    class.get().sort_loop().map(|compare| SortOrder { dtype, compare })
}

/// [`sort_order`], or the error of `np.sort`, `argsort` and `partition`.
pub fn require_order(dtype: &DType) -> Result<SortOrder<'_>> {
    sort_order(dtype).ok_or_else(no_compare)
}

/// Is `a == b` true for two elements? As for arrays: NaN, NaT and missing
/// strings that act like NaN are not equal to themselves, and structured elements
/// are equal if all fields are.
///
/// # Safety
/// Both pointers must hold initialised elements of `dtype`.
pub unsafe fn elements_equal(dtype: &DType, a: *const u8, b: *const u8) -> Result<bool> {
    unsafe {
        match dtype.num() {
            TypeNum::Object => object::equal(a, b),
            TypeNum::VString => Ok(text::equal(dtype, a, b)),
            TypeNum::Void => structured::equal(dtype, a, b),
            // Registered dtypes define `==` with a loop of `np.equal`, which is out
            // of reach here; their order is the next best source.
            TypeNum::String | TypeNum::Unicode | TypeNum::User => {
                Ok(require_order(dtype)?.compare(a, b)? == Ordering::Equal)
            }
            _ => with_number!(
                dtype, T, SWAP => Ok(number::read::<T, SWAP>(a).equals(number::read::<T, SWAP>(b))),
                _ => Err(no_compare())
            ),
        }
    }
}

// --------------------------------------------------------------------- //
// Truth
// --------------------------------------------------------------------- //

/// Truth value of the element at `p`.
///
/// # Safety
/// `p` must hold an initialised element of `dtype`.
pub unsafe fn is_true(dtype: &DType, p: *const u8) -> Result<bool> {
    unsafe { require_nonzero(dtype)?(dtype, p) }
}

fn require_nonzero(dtype: &DType) -> Result<NonzeroFn> {
    nonzero_fn(dtype).ok_or_else(|| err!(Type, "dtype {dtype} does not have a truth value"))
}

/// `bool(a)`: the truth value of an array of size one, an error for others.
///
/// If objects can be arrays, an array can contain itself, and this never ends. Such a
/// runtime has to limit the depth, as NumPy does with Python's recursion limit.
pub fn truth_value(a: &NdArray) -> Result<bool> {
    match a.size() {
        1 => unsafe { is_true(a.dtype(), a.data_ptr()) },
        0 => Err(err!(
            Value,
            "The truth value of an empty array is ambiguous. \
             Use `array.size > 0` to check that an array is not empty."
        )),
        _ => Err(err!(
            Value,
            "The truth value of an array with more than one element is ambiguous. \
             Use a.any() or a.all()"
        )),
    }
}

/// Position of the first of `n` elements that is true.
///
/// # Safety
/// There must be `n` initialised elements of `dtype` at distance `stride`.
pub unsafe fn first_nonzero(
    dtype: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<Option<usize>> {
    if let Some(loops) = truth_loops(dtype) {
        let i = unsafe { vector::call(loops.find, p, stride, n) }?;
        return Ok((i < n).then_some(i));
    }
    let nonzero = require_nonzero(dtype)?;
    for i in 0..n {
        if unsafe { nonzero(dtype, p.wrapping_offset(i as isize * stride)) }? {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

/// Is any of `n` elements true?
///
/// # Safety
/// There must be `n` initialised elements of `dtype` at distance `stride`.
pub unsafe fn any_nonzero(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<bool> {
    Ok(unsafe { first_nonzero(dtype, p, stride, n) }?.is_some())
}

/// How many of `n` elements are true?
///
/// # Safety
/// There must be `n` initialised elements of `dtype` at distance `stride`.
pub unsafe fn count_nonzero_run(
    dtype: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    if let Some(loops) = truth_loops(dtype) {
        return unsafe { vector::call(loops.count, p, stride, n) };
    }
    let nonzero = require_nonzero(dtype)?;
    let mut count = 0;
    for i in 0..n {
        count += unsafe { nonzero(dtype, p.wrapping_offset(i as isize * stride)) }? as usize;
    }
    Ok(count)
}

/// Loops that find and count true elements. Swapping bytes changes only whether
/// a floating point number is a negative zero.
fn truth_loops(dtype: &DType) -> Option<&'static vector::Loops> {
    if dtype.is_swapped() && (dtype.num().is_float() || dtype.num().is_complex()) {
        return None;
    }
    with_number!(@type dtype, T => Some(T::loops()), _ => None)
}

// --------------------------------------------------------------------- //
// Errors for missing operations
// --------------------------------------------------------------------- //

/// `np.sort`, `argsort`, `partition` and `argpartition` without `compare`.
pub fn no_compare() -> Error {
    err!(Type, "type does not have compare function")
}
/// `np.lexsort` if key `item` has no `compare`.
pub fn no_compare_item(item: usize) -> Error {
    err!(Type, "item {item} type does not have compare function")
}
/// `np.searchsorted` without `compare`.
pub fn no_search() -> Error {
    err!(Type, "compare not supported for type")
}
/// `np.sort` with a combination of flags that no algorithm offers.
pub fn no_sort_function() -> Error {
    err!(Type, "no current sort function meets the requirements")
}
/// `np.argsort` with a combination of flags that no algorithm offers.
pub fn no_argsort_function() -> Error {
    err!(Type, "no current argsort function meets the requirements")
}
/// `np.argmax` and `np.argmin` for dtypes that have no such function.
pub fn not_ordered() -> Error {
    err!(Type, "data type not ordered")
}
/// `np.argmax` and `np.argmin` (`func`) of nothing.
pub fn empty_sequence(func: &str) -> Error {
    err!(Value, "attempt to get {func} of an empty sequence")
}
