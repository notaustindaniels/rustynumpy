//! `numpy.char` (`_core/defchararray.py`, `compare_chararrays` in `multiarraymodule.c`).
//!
//! Most functions are those of [`numpy.strings`](super::fixed). This module adds the ones that
//! work in another way for the sake of old code, and [`CharArray`].

mod class;
mod split;

use std::sync::LazyLock;

pub use super::fixed::{
    CodecOpts, ExpandtabsOpts, PadOpts, RangeOpts, ReplaceOpts, Replacement, StringArg, StripOpts,
    TranslateOpts, Translation, add, capitalize, center, center_with, count, count_with, decode,
    decode_with, encode, encode_with, endswith, endswith_with, expandtabs, expandtabs_with, find,
    find_with, index, index_with, isalnum, isalpha, isdecimal, isdigit, islower, isnumeric,
    isspace, istitle, isupper, ljust, ljust_with, lower, lstrip, lstrip_with, mod_, replace,
    replace_with, rfind, rfind_with, rindex, rindex_with, rjust, rjust_with, rstrip, rstrip_with,
    startswith, startswith_with, str_len, strip, strip_with, swapcase, title, translate,
    translate_with, upper, zfill,
};
pub use class::{
    CharArray, CharArrayOpts, CharBuffer, CharOpts, CharSource, array, array_with, asarray,
    asarray_with,
};
pub use split::{
    SplitOpts, SplitlinesOpts, join, rsplit, rsplit_with, split, split_with, splitlines,
    splitlines_with,
};

use super::fixed::{self, loops};
use crate::args::Strides;
use crate::array::{NdArray, broadcast_shapes, expand_dims};
use crate::bail;
use crate::create::concatenate;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::operand::Operand;
use crate::strings::buffer::{Ascii, Utf32};
use crate::ufunc::table as ufuncs;
use crate::ufunc::{Identity, LoopDef, LoopFlags, UFunc, resolve};

/// The comparisons by their operators, and the ufuncs that ignore trailing whitespace.
static COMPARISONS: LazyLock<[(&str, UFunc); 6]> = LazyLock::new(|| {
    [
        ("==", "equal"),
        ("!=", "not_equal"),
        ("<", "less"),
        (">", "greater"),
        ("<=", "less_equal"),
        (">=", "greater_equal"),
    ]
    .map(|(operator, name)| (operator, rstrip_comparison(name)))
});

fn rstrip_comparison(name: &str) -> UFunc {
    let ufunc = UFunc::new(name, 2, 1, Identity::None, None, Vec::new());
    let ufunc = ufunc.expect("two inputs and an output are fine");
    let loops = [
        (TypeNum::String, loops::comparison_loop::<Ascii, true>(name)),
        (TypeNum::Unicode, loops::comparison_loop::<Utf32, true>(name)),
    ];
    for (num, func) in loops {
        let types = [num, num, TypeNum::Bool].map(DTypeClass::Concrete);
        let def = LoopDef::new(types, func.expect("the name of a comparison"));
        let def = def.resolve(resolve::fixed).flags(LoopFlags::NO_FPE);
        ufunc.add_loop(def).expect("three types");
    }
    ufunc
}

/// Compare strings with the operator `cmp`: `==`, `!=`, `<`, `>`, `<=` or `>=`. With `rstrip`,
/// whitespace at the end does not count.
///
/// `None` stands for Python's `NotImplemented`: one array has dtype `S`, the other one `U`.
///
/// ```
/// use rustynumpy_core::strings::chararray::compare_chararrays;
/// let equal = compare_chararrays("a ", "a", "==", true)?.unwrap();
/// assert!(equal.item::<bool>()?);
/// assert!(compare_chararrays("a", b"a", "==", true)?.is_none());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn compare_chararrays(
    a: impl Into<StringArg>,
    b: impl Into<StringArg>,
    cmp: &str,
    rstrip: bool,
) -> Result<Option<NdArray>> {
    let Some((_, stripping)) = COMPARISONS.iter().find(|(operator, _)| *operator == cmp) else {
        bail!(Value, "comparison must be '==', '!=', '<', '>', '<=', '>='");
    };
    let (a, b) = (a.into().array()?, b.into().array()?);
    let kinds = [a.dtype().num(), b.dtype().num()];
    if kinds.iter().any(|num| !matches!(num, TypeNum::String | TypeNum::Unicode)) {
        bail!(Type, "comparison of non-string arrays");
    }
    if kinds[0] != kinds[1] {
        return Ok(None);
    }
    let ufunc = match cmp {
        _ if rstrip => stripping,
        "==" => &ufuncs::EQUAL,
        "!=" => &ufuncs::NOT_EQUAL,
        "<" => &ufuncs::LESS,
        ">" => &ufuncs::GREATER,
        "<=" => &ufuncs::LESS_EQUAL,
        _ => &ufuncs::GREATER_EQUAL,
    };
    let inputs = [(&a).into(), (&b).into()];
    match output_with_single_axis(&a, &b)? {
        Some(out) => ufunc.call_into(inputs, &out).map(|()| Some(out)),
        None => ufunc.call(inputs).map(Some),
    }
}

/// The result if it has an axis of length one among others. NumPy lets an iterator allocate
/// it, whereas ufuncs may take a shorter way, and the strides of such axes show that.
fn output_with_single_axis(a: &NdArray, b: &NdArray) -> Result<Option<NdArray>> {
    let ndim = a.ndim().max(b.ndim());
    if ndim < 2 || ![a, b].iter().any(|x| x.shape().contains(&1)) {
        return Ok(None);
    }
    // Shapes that do not fit together are an error of the ufunc.
    let Ok(shape) = broadcast_shapes(&[a.shape(), b.shape()]) else { return Ok(None) };
    if !shape.contains(&1) || shape.contains(&0) {
        return Ok(None);
    }
    let [a, b] = [a.broadcast_to(&shape[..])?, b.broadcast_to(&shape[..])?];
    let strides = [&a, &b].map(|x| -> Strides {
        shape.iter().zip(x.strides()).map(|(&n, &step)| if n == 1 { 0 } else { step }).collect()
    });
    let like = [&strides[0][..], &strides[1][..]];
    // SAFETY: the comparison writes every element before anybody sees the array.
    let out = unsafe { NdArray::uninit_k_order(&shape, DType::BOOL, &like)? };
    Ok(Some(out))
}

fn compare(a: StringArg, b: StringArg, cmp: &str) -> Result<NdArray> {
    compare_chararrays(a, b, cmp, true)?
        .ok_or_else(|| Error::type_("comparison of arrays of dtype 'S' and 'U' is not implemented"))
}

macro_rules! comparisons {
    ($($name:ident $cmp:literal $what:literal;)*) => {$(
        #[doc = concat!("Is `a` ", $what, " `b`? Whitespace at the end does not count.")]
        ///
        /// NumPy returns `NotImplemented` if one array has dtype `S` and the other one `U`. Here
        /// that is a `TypeError`; see [`compare_chararrays`].
        pub fn $name(a: impl Into<StringArg>, b: impl Into<StringArg>) -> Result<NdArray> {
            compare(a.into(), b.into(), $cmp)
        }
    )*};
}
comparisons! {
    equal "==" "equal to";
    not_equal "!=" "different from";
    less "<" "less than";
    greater ">" "greater than";
    less_equal "<=" "less than or equal to";
    greater_equal ">=" "greater than or equal to";
}

/// Every string of `a` repeated `i` times: [`fixed::multiply`] with a `ValueError` for anything
/// but integers.
pub fn multiply(a: impl Into<StringArg>, i: impl Into<Operand>) -> Result<NdArray> {
    fixed::multiply(a, i).map_err(|e| {
        if e.is_type_error() { Error::value("Can only multiply by integers") } else { e }
    })
}

/// The text before the first `sep`, `sep` itself, and the text after it, along a new last axis.
///
/// ```
/// use rustynumpy_core::strings::chararray as char;
/// let parts = char::partition("a-b-c", "-")?;
/// assert_eq!(parts.shape(), [3]);
/// assert_eq!(parts.item_at(&[2])?.as_text().unwrap(), "b-c");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn partition(a: impl Into<StringArg>, sep: impl Into<StringArg>) -> Result<NdArray> {
    stack(fixed::partition(a, sep)?)
}

/// [`partition`] at the last `sep`.
pub fn rpartition(a: impl Into<StringArg>, sep: impl Into<StringArg>) -> Result<NdArray> {
    stack(fixed::rpartition(a, sep)?)
}

/// `np.stack(parts, axis=-1)`
fn stack(parts: [NdArray; 3]) -> Result<NdArray> {
    let parts = parts.iter().map(|part| expand_dims(part, -1)).collect::<Result<Vec<_>>>()?;
    concatenate(&parts, -1)
}
