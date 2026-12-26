//! Ufunc loops for `S` and `U` arrays (`string_ufuncs.cpp`) and the functions of
//! `numpy.strings` (`_core/strings.py`).

mod arg;
mod charmap;
mod codec;
mod funcs;
pub(crate) mod loops;
pub(crate) mod method;
pub(crate) mod percent;
mod resolve;
pub(crate) mod text;
pub(crate) mod time;

use crate::dtype::{ClassPattern, DTypeClass, TypeNum};
use crate::strings::buffer::{self, Ascii, Buffer, Encoding, Utf32};
use crate::ufunc::{LoopDef, LoopFlags, LoopFn, ResolveFn, UFuncBuilder};

pub use crate::umath::{add, equal, greater, greater_equal, less, less_equal, not_equal};
pub use arg::StringArg;
pub use funcs::*;
pub use method::{
    CodecOpts, Replacement, TranslateOpts, Translation, capitalize, decode, decode_with, encode,
    encode_with, lower, mod_, swapcase, title, translate, translate_with, upper,
};

use loops::{First, Last, PadCenter, PadLeft, PadRight, StripBoth, StripLeft, StripRight};
use resolve::{BOOL, INT64};

const BYTES: DTypeClass = DTypeClass::Concrete(TypeNum::String);
const STR: DTypeClass = DTypeClass::Concrete(TypeNum::Unicode);

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    register_encoding::<Ascii>(ufunc, BYTES, b);
    register_encoding::<Utf32>(ufunc, STR, b);
    if let Some(promoter) = resolve::promoter(ufunc) {
        b.promoter((0..b.nin + b.nout).map(|_| ClassPattern::Any), promoter);
    }
}

/// The loops for one kind of strings.
fn register_encoding<E>(ufunc: &str, s: DTypeClass, b: &mut UFuncBuilder)
where
    E: Encoding + loops::FillOf<E>,
    Ascii: loops::FillOf<E>,
    Utf32: loops::FillOf<E>,
{
    let mut add = |types: &[DTypeClass], func: LoopFn, resolver: ResolveFn| {
        let flags = match ufunc {
            "multiply" => LoopFlags::NO_FPE | LoopFlags::LATE_ERRORS,
            _ => LoopFlags::NO_FPE,
        };
        b.method(LoopDef::new(types.iter().copied(), func).resolve(resolver).flags(flags));
    };
    let fixed: ResolveFn = crate::ufunc::resolve::fixed;
    if let Some(func) = loops::comparison_loop::<E, false>(ufunc) {
        return add(&[s, s, BOOL], func, fixed);
    }
    match ufunc {
        "add" => add(&[s, s, s], loops::add::<E>, resolve::addition),
        "multiply" => {
            add(&[s, INT64, s], loops::multiply::<E, 0>, resolve::multiply);
            add(&[INT64, s, s], loops::multiply::<E, 1>, resolve::multiply);
        }
        "str_len" => {
            let func = loops::property::<E, _, _>(|text| text.num_codepoints() as i64);
            add(&[s, INT64], func, fixed);
        }
        "find" | "rfind" | "index" | "rindex" | "count" => {
            add(&[s, s, INT64, INT64, INT64], findlike::<E>(ufunc), fixed);
        }
        "startswith" => {
            let func = loops::search::<E, bool, _>(|a, b, i, j| Ok(buffer::startswith(a, b, i, j)));
            add(&[s, s, INT64, INT64, BOOL], func, fixed);
        }
        "endswith" => {
            let func = loops::search::<E, bool, _>(|a, b, i, j| Ok(buffer::endswith(a, b, i, j)));
            add(&[s, s, INT64, INT64, BOOL], func, fixed);
        }
        "_lstrip_whitespace" | "_rstrip_whitespace" | "_strip_whitespace" => {
            let func = match ufunc {
                "_lstrip_whitespace" => loops::strip_whitespace::<E, StripLeft>,
                "_rstrip_whitespace" => loops::strip_whitespace::<E, StripRight>,
                _ => loops::strip_whitespace::<E, StripBoth>,
            };
            add(&[s, s], func, resolve::like_input);
        }
        "_lstrip_chars" | "_rstrip_chars" | "_strip_chars" => {
            let func = match ufunc {
                "_lstrip_chars" => loops::strip_chars::<E, StripLeft>,
                "_rstrip_chars" => loops::strip_chars::<E, StripRight>,
                _ => loops::strip_chars::<E, StripBoth>,
            };
            add(&[s, s, s], func, resolve::like_input);
        }
        "_replace" => add(&[s, s, s, INT64, s], loops::replace::<E>, resolve::replace),
        "_expandtabs_length" => {
            add(&[s, INT64, INT64], loops::expandtabs_length::<E>, fixed);
        }
        "_expandtabs" => add(&[s, INT64, s], loops::expandtabs::<E>(), resolve::expandtabs),
        "_zfill" => add(&[s, INT64, s], loops::zfill::<E>(), resolve::zfill),
        "_center" | "_ljust" | "_rjust" => {
            add(&[s, INT64, BYTES, s], pad::<E, Ascii>(ufunc), resolve::pad);
            add(&[s, INT64, STR, s], pad::<E, Utf32>(ufunc), resolve::pad);
        }
        "_partition_index" => {
            let func = loops::partition::<E, First>;
            add(&[s, s, INT64, s, s, s], func, resolve::partition);
        }
        "_rpartition_index" => {
            let func = loops::partition::<E, Last>;
            add(&[s, s, INT64, s, s, s], func, resolve::partition);
        }
        "_slice" => add(&[s, INT64, INT64, INT64, s], loops::slice::<E>, resolve::slice),
        _ => {
            if let Some(func) = predicate::<E>(ufunc, s) {
                add(&[s, BOOL], func, fixed);
            }
        }
    }
}

fn findlike<E: Encoding>(ufunc: &str) -> LoopFn {
    use loops::search;
    match ufunc {
        "find" => search::<E, i64, _>(|a, b, i, j| Ok(buffer::find(a, b, i, j))),
        "rfind" => search::<E, i64, _>(|a, b, i, j| Ok(buffer::rfind(a, b, i, j))),
        "index" => search::<E, i64, _>(|a, b, i, j| buffer::index(a, b, i, j)),
        "rindex" => search::<E, i64, _>(|a, b, i, j| buffer::rindex(a, b, i, j)),
        _ => search::<E, i64, _>(|a, b, i, j| Ok(buffer::count(a, b, i, j))),
    }
}

fn pad<E: Encoding, F: loops::FillOf<E>>(ufunc: &str) -> LoopFn {
    match ufunc {
        "_center" => loops::pad::<E, F, PadCenter>,
        "_ljust" => loops::pad::<E, F, PadLeft>,
        _ => loops::pad::<E, F, PadRight>,
    }
}

/// `isalpha` and its relatives.
fn predicate<E: Encoding>(ufunc: &str, s: DTypeClass) -> Option<LoopFn> {
    fn all<E: Encoding>(f: impl Fn(Buffer<'_, E>) -> bool + Copy + 'static) -> Option<LoopFn> {
        Some(loops::property::<E, bool, _>(f))
    }
    match ufunc {
        "isalpha" => all::<E>(|text| text.is_alpha()),
        "isalnum" => all::<E>(|text| text.is_alnum()),
        "isdigit" => all::<E>(|text| text.is_digit()),
        "isspace" => all::<E>(|text| text.is_space()),
        "islower" => all::<E>(|text| text.is_lower()),
        "isupper" => all::<E>(|text| text.is_upper()),
        "istitle" => all::<E>(|text| text.is_title()),
        "isdecimal" if s == STR => all::<E>(|text| text.is_decimal()),
        "isnumeric" if s == STR => all::<E>(|text| text.is_numeric()),
        _ => None,
    }
}
