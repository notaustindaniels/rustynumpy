//! `find` and its relatives for `StringDType` (`stringdtype_ufuncs.cpp`).

use super::{
    Missing, Text, buffer, each, get, inputs, method, pattern, resolve_common, string_loop,
};
use crate::bail;
use crate::dtype::TypeNum;
use crate::element::Element as _;
use crate::error::Result;
use crate::strings::buffer::{self as kernels, StartPosition};
use crate::ufunc::{LoopCtx, LoopData, UFuncBuilder};

type Search = fn(Text<'_>, Text<'_>, i64, i64) -> Result<i64>;

static SEARCHES: [(&str, Search); 5] = [
    ("find", |text, needle, start, end| Ok(kernels::find(text, needle, start, end))),
    ("rfind", |text, needle, start, end| Ok(kernels::rfind(text, needle, start, end))),
    ("index", kernels::index),
    ("rindex", kernels::rindex),
    ("count", |text, needle, start, end| Ok(kernels::count(text, needle, start, end))),
];

pub(super) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    use TypeNum::*;
    if let Some(i) = SEARCHES.iter().position(|(name, _)| *name == ufunc) {
        let def = method([VString, VString, Long, Long, Long], search, resolve_common);
        b.method(def.data(LoopData::Int(i as i64)));
        b.promoter(pattern("TUiii"), string_loop);
        b.promoter(pattern("UTiii"), string_loop);
    }
    let func = match ufunc {
        "startswith" => tail_match::<true>,
        "endswith" => tail_match::<false>,
        _ => return,
    };
    b.method(method([VString, VString, Long, Long, Bool], func, resolve_common));
    b.promoter(pattern("TUii?"), string_loop);
    b.promoter(pattern("UTii?"), string_loop);
}

/// `string_findlike_strided_loop`
unsafe fn search(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let LoopData::Int(index) = *ctx.static_data else { unreachable!("set in `register`") };
    let (name, search) = SEARCHES[index as usize];
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[text, needle, start, end, out]| {
            let (text, needle) = (missing.text(get(text)), missing.text(get(needle)));
            let (Some(text), Some(needle)) = (text, needle) else {
                bail!(Value, "'{name}' not supported for null values that are not strings.")
            };
            let (start, end) = (i64::read(start), i64::read(end));
            i64::write(out, search(buffer(text), buffer(needle), start, end)?);
            Ok(())
        })
    }
}

/// `string_startswith_endswith_strided_loop`
unsafe fn tail_match<const START: bool>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let direction = if START { StartPosition::Front } else { StartPosition::Back };
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[text, tail, start, end, out]| {
            let result = match (missing.text(get(text)), missing.text(get(tail))) {
                (Some(text), Some(tail)) => {
                    let (start, end) = (i64::read(start), i64::read(end));
                    kernels::tailmatch(buffer(text), buffer(tail), start, end, direction)
                }
                _ if missing.is_nan() => false,
                _ => bail!(
                    Value,
                    "'{}' not supported for null values that are not nan-like or strings.",
                    ctx.ufunc.name()
                ),
            };
            bool::write(out, result);
            Ok(())
        })
    }
}
