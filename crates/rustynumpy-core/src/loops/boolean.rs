//! Loops for `bool`.
//!
//! Ported from the boolean section of `loops.c.src`, `loops_logical.dispatch.cpp` and
//! `loops_comparison.dispatch.c.src`. The memory of a boolean array may hold any byte,
//! and everything but zero is true.

use super::drive::{Column, fill, map, reducing, zip, zip_commutative};
use super::int::copy;
use super::isa::{avx2, avx512_exchanged, plain};
use crate::ufunc::LoopFn;

/// The loop of a ufunc whose inputs are all of type `bool`.
pub(super) fn get(ufunc: &str) -> Option<LoopFn> {
    Some(match ufunc {
        "add" | "logical_or" | "bitwise_or" | "maximum" | "fmax" => avx2(reducing(
            zip_commutative(|a: u8, b: u8| (a | b != 0) as u8),
            |acc, b: Column<u8>| (acc != 0 || any(b, |x| x != 0)) as u8,
        )),
        "multiply" | "logical_and" | "bitwise_and" | "minimum" | "fmin" => avx2(reducing(
            zip_commutative(|a: u8, b: u8| (a != 0) as u8 & (b != 0) as u8),
            |acc, b: Column<u8>| (acc != 0 && !any(b, |x| x == 0)) as u8,
        )),
        "logical_xor" | "bitwise_xor" | "not_equal" => avx2(reducing(
            zip_commutative(|a: u8, b: u8| (a != 0) as u8 ^ (b != 0) as u8),
            |acc, b: Column<u8>| b.fold((acc != 0) as u8, |acc, x| acc ^ (x != 0) as u8),
        )),
        "equal" => avx2(zip_commutative(|a: u8, b: u8| ((a != 0) == (b != 0)) as u8)),
        "less" => avx2(zip(|a: u8, b: u8| (a == 0) as u8 & (b != 0) as u8)),
        "less_equal" => avx2(zip(|a: u8, b: u8| (a == 0) as u8 | (b != 0) as u8)),
        "greater" => avx512_exchanged(zip(|a: u8, b: u8| (a == 0) as u8 & (b != 0) as u8)),
        "greater_equal" => avx512_exchanged(zip(|a: u8, b: u8| (a == 0) as u8 | (b != 0) as u8)),
        "logical_not" | "invert" => avx2(map(|x: u8| (x == 0) as u8)),
        "absolute" => avx2(map(|x: u8| (x != 0) as u8)),
        "floor" | "ceil" | "trunc" => copy::<u8>(),
        "_ones_like" | "isfinite" => plain(fill(|| 1u8)),
        "isnan" | "isinf" => plain(fill(|| 0u8)),
        _ => return None,
    })
}

/// Whether the condition holds for any element. Stops looking soon after the first one.
#[inline(always)]
fn any(bytes: Column<u8>, condition: impl Fn(u8) -> bool) -> bool {
    let Some(bytes) = bytes.as_slice() else {
        return (0..bytes.len()).any(|i| condition(bytes.get(i)));
    };
    // Testing whole blocks can be vectorised, stopping within them cannot.
    let (blocks, rest) = bytes.as_chunks::<256>();
    let any_in = |block: &[u8; 256]| block.iter().fold(false, |found, &x| found | condition(x));
    blocks.iter().any(any_in) || rest.iter().any(|&x| condition(x))
}
