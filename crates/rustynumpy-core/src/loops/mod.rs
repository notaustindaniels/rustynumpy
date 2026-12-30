//! Inner loops of the numeric, datetime and object ufuncs (`loops*.c.src`,
//! `matmul.c.src`, `clip.cpp`).

mod boolean;
mod clip;
mod complex;
mod division;
mod dot;
mod drive;
mod extremum;
mod float;
mod half;
mod indexed;
mod int;
mod isa;
mod matmul;
mod object;
mod pairwise;
mod parts;
#[cfg(test)]
mod tests;
mod vector;

pub use dot::{DotFn, dot, dotc};
pub(crate) use dot::{vector_product, without_stray_flags};
pub use indexed::get as indexed;
#[cfg(target_arch = "aarch64")]
pub(crate) use indexed::native_extremum;
use isa::Selected;
pub use isa::{Copies, Targets, probe};
pub(crate) use matmul::{gemm, gemv, gram, operand as matrix_operand};

use crate::math::int as math_int;
use crate::ufunc::{LoopFn, Ufunc};
use std::ffi::{c_int, c_long, c_short, c_uint, c_ulong, c_ushort};

/// The loop of a built-in ufunc for a type string such as `"dd->d"`. Every pair
/// that occurs in [`crate::ufunc::definitions`] has one.
pub fn get(ufunc: &str, types: &str) -> Option<LoopFn> {
    Some(select(ufunc, types)?.func)
}

/// Compiled and selected targets for each dispatched ufunc loop, in
/// registration order. The result describes the actual kernels in this
/// build. Target masks change the selection, never the compiled set.
pub fn targets() -> impl Iterator<Item = (&'static str, &'static str, Targets)> {
    crate::ufunc::definitions::DEFINITIONS
        .iter()
        .flat_map(|def| {
            def.types.split_whitespace().filter_map(move |types| {
                let choice = select(def.name, types)?;
                Some((def.name, types, choice.targets?))
            })
        })
}

fn select(ufunc: &str, types: &str) -> Option<Selected> {
    if types.contains(['M', 'm']) {
        return crate::datetimes::loops::get(ufunc, types)
            .map(|func| Selected::plain(func).math(isa::AVX2));
    }
    let (inputs, _outputs) = types.split_once("->")?;
    match (ufunc, inputs) {
        ("ldexp", "ei") => return Some(half::ldexp_i32()),
        ("ldexp", "el" | "eq") => return Some(half::ldexp_i64()),
        ("ldexp", "fi") => return Some(float::ldexp::<f32, i32>()),
        ("ldexp", "fl" | "fq") => return Some(float::ldexp::<f32, i64>()),
        ("ldexp", "gi") => return Some(float::ldexp::<rnp_math::LongDouble, i32>()),
        ("ldexp", "di") => return Some(float::ldexp::<f64, i32>()),
        ("ldexp", "gl" | "gq") => return Some(float::ldexp::<rnp_math::LongDouble, i64>()),
        ("ldexp", "dl" | "dq") => return Some(float::ldexp::<f64, i64>()),
        // The one loop that differs from that of `l` and `L`, in the flags it leaves.
        ("left_shift", "qq" | "QQ") => return Some(int::left_shift::<u64>()),
        (_, "qQ") => return compare_i64_u64(ufunc),
        (_, "Qq") => return compare_u64_i64(ufunc),
        _ => {}
    }
    let code = *inputs.as_bytes().first()?;
    match ufunc {
        "matmul" | "matvec" | "vecmat" | "vecdot" => return matmul::get(ufunc, code),
        "clip" if code != b'O' => return clip::get(code),
        _ => {}
    }
    match code {
        b'?' => boolean::get(ufunc),
        b'b' => int::get::<i8>(ufunc),
        b'B' => int::get::<u8>(ufunc),
        b'h' => int::get::<c_short>(ufunc),
        b'H' => int::get::<c_ushort>(ufunc),
        b'i' => int::get::<c_int>(ufunc),
        b'I' => int::get::<c_uint>(ufunc),
        b'l' => int::get::<c_long>(ufunc),
        b'L' => int::get::<c_ulong>(ufunc),
        b'q' => int::get::<i64>(ufunc),
        b'Q' => int::get::<u64>(ufunc),
        b'e' => half::get(ufunc),
        b'f' => float::get::<f32>(ufunc),
        b'g' if rnp_math::NATIVE_EXTENDED => float::extended(ufunc),
        b'd' | b'g' => float::get::<f64>(ufunc),
        b'F' => complex::get::<f32>(ufunc),
        b'G' if rnp_math::NATIVE_EXTENDED => complex::extended(ufunc),
        b'D' | b'G' => complex::get::<f64>(ufunc),
        b'O' => object::get(ufunc, types).map(Selected::plain),
        _ => None,
    }
}

/// Adds the methods that cannot be described by a type string, such as those of
/// `real` and `imag`.
pub fn register(ufunc: &mut Ufunc) {
    parts::register(ufunc);
}

/// The comparisons of `int64` with `uint64` (`LONGLONG_qQ_bool_@kind@`).
fn compare_i64_u64(ufunc: &str) -> Option<Selected> {
    use drive::zip;
    use isa::avx512;
    Some(match ufunc {
        "equal" => avx512(zip(|a, b| math_int::equal_i64_u64(a, b) as u8)),
        "not_equal" => avx512(zip(|a, b| math_int::not_equal_i64_u64(a, b) as u8)),
        "less" => avx512(zip(|a, b| math_int::less_i64_u64(a, b) as u8)),
        "less_equal" => avx512(zip(|a, b| math_int::less_equal_i64_u64(a, b) as u8)),
        "greater" => avx512(zip(|a, b| math_int::greater_i64_u64(a, b) as u8)),
        "greater_equal" => avx512(zip(|a, b| math_int::greater_equal_i64_u64(a, b) as u8)),
        _ => return None,
    })
}

/// The comparisons of `uint64` with `int64` (`LONGLONG_Qq_bool_@kind@`).
fn compare_u64_i64(ufunc: &str) -> Option<Selected> {
    use drive::zip;
    use isa::avx512_exchanged;
    Some(match ufunc {
        "equal" => avx512_exchanged(zip(|a, b| math_int::equal_i64_u64(a, b) as u8)),
        "not_equal" => avx512_exchanged(zip(|a, b| math_int::not_equal_i64_u64(a, b) as u8)),
        "less" => avx512_exchanged(zip(|a, b| math_int::greater_i64_u64(a, b) as u8)),
        "less_equal" => avx512_exchanged(zip(|a, b| math_int::greater_equal_i64_u64(a, b) as u8)),
        "greater" => avx512_exchanged(zip(|a, b| math_int::less_i64_u64(a, b) as u8)),
        "greater_equal" => avx512_exchanged(zip(|a, b| math_int::less_equal_i64_u64(a, b) as u8)),
        _ => return None,
    })
}
