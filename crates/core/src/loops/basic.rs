//! `add`, `subtract` and `multiply` on numbers.

use super::kernel::{binary, reorderable};
use crate::ufunc::UFuncBuilder;

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    macro_rules! integers {
        ($kernel:ident, $op:ident) => {
            integers!($kernel, $op, i8 "bb->b", u8 "BB->B", i16 "hh->h", u16 "HH->H",
                i32 "ii->i", u32 "II->I", i64 "ll->l", u64 "LL->L", i64 "qq->q", u64 "QQ->Q")
        };
        ($kernel:ident, $op:ident, $($t:ident $row:literal),*) => {{
            $(b.row($row, $kernel(|x: $t, y: $t| x.$op(y)));)*
        }};
    }
    match ufunc {
        "add" => {
            b.row("??->?", reorderable(|x: bool, y: bool| x | y));
            integers!(reorderable, wrapping_add);
        }
        "subtract" => integers!(binary, wrapping_sub),
        "multiply" => {
            b.row("??->?", reorderable(|x: bool, y: bool| x & y));
            integers!(reorderable, wrapping_mul);
        }
        _ => {}
    }
}
