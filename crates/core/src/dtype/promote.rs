//! Promotion and cast safety between dtype classes.
//!
//! Only the tables for classes live here (`_npy_can_cast_safely_table`,
//! `_npy_type_promotion_table`). Parameters (lengths, units, fields) are handled
//! by [`cast::cast_info`](crate::cast::cast_info) and `common_dtype`.

use super::TypeNum;
use super::TypeNum::*;

/// Is the cast between two builtin classes safe (`np.can_cast(a, b)`), leaving
/// lengths and units aside?
pub const fn can_cast_types(from: TypeNum, to: TypeNum) -> bool {
    let (f, t) = (from.canonical(), to.canonical());
    if f as u8 == t as u8 {
        return true;
    }
    match f {
        String => matches!(t, Object | Unicode | Void),
        Unicode => matches!(t, Object | Void),
        Void | VString => matches!(t, Object),
        DateTime | TimeDelta => matches!(t, Object | Void | VString),
        Object | User => false,
        _ => match t {
            Object | String | Unicode | Void | VString => true,
            Bool | DateTime | User => false,
            TimeDelta => f.is_bool() || f.is_signed() || (f.is_unsigned() && f.itemsize() < 8),
            _ => f.is_bool() || numeric_fits(f, t),
        },
    }
}

const fn numeric_fits(f: TypeNum, t: TypeNum) -> bool {
    let (fs, ts) = (f.itemsize(), t.real_part().itemsize());
    if f.is_unsigned() {
        if t.is_unsigned() {
            fs <= ts
        } else if t.is_signed() {
            fs < ts
        } else {
            fs < ts || (fs == ts && fs >= 8)
        }
    } else if f.is_signed() {
        if t.is_signed() {
            fs <= ts
        } else if t.is_unsigned() {
            false
        } else {
            fs < ts || (fs == ts && fs >= 8)
        }
    } else if f.is_float() {
        (t.is_float() || t.is_complex()) && fs <= ts
    } else {
        t.is_complex() && f.real_part().itemsize() <= ts
    }
}

/// Smallest builtin class both inputs can be cast to safely
/// (`np.promote_types`, leaving lengths and units aside), or `None` if NumPy
/// raises a `DTypePromotionError`.
pub fn promote_types(a: TypeNum, b: TypeNum) -> Option<TypeNum> {
    if a == b {
        return (a != User).then_some(a);
    }
    // `a` is the one that comes last in this list; it decides.
    let rank = |t| match t {
        Object => 7,
        User => 6,
        VString => 5,
        DateTime => 4,
        TimeDelta => 3,
        Void => 2,
        Unicode | String => 1,
        _ => 0,
    };
    let (a, b) = if rank(a) >= rank(b) { (a, b) } else { (b, a) };
    match a {
        Object => return Some(Object),
        User | Void => return None,
        VString => return (b == Unicode).then_some(VString),
        DateTime => return (b == TimeDelta).then_some(DateTime),
        TimeDelta => {
            let fits = b.is_bool() || b.is_integer() && can_cast_types(b, TimeDelta);
            return fits.then_some(TimeDelta);
        }
        Unicode => return Some(Unicode),
        String => return Some(if b == Unicode { Unicode } else { String }),
        _ => {}
    }
    // Higher type number wins between equivalent types (long/longlong, ...).
    if a.canonical() == b.canonical() {
        return Some(a.max(b));
    }
    if can_cast_types(a, b) {
        return Some(b);
    }
    if can_cast_types(b, a) {
        return Some(a);
    }
    // Candidates from small to large; the first that holds both wins.
    const ORDER: [TypeNum; 13] = [
        Short,
        Int,
        Long,
        LongLong,
        Half,
        Float,
        Double,
        LongDouble,
        CFloat,
        CDouble,
        CLongDouble,
        UShort,
        UInt,
    ];
    ORDER.into_iter().find(|&t| can_cast_types(a, t) && can_cast_types(b, t))
}
