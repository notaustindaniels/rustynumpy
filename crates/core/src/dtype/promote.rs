//! Promotion and cast-safety rules between builtin numeric types.
//!
//! Only the numeric tables live here. Parametric dtypes (strings, datetimes,
//! structured types) are layered on top by `result_type`/`can_cast`.

use super::TypeNum;
use super::TypeNum::*;

/// Is the cast between two *type classes* lossless in NumPy's sense
/// (`np.can_cast(a, b, "safe")`)? Port of `_npy_can_cast_safely_table`.
pub const fn can_cast_types(from: TypeNum, to: TypeNum) -> bool {
    let (f, t) = (from.canonical(), to.canonical());
    if f as u8 == t as u8 {
        return true;
    }
    match f {
        Bool => !matches!(t, DateTime),
        Object => false,
        String => matches!(t, Object | Unicode | Void | VString),
        Unicode => matches!(t, Object | Void | VString),
        Void => matches!(t, Object),
        DateTime | TimeDelta => matches!(t, Object | String | Unicode | Void),
        VString => matches!(t, Object),
        _ => match t {
            Object | String | Unicode | Void => true,
            Bool | DateTime | VString => false,
            TimeDelta => {
                if f.is_signed() {
                    true
                } else {
                    f.is_unsigned() && f.itemsize() < 8
                }
            }
            _ => numeric_fits(f, t),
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

/// Smallest builtin numeric type both inputs can be safely cast to
/// (`np.promote_types` restricted to bool/int/float/complex/object).
///
/// Returns `None` if either input is not one of those.
pub fn promote_types(a: TypeNum, b: TypeNum) -> Option<TypeNum> {
    if a == b {
        return Some(a);
    }
    if a == Object || b == Object {
        return Some(Object);
    }
    if !a.is_number() || !b.is_number() {
        return None;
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
