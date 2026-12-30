//! The link between Rust types and NumPy type numbers.

use crate::dtype::TypeNum;
use rnp_math::{c64, c128, f16};

/// Rust types that are the in-memory representation of a NumPy type.
///
/// # Safety
/// `Self` must have exactly the size, alignment and bit-level meaning of the
/// elements of `TYPE` in native byte order.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    const TYPE: TypeNum;
}

macro_rules! elements {
    ($($t:ty => $num:ident,)*) => {$(
        // SAFETY: same size, alignment and representation.
        unsafe impl Element for $t {
            const TYPE: TypeNum = TypeNum::$num;
        }
    )*};
}

elements! {
    bool => Bool,
    i8 => INT8,
    u8 => UINT8,
    i16 => INT16,
    u16 => UINT16,
    i32 => INT32,
    u32 => UINT32,
    i64 => INT64,
    u64 => UINT64,
    isize => INTP,
    usize => UINTP,
    f16 => Half,
    f32 => Float,
    f64 => Double,
    c64 => CFloat,
    c128 => CDouble,
}

rnp_math::extended_only! {
    elements! {
        rnp_math::LongDouble => LongDouble,
        rnp_math::CLongDouble => CLongDouble,
    }
}

/// Expands `$body` with `$T` bound to the Rust type that represents a numeric
/// type number, including bool (as `u8`, because the memory of a bool array may
/// hold any byte). `$other` handles everything else.
#[macro_export]
macro_rules! match_numeric {
    ($num:expr, $T:ident => $body:expr, _ => $other:expr) => {{
        use $crate::dtype::TypeNum as Num;
        match $num {
            Num::Bool | Num::UByte => {
                type $T = u8;
                $body
            }
            Num::Byte => {
                type $T = i8;
                $body
            }
            Num::Short => {
                type $T = i16;
                $body
            }
            Num::UShort => {
                type $T = u16;
                $body
            }
            Num::Int => {
                type $T = std::ffi::c_int;
                $body
            }
            Num::UInt => {
                type $T = std::ffi::c_uint;
                $body
            }
            Num::Long => {
                type $T = std::ffi::c_long;
                $body
            }
            Num::ULong => {
                type $T = std::ffi::c_ulong;
                $body
            }
            Num::LongLong => {
                type $T = i64;
                $body
            }
            Num::ULongLong => {
                type $T = u64;
                $body
            }
            Num::Half => {
                type $T = $crate::math::f16;
                $body
            }
            Num::Float => {
                type $T = f32;
                $body
            }
            Num::LongDouble => {
                type $T = $crate::math::LongDouble;
                $body
            }
            Num::Double => {
                type $T = f64;
                $body
            }
            Num::CFloat => {
                type $T = $crate::math::c64;
                $body
            }
            Num::CLongDouble => {
                type $T = $crate::math::CLongDouble;
                $body
            }
            Num::CDouble => {
                type $T = $crate::math::c128;
                $body
            }
            _ => $other,
        }
    }};
}
