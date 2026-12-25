//! Rust types that can be array elements.

use std::fmt;

pub use half::f16;
pub use num_complex::Complex;

use crate::dtype::{DType, TypeNum};

/// Single precision complex (`complex64`).
#[allow(non_camel_case_types)]
pub type c64 = Complex<f32>;
/// Double precision complex (`complex128`).
#[allow(non_camel_case_types)]
pub type c128 = Complex<f64>;

/// A plain-data Rust type with a builtin dtype.
///
/// Array memory is untyped and may be unaligned, so elements are always
/// accessed through [`Element::read`] and [`Element::write`].
///
/// # Safety
///
/// `NUM` must be the type number whose in-memory representation is exactly
/// `Self`, and `read` must accept every bit pattern.
pub unsafe trait Element: Copy + PartialEq + fmt::Debug + Send + Sync + 'static {
    const NUM: TypeNum;
    const DTYPE: DType = DType::builtin(Self::NUM);

    /// Read one native-order element from possibly unaligned memory.
    ///
    /// # Safety
    /// `ptr` must be valid for reading `size_of::<Self>()` bytes.
    #[inline(always)]
    unsafe fn read(ptr: *const u8) -> Self {
        unsafe { (ptr as *const Self).read_unaligned() }
    }

    /// Write one native-order element to possibly unaligned memory.
    ///
    /// # Safety
    /// `ptr` must be valid for writing `size_of::<Self>()` bytes.
    #[inline(always)]
    unsafe fn write(ptr: *mut u8, value: Self) {
        unsafe { (ptr as *mut Self).write_unaligned(value) }
    }
}

// Any nonzero byte is a true bool: views can reinterpret arbitrary bytes.
unsafe impl Element for bool {
    const NUM: TypeNum = TypeNum::Bool;
    #[inline(always)]
    unsafe fn read(ptr: *const u8) -> bool {
        unsafe { *ptr != 0 }
    }
    #[inline(always)]
    unsafe fn write(ptr: *mut u8, value: bool) {
        unsafe { *ptr = value as u8 }
    }
}

macro_rules! impl_element {
    ($($t:ty => $num:ident),* $(,)?) => {
        $(unsafe impl Element for $t { const NUM: TypeNum = TypeNum::$num; })*
    };
}
impl_element! {
    i8 => Byte, u8 => UByte, i16 => Short, u16 => UShort, i32 => Int, u32 => UInt,
    i64 => Long, u64 => ULong, isize => Long, usize => ULong,
    f16 => Half, f32 => Float, f64 => Double, c64 => CFloat, c128 => CDouble,
}
