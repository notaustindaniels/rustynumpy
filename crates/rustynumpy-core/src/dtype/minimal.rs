//! `np.min_scalar_type` (`min_scalar_type_num` in `multiarray/convert_datatype.c`).

use super::{DType, TypeNum};
use crate::raw::RawArray;
use rnp_math::{Float, LongDouble as L};

/// The smallest dtype that holds the value of a zero-dimensional array of numbers.
/// Integers may become unsigned, floating point numbers may lose precision but not
/// their magnitude. Anything else gives the array's own dtype.
///
/// # Safety
/// The array's memory must be readable.
pub unsafe fn min_scalar_type(array: &RawArray) -> DType {
    let num = array.dtype.num();
    if array.ndim() > 0 || !num.is_numeric() {
        return array.dtype.clone();
    }
    let size = num.itemsize();
    let mut value = [0u8; 32];
    // SAFETY: the element is readable, and no number is larger than 32 bytes.
    unsafe { std::ptr::copy_nonoverlapping(array.data, value.as_mut_ptr(), size) };
    if array.dtype.is_swapped() {
        let part = if num.is_complex() { size / 2 } else { size };
        value[..size]
            .chunks_exact_mut(part)
            .for_each(<[u8]>::reverse);
    }
    DType::builtin(smallest(&value, num))
}

fn smallest(bytes: &[u8; 32], num: TypeNum) -> TypeNum {
    let size = num.itemsize();
    let mut word = [0; 8];
    word[..size.min(8)].copy_from_slice(&bytes[..size.min(8)]);
    let float = |index: usize, size: usize| {
        let part = &bytes[index * size..(index + 1) * size];
        match size {
            4 => L::from_f32(f32::from_ne_bytes(part.try_into().expect("4 bytes"))),
            8 => L::from_f64(f64::from_ne_bytes(part.try_into().expect("8 bytes"))),
            _ => L::from_ne_bytes(part.try_into().expect("native long double")),
        }
    };
    let within = |x: L, limit: f64| -L::from_f64(limit) < x && x < L::from_f64(limit);
    match num.kind() {
        b'u' => {
            let value = match size {
                1 => word[0] as u64,
                2 => u16::from_ne_bytes([word[0], word[1]]) as u64,
                4 => u32::from_ne_bytes([word[0], word[1], word[2], word[3]]) as u64,
                _ => u64::from_ne_bytes(word),
            };
            smallest_unsigned(value, num)
        }
        b'i' => {
            let value = match size {
                1 => word[0] as i8 as i64,
                2 => i16::from_ne_bytes([word[0], word[1]]) as i64,
                4 => i32::from_ne_bytes([word[0], word[1], word[2], word[3]]) as i64,
                _ => i64::from_ne_bytes(word),
            };
            if value < 0 {
                match value {
                    _ if size == 1 || value >= i8::MIN as i64 => TypeNum::Byte,
                    _ if size == 2 || value >= i16::MIN as i64 => TypeNum::Short,
                    _ if size > 4 && value >= i32::MIN as i64 => TypeNum::Int,
                    _ => num,
                }
            } else {
                let unsigned = match size {
                    1 => TypeNum::UByte,
                    2 => TypeNum::UShort,
                    4 => TypeNum::UInt,
                    _ => TypeNum::ULongLong,
                };
                smallest_unsigned(value as u64, unsigned)
            }
        }
        b'f' if num != TypeNum::Half => {
            let value = float(0, size);
            match num {
                _ if within(value, 65000.0) || !value.is_finite() => TypeNum::Half,
                TypeNum::Float => num,
                _ if within(value, 3.4e38) => TypeNum::Float,
                TypeNum::LongDouble if within(value, 1.7e308) => TypeNum::Double,
                _ => num,
            }
        }
        b'c' if num != TypeNum::CFloat => {
            let (re, im) = (float(0, size / 2), float(1, size / 2));
            match num {
                _ if within(re, 3.4e38) && within(im, 3.4e38) => TypeNum::CFloat,
                TypeNum::CLongDouble if within(re, 1.7e308) && within(im, 1.7e308) => {
                    TypeNum::CDouble
                }
                _ => num,
            }
        }
        _ => num,
    }
}

/// `num` is what values too large for the smaller types keep.
fn smallest_unsigned(value: u64, num: TypeNum) -> TypeNum {
    if value <= u8::MAX as u64 {
        TypeNum::UByte
    } else if value <= u16::MAX as u64 {
        TypeNum::UShort
    } else if value <= u32::MAX as u64 && num.itemsize() > 4 {
        TypeNum::UInt
    } else {
        num
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::ByteOrderChange;
    use crate::element::Element;
    use rnp_math::{c64, c128, f16};

    fn smallest_for<T: Element>(mut value: T) -> u8 {
        let array = RawArray::scalar((&raw mut value).cast(), DType::of::<T>());
        // SAFETY: `value` is alive.
        unsafe { min_scalar_type(&array) }.num().char()
    }

    #[test]
    fn by_value() {
        // np.min_scalar_type(x).char
        assert_eq!(
            [0i64, 255, 256, 65536, 1 << 32].map(smallest_for),
            *b"BBHIQ"
        );
        assert_eq!(
            [-1i64, -128, -129, -32769, i64::MIN].map(smallest_for),
            [b'b', b'b', b'h', b'i', TypeNum::INT64.char()]
        );
        assert_eq!(
            [smallest_for(5i8), smallest_for(-5i8), smallest_for(300i16)],
            *b"BbH"
        );
        assert_eq!(
            [
                smallest_for(1u64 << 40),
                smallest_for(70000u32),
                smallest_for(1u8)
            ],
            [TypeNum::UINT64, TypeNum::UINT32, TypeNum::UByte].map(TypeNum::char)
        );
        assert_eq!(
            [1.0f64, 65000.0, -1e30, 1e300, f64::NAN, f64::INFINITY].map(smallest_for),
            *b"effdee"
        );
        assert_eq!(
            [
                smallest_for(1e30f32),
                smallest_for(0f32),
                smallest_for(f16::from_f32(1.0))
            ],
            *b"fee"
        );
        assert_eq!(
            [
                smallest_for(c128::new(1.0, 2.0)),
                smallest_for(c128::new(1e300, 0.0))
            ],
            *b"FD"
        );
        assert_eq!(
            [
                smallest_for(c128::new(f64::NAN, 0.0)),
                smallest_for(c64::new(0.0, 0.0))
            ],
            *b"DF"
        );
        assert_eq!(smallest_for(true), b'?');
    }

    #[test]
    fn other_arrays_keep_their_dtype() {
        let swapped = DType::of::<i32>().new_byteorder(ByteOrderChange::Swap);
        let mut value = 300i32.swap_bytes();
        let scalar = RawArray::scalar((&raw mut value).cast(), swapped.clone());
        // SAFETY: `value` is alive.
        assert_eq!(unsafe { min_scalar_type(&scalar) }, DType::of::<u16>());
        let array = RawArray::contiguous((&raw mut value).cast(), &[1], swapped.clone(), true);
        // SAFETY: as above.
        assert_eq!(unsafe { min_scalar_type(&array) }, swapped);
    }
}
