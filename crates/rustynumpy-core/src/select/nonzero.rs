//! Testing elements for truth and counting the true ones.
//!
//! Ported from the `@TYPE@_nonzero` functions of `multiarray/arraytypes.c.src`,
//! `nonzero` in `multiarray/stringdtype/dtype.c` and `PyArray_CountNonzero` in
//! `multiarray/item_selection.c`.

use super::item::{Swap, load};
use crate::dtype::{DType, Field, TypeNum};
use crate::error::Result;
use crate::match_numeric;
use crate::math::{Complex, f16};
use crate::object::{self, ObjPtr, ObjectVTable};
use crate::raw::{RawArray, StridedLoop};
use crate::vstring::{self, VStringInfo};
use std::ops::AddAssign;

/// Tests elements of one dtype for truth (`PyArray_ArrFuncs.nonzero`).
///
/// Numbers are true unless they are zero, so NaN and NaT are true. Fixed-width
/// strings and plain void elements are true if any of their bytes is not zero,
/// structured elements if any field is true, and variable-width strings if they
/// are not empty.
pub struct NonzeroTest(Rule);

enum Rule {
    /// Counts the true ones among strided numbers.
    Number(unsafe fn(*const u8, isize, usize) -> usize),
    /// True if any of this many bytes is not zero.
    Bytes(usize),
    Object(&'static ObjectVTable),
    VString(VStringInfo),
    /// Byte offsets and types of the fields.
    Struct(Box<[(usize, Rule)]>),
    /// A function of a user-defined class.
    User(crate::dtype::user::Nonzero),
}

/// Numbers that can be zero.
trait Zero: Swap {
    /// Unsigned integer as wide as the number, or half as wide if it is complex.
    /// Counting in it keeps the lanes of vector registers at the same width.
    type Counter: Copy + From<bool> + AddAssign + Into<u64>;
    /// The largest count that fits.
    const LIMIT: usize;

    fn is_nonzero(self) -> bool;
}

macro_rules! zero {
    ($($t:ty => $counter:ty, |$x:ident| $nonzero:expr;)*) => {$(
        impl Zero for $t {
            type Counter = $counter;
            const LIMIT: usize = if size_of::<$counter>() < size_of::<usize>() {
                <$counter>::MAX as usize
            } else {
                usize::MAX
            };
            #[inline(always)]
            fn is_nonzero(self) -> bool {
                let $x = self;
                $nonzero
            }
        }
    )*};
}
zero! {
    i8 => u8, |x| x != 0;
    u8 => u8, |x| x != 0;
    i16 => u16, |x| x != 0;
    u16 => u16, |x| x != 0;
    i32 => u32, |x| x != 0;
    u32 => u32, |x| x != 0;
    i64 => u64, |x| x != 0;
    u64 => u64, |x| x != 0;
    f16 => u16, |x| x.to_bits() & 0x7fff != 0;
    f32 => u32, |x| x != 0.0;
    f64 => u64, |x| x != 0.0;
}

rnp_math::extended_only! {
    zero! { rnp_math::LongDouble => u64, |x| x != <rnp_math::LongDouble as rnp_math::Float>::ZERO; }
}

impl<T: Zero> Zero for Complex<T> {
    type Counter = T::Counter;
    const LIMIT: usize = T::LIMIT;
    #[inline(always)]
    fn is_nonzero(self) -> bool {
        self.re.is_nonzero() | self.im.is_nonzero()
    }
}

unsafe fn count_numbers<T: Zero, const SWAP: bool>(
    data: *const u8,
    stride: isize,
    n: usize,
) -> usize {
    let size = size_of::<T>();
    let mut total = 0;
    if stride != size as isize {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` readable elements.
            total += unsafe { load::<T, SWAP>(data.offset(i * stride)) }.is_nonzero() as usize;
        }
        return total;
    }
    let mut start = 0;
    while start < n {
        let end = n.min(start.saturating_add(T::LIMIT));
        let mut count = T::Counter::from(false);
        for i in start..end {
            // SAFETY: as above.
            count += unsafe { load::<T, SWAP>(data.add(i * size)) }
                .is_nonzero()
                .into();
        }
        total += count.into() as usize;
        start = end;
    }
    total
}

fn number_rule<T: Zero>(swapped: bool) -> Rule {
    Rule::Number(if swapped {
        count_numbers::<T, true>
    } else {
        count_numbers::<T, false>
    })
}

impl Rule {
    fn new(dtype: &DType) -> Result<Rule> {
        Ok(match dtype.num() {
            TypeNum::Object => Rule::Object(object::vtable()?),
            TypeNum::VString => Rule::VString(
                dtype
                    .vstring_info()
                    .expect("StringDType has parameters")
                    .clone(),
            ),
            TypeNum::String | TypeNum::Unicode => Rule::Bytes(dtype.itemsize()),
            TypeNum::Void => match dtype.fields() {
                Some(fields) => {
                    let rule = |f: &Field| Ok((f.offset, Rule::new(&f.dtype)?));
                    Rule::Struct(fields.iter().map(rule).collect::<Result<_>>()?)
                }
                None => Rule::Bytes(dtype.itemsize()),
            },
            TypeNum::User(user) => match user.nonzero() {
                Some(test) => Rule::User(test),
                None => Rule::Bytes(dtype.itemsize()),
            },
            // Bytes in the wrong order do not matter to integers.
            TypeNum::Datetime | TypeNum::Timedelta => number_rule::<i64>(false),
            num => match_numeric!(num, T => number_rule::<T>(dtype.is_swapped()), _ => {
                unreachable!("all other types are numeric")
            }),
        })
    }

    unsafe fn test(&self, item: *const u8) -> Result<bool> {
        // SAFETY: the element is valid, and so are its fields.
        unsafe {
            Ok(match self {
                Rule::Number(count) => count(item, 0, 1) != 0,
                Rule::Bytes(size) => std::slice::from_raw_parts(item, *size)
                    .iter()
                    .any(|&b| b != 0),
                Rule::Object(vtable) => {
                    let object = item.cast::<ObjPtr>().read_unaligned();
                    if object.is_null() {
                        return Ok(false);
                    }
                    // The test may run code that removes the object from its array.
                    (vtable.incref)(object);
                    let result = (vtable.is_true)(object);
                    (vtable.decref)(object);
                    return result;
                }
                Rule::VString(info) => vstring::is_nonzero(info, item),
                Rule::User(test) => test.call(item),
                Rule::Struct(fields) => {
                    for (offset, rule) in fields {
                        if rule.test(item.add(*offset))? {
                            return Ok(true);
                        }
                    }
                    false
                }
            })
        }
    }
}

impl NonzeroTest {
    /// Finds the test for a dtype. Fails for `object` without a host.
    pub fn new(dtype: &DType) -> Result<NonzeroTest> {
        Ok(NonzeroTest(Rule::new(dtype)?))
    }

    /// Whether one element is true.
    ///
    /// # Safety
    /// `item` must point to a valid element of the dtype, which need not be
    /// aligned. Testing objects requires the host's interpreter lock.
    #[inline]
    pub unsafe fn test(&self, item: *const u8) -> Result<bool> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.test(item) }
    }

    /// The number of true ones among `n` elements that are `stride` bytes apart.
    ///
    /// # Safety
    /// As for [`test`](Self::test), for every element.
    pub unsafe fn count(&self, data: *const u8, stride: isize, n: usize) -> Result<usize> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if let Rule::Number(count) = self.0 {
                return Ok(count(data, stride, n));
            }
            let mut count = 0;
            for i in 0..n as isize {
                count += self.0.test(data.offset(i * stride))? as usize;
            }
            Ok(count)
        }
    }
}

/// `np.count_nonzero(array)`: the number of true elements
/// (`PyArray_CountNonzero`).
///
/// # Safety
/// The array must be readable.
pub unsafe fn count_nonzero(array: &RawArray) -> Result<usize> {
    let test = NonzeroTest::new(&array.dtype)?;
    let mut total = 0;
    let elements = StridedLoop::new(&array.shape, [(array.data, &array.strides)]);
    elements.for_each(|[p], [s], n| {
        // SAFETY: the loop stays within the array.
        total += unsafe { test.count(p, s, n)? };
        Ok(())
    })?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::ByteOrderChange;
    use crate::math::c64;
    use crate::vstring::{Missing, VString};

    fn count(dtype: &DType, items: &[u8]) -> usize {
        let len = items.len() / dtype.itemsize();
        let array = RawArray::contiguous(
            items.as_ptr().cast_mut(),
            &[len as isize],
            dtype.clone(),
            false,
        );
        let test = NonzeroTest::new(dtype).unwrap();
        let single = items.chunks_exact(dtype.itemsize());
        let single = single
            .filter(|i| unsafe { test.test(i.as_ptr()) }.unwrap())
            .count();
        let total = unsafe { count_nonzero(&array) }.unwrap();
        assert_eq!(total, single);
        total
    }

    fn check<T: crate::Element>(values: &[T], expected: usize) {
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values))
        };
        let dtype = DType::of::<T>();
        assert_eq!(count(&dtype, bytes), expected, "{dtype:?}");
        let mut bytes = [&[0], bytes].concat();
        let unit = if T::TYPE.is_complex() {
            size_of::<T>() / 2
        } else {
            size_of::<T>()
        };
        crate::transfer::swap_bytes(&mut bytes[1..], unit);
        let swapped = dtype.new_byteorder(ByteOrderChange::Swap);
        assert_eq!(count(&swapped, &bytes[1..]), expected, "{swapped:?}");
    }

    #[test]
    fn numbers() {
        let floats = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::NAN,
            f64::MIN_POSITIVE,
            f64::INFINITY,
        ];
        check(&floats, 5);
        check(&floats.map(|x| x as f32), 4);
        check(&floats.map(f16::from_f64), 4);
        let complex = [(0.0, -0.0), (0.0, 1.0), (-1.0, 0.0), (f32::NAN, 0.0)];
        check(&complex.map(|(re, im)| c64 { re, im }), 3);
        check(&[0i32, 1, -1, i32::MIN, 0], 3);
        check(&[0u16, 1, 256, 0x8000, 0], 3);
        assert_eq!(count(&DType::boolean(), &[0, 1, 2, 255, 0]), 3);
        for num in [TypeNum::Datetime, TypeNum::Timedelta] {
            let items = [0i64, i64::MIN, 5].map(i64::to_ne_bytes).concat();
            assert_eq!(count(&num.into(), &items), 2);
        }
    }

    #[test]
    fn long_runs_do_not_overflow_the_counters() {
        check(&vec![7u8; 100_000], 100_000);
        check(&vec![1u16; 200_000], 200_000);
        check(&vec![f16::from_f64(0.5); 70_000], 70_000);
    }

    #[test]
    fn strides_and_empty_arrays() {
        let values: Vec<i32> = (0..24).map(|i| i % 3).collect();
        let data = values.as_ptr() as *mut u8;
        let count = |shape: &[isize], strides: &[isize], offset: usize| {
            let array = RawArray::new(
                data.wrapping_add(offset),
                shape,
                strides,
                DType::of::<i32>(),
                false,
            );
            unsafe { count_nonzero(&array) }.unwrap()
        };
        assert_eq!(count(&[24], &[4], 0), 16);
        assert_eq!(count(&[8], &[12], 0), 0);
        assert_eq!(count(&[3, 4], &[-32, 8], 64), 8);
        assert_eq!(count(&[], &[], 4), 1);
        assert_eq!(count(&[5, 3], &[0, 4], 0), 10);
        assert_eq!(count(&[4, 0], &[4, 4], 0), 0);
    }

    #[test]
    fn strings_and_structs() {
        assert_eq!(count(&DType::bytes(3), b"\0\0\0a\0\0\0\0a"), 2);
        assert_eq!(count(&DType::unicode(1), b"\0\0\0\0\0\0\x01\0"), 1);
        assert_eq!(count(&DType::void(2), b"\0\0\0 "), 1);
        // The negative zero is false as a field, but not as part of a sub-array.
        let zeros = [0f32, -0.0].map(f32::to_ne_bytes).concat();
        let field = DType::structured([("x", DType::of::<f32>())], true).unwrap();
        assert_eq!(count(&field, &zeros), 0);
        let block = DType::subarray(DType::of::<f32>(), &[1]).unwrap();
        assert_eq!(count(&block, &zeros), 1);
        let nested = DType::structured([("a", DType::of::<u8>()), ("b", field)], true).unwrap();
        // Padding does not count.
        assert_eq!(count(&nested, b"\0\x01\x01\x01\0\0\0\0"), 0);
        assert_eq!(count(&nested, b"\0\x01\x01\x01\0\0\0\x01"), 1);

        let strings = [VString::EMPTY, VString::new("x").unwrap(), VString::MISSING];
        let bytes = unsafe { std::slice::from_raw_parts(strings.as_ptr().cast(), 48) };
        assert_eq!(count(&DType::vstring(VStringInfo::default()), bytes), 1);
        let missing = Missing::Str {
            value: "na".into(),
            object: None,
        };
        assert_eq!(
            count(&DType::vstring(VStringInfo::new(missing, true, "")), bytes),
            1
        );
    }
}
