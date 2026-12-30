//! The order of two elements of any dtype.
//!
//! Ported from the `@TYPE@_compare` functions of `multiarray/arraytypes.c.src`
//! and from `_compare` in `multiarray/stringdtype/dtype.c`.

use super::item::{Swap, load};
use crate::dtype::user::{self, UserType};
use crate::dtype::{DType, Field, TypeNum};
use crate::error::{Error, Result};
use crate::match_numeric;
use crate::object::{self, Compare, ObjPtr, ObjectVTable};
use crate::sort_kernels::strings::{self, Chars};
use crate::sort_kernels::{Datetime64, SortKey};
use crate::vstring::{self, VStringInfo};
use smallvec::{SmallVec, smallvec};
use std::cmp::Ordering;

/// Compares elements of one dtype (`PyArray_ArrFuncs.compare`).
///
/// This is the total order that sorting structured, object and string arrays is
/// based on: NaN and NaT are larger than everything else, strings compare
/// lexicographically, and structured elements field by field. For most numbers it
/// agrees with [`SortKey::less`], which is much faster. The exception is `float16`,
/// whose NaN is *smaller* than everything else here.
pub struct Comparator(pub(super) Rule);

/// What a comparison has to look at.
pub(super) enum Rule {
    /// Numbers and dates.
    Fixed(unsafe fn(*const u8, *const u8) -> Ordering),
    /// Strings of this many bytes.
    Text(usize, Chars),
    Object {
        vtable: &'static ObjectVTable,
        shared: bool,
    },
    VString(VStringInfo),
    /// Byte offsets and types of the fields.
    Struct(Box<[(usize, Rule)]>),
    User(UserRule),
    /// A field whose dtype has no order. Structs with it cannot be compared unless a field
    /// before it decides.
    Missing(DType),
}

/// Calls the function of a user-defined class, which only takes aligned elements in native
/// byte order.
pub(super) struct UserRule {
    compare: user::Comparison,
    swap: Option<user::Swap>,
    itemsize: usize,
    alignment: usize,
}

impl UserRule {
    fn new(dtype: &DType, user: UserType) -> Option<UserRule> {
        Some(UserRule {
            compare: user.compare()?,
            swap: user.swap().filter(|_| dtype.is_swapped()),
            itemsize: dtype.itemsize(),
            alignment: dtype.alignment(),
        })
    }

    /// # Safety
    /// As for [`Comparator::compare`].
    unsafe fn order(&self, a: *const u8, b: *const u8) -> Ordering {
        let is_usable =
            |item: *const u8| self.swap.is_none() && item.addr().is_multiple_of(self.alignment);
        let copy = |item: *const u8| {
            let mut copy: SmallVec<[u128; 4]> =
                smallvec![0; self.itemsize.div_ceil(size_of::<u128>())];
            let start = copy.as_mut_ptr().cast::<u8>();
            // SAFETY: the element is valid, and the copy has room for it.
            unsafe {
                start.copy_from_nonoverlapping(item, self.itemsize);
                if let Some(swap) = self.swap {
                    swap.call(start);
                }
            }
            copy
        };
        // SAFETY: the class vouches for its function, which gets valid elements.
        unsafe {
            if is_usable(a) && is_usable(b) {
                return self.compare.call(a, b);
            }
            self.compare
                .call(copy(a).as_ptr().cast(), copy(b).as_ptr().cast())
        }
    }
}

/// How to read the elements of a dtype as fixed-width strings, if they compare like
/// that. Elements of type `void` do unless they have fields.
pub(super) fn chars(dtype: &DType) -> Option<Chars> {
    match dtype.num() {
        TypeNum::String => Some(Chars::Bytes),
        TypeNum::Void if dtype.fields().is_none() => Some(Chars::Bytes),
        TypeNum::Unicode if dtype.is_swapped() => Some(Chars::Ucs4Swapped),
        TypeNum::Unicode => Some(Chars::Ucs4),
        _ => None,
    }
}

unsafe fn compare_bools(a: *const u8, b: *const u8) -> Ordering {
    // SAFETY: `Comparator::order` passes valid elements.
    unsafe { (*a != 0).cmp(&(*b != 0)) }
}

unsafe fn compare_numbers<T: SortKey + Swap, const SWAP: bool>(
    a: *const u8,
    b: *const u8,
) -> Ordering {
    // SAFETY: `Comparator::order` passes valid elements.
    unsafe { load::<T, SWAP>(a).compare(&load::<T, SWAP>(b)) }
}

fn number_rule<T: SortKey + Swap>(swapped: bool) -> Rule {
    Rule::Fixed(if swapped {
        compare_numbers::<T, true>
    } else {
        compare_numbers::<T, false>
    })
}

impl Rule {
    fn new(dtype: &DType, shared: bool) -> Result<Rule> {
        if let Some(chars) = chars(dtype) {
            return Ok(Rule::Text(dtype.itemsize(), chars));
        }
        if let Some(info) = dtype.vstring_info() {
            return Ok(Rule::VString(info.for_comparison()));
        }
        if let Some(rule) = dtype.user().and_then(|user| UserRule::new(dtype, user)) {
            return Ok(Rule::User(rule));
        }
        if let Some(fields) = dtype.fields() {
            let rule = |f: &Field| {
                let is_missing = f.dtype.user().is_some_and(UserType::is_unordered);
                Ok((
                    f.offset,
                    match is_missing {
                        true => Rule::Missing(f.dtype.clone()),
                        false => Rule::new(&f.dtype, shared)?,
                    },
                ))
            };
            let rules = fields.iter().map(rule).collect::<Result<_>>()?;
            return Ok(Rule::Struct(rules));
        }
        let swapped = dtype.is_swapped();
        Ok(match dtype.num() {
            TypeNum::Bool => Rule::Fixed(compare_bools),
            TypeNum::Datetime | TypeNum::Timedelta => number_rule::<Datetime64>(swapped),
            TypeNum::Object => Rule::Object {
                vtable: object::vtable()?,
                shared,
            },
            num => match_numeric!(num, T => number_rule::<T>(swapped), _ => {
                return Err(Error::type_("type does not have compare function"));
            }),
        })
    }

    /// Compares two elements like the C function would with `error` as the pending
    /// Python exception: a comparison that fails stores its error and returns
    /// `Equal`, and objects are not compared any more once there is an error.
    ///
    /// # Safety
    /// As for [`Comparator::compare`].
    pub(super) unsafe fn order(
        &self,
        a: *const u8,
        b: *const u8,
        error: &mut Option<Error>,
    ) -> Ordering {
        // SAFETY: both elements are valid, and so are their fields.
        unsafe {
            match self {
                Rule::Fixed(compare) => compare(a, b),
                Rule::Text(size, chars) => strings::compare(a, b, *size, *chars),
                Rule::Object { vtable, shared } => {
                    let (a, b) = (
                        a.cast::<ObjPtr>().read_unaligned(),
                        b.cast::<ObjPtr>().read_unaligned(),
                    );
                    compare_objects(vtable, a, b, *shared, error)
                }
                Rule::VString(info) => vstring::compare(info, a, b).unwrap_or_else(|e| {
                    error.get_or_insert(e);
                    Ordering::Equal
                }),
                Rule::User(rule) => rule.order(a, b),
                Rule::Missing(dtype) => {
                    error.get_or_insert_with(|| {
                        Error::type_(format!("dtype {dtype} does not support comparison"))
                    });
                    Ordering::Equal
                }
                Rule::Struct(fields) => {
                    for (offset, rule) in fields {
                        let order = rule.order(a.add(*offset), b.add(*offset), error);
                        if order.is_ne() {
                            return order;
                        }
                    }
                    Ordering::Equal
                }
            }
        }
    }
}

impl Comparator {
    /// Finds the comparison for a dtype. Fails for `object` without a host.
    pub fn new(dtype: &DType) -> Result<Comparator> {
        Ok(Comparator(Rule::new(dtype, true)?))
    }

    /// A comparator that saves the effort of protecting objects from being
    /// destroyed during their own comparison. That can happen when the comparison
    /// runs code that writes to the array the objects are in, so elements must be
    /// copies which nobody else can reach.
    pub(super) fn for_private_copies(dtype: &DType) -> Result<Comparator> {
        Ok(Comparator(Rule::new(dtype, false)?))
    }

    /// The order of two elements.
    ///
    /// # Safety
    /// `a` and `b` must point to valid elements of the dtype. They need not be
    /// aligned. Comparing objects requires the host's interpreter lock.
    #[inline]
    pub unsafe fn compare(&self, a: *const u8, b: *const u8) -> Result<Ordering> {
        let mut error = None;
        // SAFETY: guaranteed by the caller.
        let order = unsafe { self.0.order(a, b, &mut error) };
        match error {
            None => Ok(order),
            Some(error) => Err(error),
        }
    }

    /// Compares two elements in the middle of an operation that has to go on after
    /// an error. The error is stored in `error`, and the elements count as equal.
    ///
    /// NumPy's sorts cannot be interrupted. When a comparison raises an exception
    /// they carry on until the array has some order, and only then fail. Sharing
    /// one `error` between all comparisons of an operation leaves elements in the
    /// same places as NumPy does.
    ///
    /// # Safety
    /// As for [`compare`](Self::compare).
    #[inline]
    pub unsafe fn order(&self, a: *const u8, b: *const u8, error: &mut Option<Error>) -> Ordering {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.order(a, b, error) }
    }
}

unsafe fn compare_objects(
    vtable: &ObjectVTable,
    a: ObjPtr,
    b: ObjPtr,
    shared: bool,
    error: &mut Option<Error>,
) -> Ordering {
    if error.is_some() {
        return Ordering::Equal;
    }
    if a.is_null() || b.is_null() {
        return Ordering::Greater;
    }
    // SAFETY: the objects are alive now, and if they are shared, these references
    // keep them alive until the comparisons are done.
    unsafe {
        if shared {
            (vtable.incref)(a);
            (vtable.incref)(b);
        }
        let mut holds = |op| match (vtable.compare_bool)(op, a, b) {
            Ok(holds) => Some(holds),
            Err(e) => {
                *error = Some(e);
                None
            }
        };
        let order = match holds(Compare::Lt) {
            None => Ordering::Equal,
            Some(true) => Ordering::Less,
            Some(false) if holds(Compare::Gt) == Some(true) => Ordering::Greater,
            Some(false) => Ordering::Equal,
        };
        if shared {
            (vtable.decref)(a);
            (vtable.decref)(b);
        }
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{ByteOrderChange, TitleKey};
    use crate::math::{c128, f16};
    use crate::vstring::{Missing, VString};
    use std::sync::Arc;

    /// The order of every pair of elements: one row of `<`, `=` and `>` for each
    /// first operand.
    fn matrix(dtype: &DType, items: &[u8]) -> String {
        let cmp = Comparator::new(dtype).unwrap();
        let rows = items.chunks_exact(dtype.itemsize()).map(|a| {
            let row = items.chunks_exact(dtype.itemsize()).map(|b| {
                match unsafe { cmp.compare(a.as_ptr(), b.as_ptr()) }.unwrap() {
                    Ordering::Less => '<',
                    Ordering::Equal => '=',
                    Ordering::Greater => '>',
                }
            });
            row.collect::<String>()
        });
        rows.collect::<Vec<_>>().join("/")
    }

    /// Checks numbers in both byte orders. The odd offset makes them unaligned.
    fn check<T: crate::Element>(values: &[T], dtype: &DType, expected: &str) {
        let size = size_of_val(values);
        let mut bytes = vec![0; size + 1];
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr().cast(), bytes.as_mut_ptr().add(1), size);
        }
        assert_eq!(matrix(dtype, &bytes[1..]), expected, "{dtype:?}");
        let swapped = dtype.new_byteorder(ByteOrderChange::Swap);
        let unit = if dtype.num().is_complex() {
            size_of::<T>() / 2
        } else {
            size_of::<T>()
        };
        crate::transfer::swap_bytes(&mut bytes[1..], unit);
        assert_eq!(matrix(&swapped, &bytes[1..]), expected, "{swapped:?}");
    }

    // The expected orders are those of stable argsorts of two-element arrays of
    // structs with one field.
    #[test]
    fn numbers() {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let floats = [-inf, -1.0, -0.0, 0.0, 2.5, inf, nan, -nan];
        let expected = "=<<<<<<</>=<<<<<</>>==<<<</>>==<<<</>>>>=<<</>>>>>=<</>>>>>>==/>>>>>>==";
        check(&floats, &DType::of::<f64>(), expected);
        check(
            &floats.map(<rnp_math::LongDouble as rnp_math::Float>::from_f64),
            &TypeNum::LongDouble.into(),
            expected,
        );
        check(&floats.map(|x| x as f32), &DType::of::<f32>(), expected);
        // NaN comes first among halves, unlike in a sort of a plain array.
        check(
            &floats.map(f16::from_f64),
            &DType::of::<f16>(),
            "=<<<<<>>/>=<<<<>>/>>==<<>>/>>==<<>>/>>>>=<>>/>>>>>=>>/<<<<<<==/<<<<<<==",
        );
        let complex = [
            (0.0, 1.0),
            (0.0, -1.0),
            (1.0, -5.0),
            (0.0, nan),
            (1.0, nan),
            (nan, 0.0),
            (nan, 1.0),
            (nan, nan),
            (-0.0, 1.0),
        ];
        let expected = "=><<<<<<=/<=<<<<<<</>>=<<<<<>/>>>=<<<<>/>>>>=<<<>/>>>>>=<<>/>>>>>>=<>/>>>>>>>=>/=><<<<<<=";
        check(
            &complex.map(|(re, im)| c128 { re, im }),
            &DType::of::<c128>(),
            expected,
        );
        check(
            &[i16::MIN, -1, 0, 1, i16::MAX],
            &DType::of::<i16>(),
            "=<<<</>=<<</>>=<</>>>=</>>>>=",
        );
        check(
            &[0u16, 1, 255, 256, u16::MAX],
            &DType::of::<u16>(),
            "=<<<</>=<<</>>=<</>>>=</>>>>=",
        );
        for num in [TypeNum::Datetime, TypeNum::Timedelta] {
            check(&[-5i64, 0, 7, i64::MIN], &num.into(), "=<<</>=<</>>=</>>>=");
        }
        // Every byte other than 0 is true.
        assert_eq!(
            matrix(&DType::boolean(), &[0, 1, 2, 255]),
            "=<<</>===/>===/>==="
        );
    }

    #[test]
    fn fixed_width_strings() {
        let bytes = b"\0\0\0a\0\0ab\0a\0b\xff\0\0b\0\0";
        assert_eq!(
            matrix(&DType::bytes(3), bytes),
            "=<<<<</>=<<<</>>=><</>><=<</>>>>=>/>>>><="
        );
        assert_eq!(
            matrix(&DType::void(2), b"\0\0\0\x01\x01\0\xff\xff"),
            "=<<</>=<</>>=</>>>="
        );
        let text = [
            "\0\0\0",
            "a\0\0",
            "ab\0",
            "a\0b",
            "\u{ff}\0\0",
            "\u{10000}\0\0",
        ];
        let units: Vec<u32> = text.iter().flat_map(|s| s.chars()).map(u32::from).collect();
        check(
            &units,
            &DType::unicode(3),
            "=<<<<</>=<<<</>>=><</>><=<</>>>>=</>>>>>=",
        );
        // Elements without bytes are all equal.
        for dtype in [DType::bytes(0), DType::unicode(0), DType::void(0)] {
            let cmp = Comparator::new(&dtype).unwrap();
            let order = unsafe { cmp.compare([1].as_ptr(), [2].as_ptr()) };
            assert_eq!(order.unwrap(), Ordering::Equal);
        }
    }

    #[test]
    fn structs_compare_field_by_field() {
        // Big-endian numbers in a sub-array compare as bytes, in a field as numbers.
        let swapped = DType::of::<i16>().new_byteorder(ByteOrderChange::Swap);
        let pair = |a: i16, b: i16| [a.to_ne_bytes(), b.to_ne_bytes()].concat();
        let items = [pair(0, 1), pair(1, 0), pair(256, 0), pair(-1, 0)].concat();
        let native = DType::subarray(DType::of::<i16>(), &[2]).unwrap();
        assert_eq!(matrix(&native, &items), "=<<</>=></><=</>>>=");
        let i16s = || DType::of::<i16>();
        let native = DType::structured([("a", i16s()), ("b", i16s())], false).unwrap();
        assert_eq!(matrix(&native, &items), "=<<>/>=<>/>>=>/<<<=");

        // Names decide the order of the fields, not offsets.
        let field = |name: &str, offset| Field {
            name: name.into(),
            dtype: swapped.clone(),
            offset,
            title: None,
            title_key: TitleKey::None,
        };
        let reversed = DType::structured_at(vec![field("b", 2), field("a", 0)], 4, 1, false);
        let items = [(1i16, -2i16), (0, -2), (-300, 1)];
        let items: Vec<u8> = items
            .iter()
            .flat_map(|(a, b)| pair(a.swap_bytes(), b.swap_bytes()))
            .collect();
        assert_eq!(matrix(&reversed, &items), "=></<=</>>=");
        let empty = DType::structured_at(vec![], 4, 1, false);
        assert_eq!(matrix(&empty, &items), "===/===/===");
    }

    #[test]
    fn variable_width_strings() {
        let order = |dtype: &DType, strings: &[Option<&str>]| {
            let make = |s: &Option<&str>| match s {
                Some(text) => VString::new(text).unwrap(),
                None => VString::MISSING,
            };
            let mut items: Vec<VString> = strings.iter().map(make).collect();
            let size = size_of_val(&items[..]);
            let data = items.as_mut_ptr().cast::<u8>();
            let result = matrix(dtype, unsafe { std::slice::from_raw_parts(data, size) });
            for i in 0..items.len() {
                unsafe { vstring::clear(data.add(i * vstring::ITEMSIZE)) };
            }
            result
        };
        let plain = DType::vstring(VStringInfo::default());
        let strings = ["", "a", "ab", "a much longer string than that", "z", "é"].map(Some);
        assert_eq!(
            order(&plain, &strings),
            "=<<<<</>=<<<</>>=><</>><=<</>>>>=</>>>>>="
        );
        // A string that stands for missing values is what they compare as, and
        // without one they are empty.
        let missing = Missing::Str {
            value: Arc::from("m"),
            object: None,
        };
        let filled = DType::vstring(VStringInfo::new(missing, true, "'m'"));
        let strings = [Some(""), Some("a"), None, Some("z")];
        assert_eq!(order(&filled, &strings), "=<<</>=<</>>=</>>>=");
        assert_eq!(order(&plain, &strings), "=<=</>=></=<=</>>>=");
    }
}
