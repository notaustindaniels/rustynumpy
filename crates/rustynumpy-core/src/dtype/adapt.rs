//! Finding the dtype instance for a requested class: `S` or `U` without a size,
//! `M8` without a unit.
//!
//! Ported from `PyArray_AdaptDescriptorToArray` and `find_descriptor_from_array`
//! in `multiarray/array_coercion.c`, and from `PyArray_ExtractDTypeAndDescriptor`
//! in `multiarray/descriptor.c`.

use super::{
    Casting, DType, DTypeClass, DatetimeMeta, DatetimeUnit, TypeNum, cast_to_class, promote_types,
};
use crate::dims::check_flat_ndim;
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::object::{ObjPtr, vtable};
use crate::raw::{RawArray, StridedLoop};
use crate::transfer::describe_error;
use crate::warn::{WarningKind, warn};
use rnp_datetime::cast::{Source, StringEncoding, find_string_array_datetime64_type};
use rnp_datetime::env::{Environment, LocalTime};
use rnp_datetime::error::{DatetimeError, DatetimeWarning, WarningClass};
use rnp_datetime::meta::DatetimeMetaData;

/// The class that a dtype stands for if it is not a concrete instance
/// (`descr_is_legacy_parametric_instance`): dtypes without a size and datetimes with
/// the generic unit.
pub fn requested_class(dtype: &DType) -> Option<TypeNum> {
    let is_generic = |meta: DatetimeMeta| meta.unit == DatetimeUnit::Generic;
    (dtype.looks_unsized() || dtype.datetime_meta().is_some_and(is_generic)).then(|| dtype.num())
}

/// The dtype that `array` gets when it is converted to `requested`, which may leave
/// open the size or the unit (`PyArray_AdaptDescriptorToArray`).
///
/// If the elements are objects, `discover` gives for each of them the instance of
/// the class that it would have as an array on its own; only the host can know.
///
/// # Safety
/// The array's memory must be readable, and hold valid references if its elements
/// are objects.
pub unsafe fn adapt_to_array(
    array: &RawArray,
    requested: &DType,
    discover: &mut dyn FnMut(ObjPtr) -> Result<DType>,
) -> Result<DType> {
    let Some(class) = requested_class(requested) else {
        return Ok(requested.clone());
    };
    let num = array.dtype.num();
    if num.is_object() {
        // SAFETY: guaranteed by the caller.
        return unsafe { adapt_to_objects(array, class, discover) };
    }
    if class == TypeNum::Datetime && num.is_string() {
        // SAFETY: guaranteed by the caller.
        let meta = unsafe { find_datetime_unit(array) }?;
        return Ok(DType::datetime64(meta));
    }
    cast_to_class(&array.dtype, class)
}

/// # Safety
/// See [`adapt_to_array`].
unsafe fn adapt_to_objects(
    array: &RawArray,
    class: TypeNum,
    discover: &mut dyn FnMut(ObjPtr) -> Result<DType>,
) -> Result<DType> {
    check_flat_ndim(array.ndim())?;
    let vtable = vtable()?;
    let mut common: Option<DType> = None;
    StridedLoop::new_c_order(&array.shape, [(array.data, &array.strides)]).for_each(
        |[ptr], [stride], n| {
            for i in 0..n {
                // SAFETY: the loop stays within the array.
                let mut object = unsafe {
                    ptr.offset(stride * i as isize)
                        .cast::<ObjPtr>()
                        .read_unaligned()
                };
                let none = object.is_null();
                if none {
                    // SAFETY: the caller may use the host, as it has objects.
                    object = unsafe { (vtable.none)() };
                }
                let dtype = discover(object);
                if none {
                    // SAFETY: gives up the reference from above.
                    unsafe { (vtable.decref)(object) };
                }
                let dtype = cast_to_class(&dtype?, class)?;
                common = Some(match &common {
                    Some(common) => promote_types(&dtype, common)?,
                    None => dtype,
                });
            }
            Ok(())
        },
    )?;
    Ok(common.unwrap_or_else(|| DTypeClass::Num(class).default_dtype()))
}

/// The unit in which all strings of an array can be expressed as datetimes
/// (`find_string_array_datetime64_type`).
///
/// # Safety
/// `array` must be a readable array of strings.
unsafe fn find_datetime_unit(array: &RawArray) -> Result<DatetimeMeta> {
    let mut meta = DatetimeMetaData::GENERIC;
    if array.size() == 0 {
        return Ok(meta.into());
    }
    // The iterator converts whole blocks to ASCII before any of their strings is read. That is
    // why characters which are not ASCII are found before text that is not a date.
    let strings = IterOperand {
        array: Some(array.clone()),
        flags: OpFlags::READONLY,
        dtype: Some(DType::builtin(TypeNum::String)),
    };
    let flags = IterFlags::EXTERNAL_LOOP | IterFlags::BUFFERED;
    let (order, casting) = (Order::Keep, Casting::Unsafe);
    // SAFETY: the caller vouches for the array, and the iterator lives only as long as this call.
    let mut iter =
        unsafe { NdIter::new(&[strings], flags, order, casting, IterOptions::default())? };
    let itemsize = iter.dtypes()[0].itemsize();
    let mut environment = UnitDiscovery { raised: None };
    loop {
        let source = Source {
            ptr: iter.data_ptrs()[0],
            stride: iter.inner_strides()[0],
            swapped: false,
        };
        // SAFETY: the iterator has that many strings there.
        let found = unsafe {
            find_string_array_datetime64_type(
                &meta,
                source,
                StringEncoding::Bytes,
                itemsize,
                iter.inner_size() as usize,
                &mut environment,
            )
        };
        meta = found.map_err(|error| {
            environment.raised.take().unwrap_or_else(|| {
                // SAFETY: the error is about one of the strings.
                unsafe { describe_error(error, source, itemsize) }
            })
        })?;
        if !iter.iternext()? {
            break;
        }
    }
    iter.close()?;
    Ok(meta.into())
}

/// The strings `now` and `today` have the same unit at any time, so the clock can
/// stand still.
struct UnitDiscovery {
    /// The exception that the host made of a warning.
    raised: Option<Error>,
}

impl Environment for UnitDiscovery {
    fn now(&mut self) -> i64 {
        0
    }

    fn local_time(&mut self, _seconds: i64) -> std::result::Result<LocalTime, DatetimeError> {
        Ok(LocalTime {
            year: 1970,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
        })
    }

    fn warn(&mut self, warning: DatetimeWarning) -> std::result::Result<(), DatetimeError> {
        let kind = match warning.category() {
            WarningClass::UserWarning => WarningKind::User,
            WarningClass::DeprecationWarning => WarningKind::Deprecation,
        };
        warn(kind, warning.message()).map_err(|error| {
            self.raised = Some(error);
            DatetimeError::Interrupted
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dt(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    /// `np.array(strings, "S..").astype(requested).dtype`
    fn adapt(strings: &[&str], requested: &str) -> Result<String> {
        let width = strings.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
        let mut data = vec![0u8; width * strings.len()];
        for (item, string) in data.chunks_exact_mut(width).zip(strings) {
            item[..string.len()].copy_from_slice(string.as_bytes());
        }
        let shape = [strings.len() as isize];
        let array = RawArray::contiguous(data.as_mut_ptr(), &shape, DType::bytes(width), true);
        // SAFETY: `data` is alive.
        let dtype = unsafe { adapt_to_array(&array, &dt(requested), &mut |_| unreachable!()) };
        dtype.map(|dtype| dtype.typestr())
    }

    #[test]
    fn classes() {
        for text in ["S", "U", "V", "M8", "m8", "M8[3generic]"] {
            assert_eq!(requested_class(&dt(text)), Some(dt(text).num()));
        }
        assert_eq!(requested_class(&dt("S1")), None);
        assert_eq!(requested_class(&dt("M8[s]")), None);
        assert_eq!(requested_class(&dt("O")), None);
    }

    #[test]
    fn units_of_strings() {
        assert_eq!(adapt(&["2020-01-01", "2021"], "M8").unwrap(), "<M8[D]");
        assert_eq!(adapt(&["2020-01-01T10", "NaT"], "M8").unwrap(), "<M8[h]");
        assert_eq!(adapt(&["now", "today"], "M8").unwrap(), "<M8[s]");
        assert_eq!(adapt(&[""], "M8").unwrap(), "<M8");
        assert_eq!(adapt(&[], "M8").unwrap(), "<M8");
        assert_eq!(adapt(&["abc"], "U").unwrap(), "<U3");
        assert_eq!(adapt(&["abc"], "m8").unwrap(), "<m8");
        assert_eq!(adapt(&["abc"], "S7").unwrap(), "|S7");
        assert_eq!(
            adapt(&["abc"], "M8").unwrap_err().message(),
            "Error parsing datetime string \"abc\" at position 0"
        );
    }

    #[test]
    fn invalid_characters_are_found_first() {
        // np.array(["2020", "a", "\xe9"]).astype("M8")
        let mut text = [['\0'; 4]; 3];
        for (item, string) in text.iter_mut().zip(["2020", "a", "\u{e9}"]) {
            item.iter_mut()
                .zip(string.chars())
                .for_each(|(to, c)| *to = c);
        }
        let unit = |text: &mut [[char; 4]; 3]| {
            let start = text.as_mut_ptr().cast();
            let array = RawArray::contiguous(start, &[3], DType::unicode(4), true);
            // SAFETY: `text` is alive.
            unsafe { adapt_to_array(&array, &dt("M8"), &mut |_| unreachable!()) }
        };
        let error = unit(&mut text).unwrap_err();
        assert_eq!(error.unicode_encode_details().unwrap().range, 0..1);
        text[2][0] = '7';
        assert_eq!(
            unit(&mut text).unwrap_err().message(),
            "Error parsing datetime string \"a\" at position 0"
        );
        text[1] = ['1', '9', '6', '9'];
        text[2] = ['N', 'a', 'T', '\0'];
        assert_eq!(unit(&mut text).unwrap(), dt("M8[Y]"));
    }

    #[test]
    fn characters_are_checked_in_blocks() {
        // np.array(["2020", "a", "2020", ...]).astype("M8")
        let mut text = vec!['7'; 9000];
        text[1] = 'a';
        for (position, is_found) in [(8191, true), (8192, false)] {
            let kept = std::mem::replace(&mut text[position], '\u{e9}');
            let array =
                RawArray::contiguous(text.as_mut_ptr().cast(), &[9000], DType::unicode(1), true);
            // SAFETY: `text` is alive.
            let result = unsafe { adapt_to_array(&array, &dt("M8"), &mut |_| unreachable!()) };
            let details = result.unwrap_err().unicode_encode_details().is_some();
            assert_eq!(details, is_found);
            text[position] = kept;
        }
    }
}
