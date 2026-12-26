//! Business days in arrays: `numpy.busday_offset`, `numpy.busday_count` and
//! `numpy.is_busday` (`datetime_busday.c`).
//!
//! Which days are business days is up to a [`BusdayCalendar`], which also is what
//! `numpy.busdaycalendar` consists of. The names of roll modes and the days in strings
//! are read with [`Roll::from_bytes`] and [`weekmask_from_bytes`].
//!
//! [`weekmask_from_bytes`]: crate::datetime::busday::weekmask_from_bytes

use crate::alloc::Allocated;
use crate::datetime::busday::{BusdayCalendar, Roll};
use crate::datetime::error::{DatetimeError, Result as DatetimeResult};
use crate::dtype::{DType, DatetimeMeta, DatetimeUnit, TypeNum, can_cast_types};
use crate::error::Result;
use crate::flags::{Casting, Order};
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::raw::RawArray;
use crate::select::lanes::no_memory;
use crate::transfer;

/// `datetime64[D]`, the type of all dates here.
fn dates() -> DType {
    DType::datetime64(DatetimeMeta::new(DatetimeUnit::Day, 1))
}

/// `numpy.busday_offset(dates, offsets, roll, busdaycal=calendar, out=out)`: moves
/// dates to a business day according to `roll`, and then by a number of business days.
///
/// The arguments can be of any type that casts safely to `datetime64[D]` and `int64`.
/// Returns the result if there is no `out`.
///
/// # Safety
/// The elements of `dates` and `offsets` must be valid for reading, those of `out` for
/// writing.
pub unsafe fn busday_offset(
    dates: &RawArray,
    offsets: &RawArray,
    roll: Roll,
    calendar: &BusdayCalendar,
    out: Option<&RawArray>,
) -> Result<Option<Allocated>> {
    let dtypes = [self::dates(), DType::of::<i64>(), self::dates()];
    // SAFETY: the arrays are valid. The iterator presents aligned elements of the given
    // types, which are the ones the loop needs.
    unsafe {
        run(
            calendar,
            [Some(dates), Some(offsets), out],
            dtypes,
            |data, strides, n| calendar.offset_strided(roll, data, strides, n),
        )
    }
}

/// `numpy.busday_count(begins, ends, busdaycal=calendar, out=out)`: counts the business
/// days from `begins` to just before `ends`, negative if they are in the wrong order.
///
/// The arguments can be of any type that casts safely to `datetime64[D]`, and `out` of
/// any to which `int64` casts safely. Returns the result if there is no `out`.
///
/// # Safety
/// The elements of `begins` and `ends` must be valid for reading, those of `out` for
/// writing.
pub unsafe fn busday_count(
    begins: &RawArray,
    ends: &RawArray,
    calendar: &BusdayCalendar,
    out: Option<&RawArray>,
) -> Result<Option<Allocated>> {
    let dtypes = [dates(), dates(), DType::of::<i64>()];
    // SAFETY: see `busday_offset`.
    unsafe {
        run(
            calendar,
            [Some(begins), Some(ends), out],
            dtypes,
            |data, strides, n| calendar.count_strided(data, strides, n),
        )
    }
}

/// `numpy.is_busday(dates, busdaycal=calendar, out=out)`: which dates are business days.
/// NaT is not.
///
/// The dates can be of any type that casts safely to `datetime64[D]`, and `out` of any
/// to which `bool` casts safely. Returns the result if there is no `out`.
///
/// # Safety
/// The elements of `dates` must be valid for reading, those of `out` for writing.
pub unsafe fn is_busday(
    dates: &RawArray,
    calendar: &BusdayCalendar,
    out: Option<&RawArray>,
) -> Result<Option<Allocated>> {
    let dtypes = [self::dates(), DType::builtin(TypeNum::Bool)];
    // SAFETY: see `busday_offset`.
    unsafe {
        run(calendar, [Some(dates), out], dtypes, |data, strides, n| {
            calendar.is_busday_strided(data, strides, n)
        })
    }
}

/// What the three functions have in common: calls `inner(pointers, strides, count)`
/// with aligned elements of the given types until the arrays are done. The last array is
/// the output.
///
/// # Safety
/// The elements of the arrays must be valid for reading and, for the last one, writing.
unsafe fn run<const N: usize>(
    calendar: &BusdayCalendar,
    arrays: [Option<&RawArray>; N],
    dtypes: [DType; N],
    mut inner: impl FnMut([*mut u8; N], [isize; N], usize) -> DatetimeResult<()>,
) -> Result<Option<Allocated>> {
    calendar.check()?;

    let output = N - 1;
    // Most calls are about one date or a list of them. These do without an iterator.
    if let Some(shape) = plain_shape(&arrays, &dtypes) {
        let result = Allocated::uninit(shape, dtypes[output].clone(), Order::C)?;
        let array = |i: usize| arrays[i].unwrap_or(result.raw());
        let data = std::array::from_fn(|i| array(i).data);
        let strides = std::array::from_fn(|i| array(i).strides.first().copied().unwrap_or(0));
        inner(data, strides, shape.first().map_or(1, |&n| n as usize))?;
        return Ok(Some(result));
    }

    let mut operands = Vec::with_capacity(N);
    for (i, (array, dtype)) in arrays.into_iter().zip(dtypes).enumerate() {
        operands.push(IterOperand {
            array: array.cloned(),
            flags: OpFlags::ALIGNED
                | if i == output {
                    OpFlags::WRITEONLY | OpFlags::ALLOCATE
                } else {
                    OpFlags::READONLY
                },
            dtype: Some(dtype),
        });
    }
    let flags = IterFlags::EXTERNAL_LOOP | IterFlags::BUFFERED | IterFlags::ZEROSIZE_OK;
    // SAFETY: guaranteed by the caller.
    let mut iter = unsafe {
        NdIter::new(
            &operands,
            flags,
            Order::Keep,
            Casting::Safe,
            IterOptions::default(),
        )?
    };
    if iter.iter_size() > 0 {
        loop {
            let data = std::array::from_fn(|i| iter.data_ptrs()[i]);
            let strides = std::array::from_fn(|i| iter.inner_strides()[i]);
            inner(data, strides, iter.inner_size() as usize)?;
            if !iter.iternext()? {
                break;
            }
        }
    }
    let result = iter.take_allocated(output);
    iter.close()?;
    Ok(result)
}

/// The shape of the result if it is a new array, and if the inputs can be used as they are:
/// single elements or lists of the same length, aligned and of the right types. Empty
/// lists are left to the iterator, which gives the result a stride of 0.
fn plain_shape<'a>(arrays: &[Option<&'a RawArray>], dtypes: &[DType]) -> Option<&'a [isize]> {
    let (None, inputs) = arrays.split_last()? else {
        return None;
    };
    let mut shape: &[isize] = &[];
    for (array, dtype) in inputs.iter().flatten().zip(dtypes) {
        if array.dtype != *dtype || !array.is_aligned() {
            return None;
        }
        match &*array.shape {
            [] => {}
            &[n] if n > 0 && (shape.is_empty() || *shape == *array.shape) => shape = &array.shape,
            _ => return None,
        }
    }
    Some(shape)
}

/// The `holidays` argument (`PyArray_HolidaysConverter`): a one-dimensional array of any
/// type that casts safely to `datetime64[D]`.
///
/// # Safety
/// The elements must be valid for reading.
pub unsafe fn holidays(array: &RawArray) -> Result<Vec<i64>> {
    if !can_cast_types(&array.dtype, &dates(), Casting::Safe) {
        return Err(DatetimeError::HolidaysUnsafe.into());
    }
    if array.ndim() != 1 {
        return Err(DatetimeError::HolidaysDimension.into());
    }
    let mut holidays = Vec::new();
    holidays
        .try_reserve_exact(array.size())
        .map_err(|_| no_memory())?;
    holidays.resize(array.size(), 0);
    let out = RawArray::contiguous(holidays.as_mut_ptr().cast(), &array.shape, dates(), true);
    // SAFETY: the input is valid, and `out` describes the vector.
    unsafe { transfer::assign_array(&out, array, None, Casting::Unsafe)? };
    Ok(holidays)
}

#[cfg(test)]
mod tests {
    //! All expected values are NumPy's.

    use super::*;
    use crate::datetime::busday::DEFAULT_WEEKMASK;

    /// An array of 64 bit integers seen as `dtype`.
    fn view(values: &[i64], shape: &[isize], dtype: &str) -> RawArray {
        let dtype = DType::parse(dtype).unwrap();
        RawArray::contiguous(values.as_ptr() as *mut u8, shape, dtype, false)
    }

    /// The elements of a new array of 64 bit integers, in the order of memory.
    fn ticks(array: &RawArray) -> Vec<i64> {
        // SAFETY: only used for such arrays.
        unsafe { std::slice::from_raw_parts(array.data.cast(), array.size()) }.to_vec()
    }

    /// 2020-02-28, a Friday, and the day after.
    const DATES: [i64; 2] = [18_320, 18_321];

    fn calendar(holidays: &[i64]) -> BusdayCalendar {
        BusdayCalendar::from_parts(DEFAULT_WEEKMASK, holidays.to_vec())
    }

    /// The dtype, shape and strides of a result.
    fn describe(array: Option<Allocated>) -> (String, Vec<isize>, Vec<isize>) {
        let array = array.unwrap();
        (
            array.dtype.typestr(),
            array.shape.to_vec(),
            array.strides.to_vec(),
        )
    }

    #[test]
    fn broadcasting_and_allocation() {
        let dates = view(&DATES, &[2, 1], "M8[D]");
        let offsets = view(&[0, 1, -1], &[3], "i8");
        // SAFETY: valid arrays.
        unsafe {
            let moved = busday_offset(
                &dates,
                &offsets,
                Roll::Following,
                &calendar(&[18_323]),
                None,
            )
            .unwrap();
            assert_eq!(
                ticks(moved.as_ref().unwrap()),
                [18320, 18324, 18319, 18324, 18325, 18320]
            );
            assert_eq!(describe(moved), ("<M8[D]".into(), vec![2, 3], vec![24, 8]));

            let ends = [18_321, 18_330, 18_322, 18_331];
            let saturdays = [false, false, false, false, false, true, false];
            let count = busday_count(
                &view(&DATES[..1], &[], "M8[D]"),
                &view(&ends, &[2, 2], "M8[D]"),
                &BusdayCalendar::from_parts(saturdays, vec![]),
                None,
            )
            .unwrap();
            assert_eq!(ticks(count.as_ref().unwrap()), [0, 2, 1, 2]);
            assert_eq!(describe(count), ("<i8".into(), vec![2, 2], vec![16, 8]));

            let open = is_busday(&dates, &calendar(&[]), None).unwrap();
            let data = open.as_ref().unwrap().data;
            assert_eq!((*data, *data.add(1)), (1, 0));
            assert_eq!(describe(open), ("|b1".into(), vec![2, 1], vec![1, 1]));
        }
    }

    #[test]
    fn single_dates_and_lists() {
        let calendar = calendar(&[]);
        let date = view(&[18_321], &[], "M8[D]");
        let days = [18_318, 18_319, 18_320, 18_321];
        let mut dates = view(&days, &[4], "M8[D]");
        // The last one first
        dates.data = dates.data.wrapping_add(24);
        dates.strides[0] = -8;
        // SAFETY: valid arrays.
        unsafe {
            let count = busday_count(&date, &dates, &calendar, None).unwrap();
            assert_eq!(ticks(count.as_ref().unwrap()), [0, 0, -1, -2]);
            assert_eq!(describe(count), ("<i8".into(), vec![4], vec![8]));

            let offset = view(&[-1], &[], "i8");
            let moved = busday_offset(&date, &offset, Roll::Following, &calendar, None).unwrap();
            assert_eq!(ticks(moved.as_ref().unwrap()), [18_320]);
            assert_eq!(describe(moved), ("<M8[D]".into(), vec![], vec![]));

            // Reversed, this starts with the Saturday.
            let mut invalid = view(&[i64::MIN, 18_321], &[2], "M8[D]");
            let zero = view(&[0], &[], "i8");
            let error = |dates: &RawArray| {
                busday_offset(dates, &zero, Roll::Raise, &calendar, None)
                    .unwrap_err()
                    .message()
                    .to_owned()
            };
            assert_eq!(error(&invalid), "NaT input in busday_offset");
            invalid.data = invalid.data.wrapping_add(8);
            invalid.strides[0] = -8;
            assert_eq!(error(&invalid), "Non-business day date in busday_offset");

            let empty = view(&[], &[0], "M8[D]");
            let open = is_busday(&empty, &calendar, None).unwrap();
            assert_eq!(describe(open), ("|b1".into(), vec![0], vec![0]));
            let mismatch = busday_count(&empty, &dates, &calendar, None);
            assert_eq!(
                mismatch.unwrap_err().message(),
                "operands could not be broadcast together with shapes (0,) (4,) "
            );
        }
    }

    #[test]
    fn other_types() {
        // 2020-02 and 2020-03
        let months = view(&[601, 602], &[2], "M8[M]");
        let one = view(&[1], &[], "i8");
        let mut counts = [0.0; 6];
        let out = RawArray::contiguous(
            counts.as_mut_ptr().cast(),
            &[2, 3],
            DType::of::<f64>(),
            true,
        );
        let ends = [18_321, 18_322, 18_323, 18_322, 18_323, 18_324];
        // SAFETY: valid arrays.
        unsafe {
            let moved = busday_offset(&months, &one, Roll::Following, &calendar(&[]), None);
            assert_eq!(ticks(&moved.unwrap().unwrap()), [18_296, 18_324]);

            let dates = view(&DATES, &[2, 1], "M8[D]");
            let ends = view(&ends, &[2, 3], "M8[D]");
            assert!(
                busday_count(&dates, &ends, &calendar(&[]), Some(&out))
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(counts, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn errors() {
        let dates = view(&DATES, &[2, 1], "M8[D]");
        let message = |result: Result<Option<Allocated>>| result.unwrap_err().message().to_owned();
        // SAFETY: valid arrays.
        unsafe {
            let zero = view(&[0], &[], "i8");
            let raised = busday_offset(&dates, &zero, Roll::Raise, &calendar(&[]), None);
            assert_eq!(message(raised), "Non-business day date in busday_offset");

            // The empty weekmask is noticed before anything about the arrays.
            let hours = view(&DATES, &[2], "M8[h]");
            let closed = BusdayCalendar::from_parts([false; 7], vec![]);
            assert_eq!(
                message(is_busday(&hours, &closed, None)),
                "the business day weekmask must have at least one valid business day"
            );
            assert_eq!(
                message(is_busday(&hours, &calendar(&[]), None)),
                "Iterator operand 0 dtype could not be cast from dtype('<M8[h]') to \
                 dtype('<M8[D]') according to the rule 'safe'"
            );

            // What comes before the error is in the output.
            let mut counts = [7i64; 4];
            let out =
                RawArray::contiguous(counts.as_mut_ptr().cast(), &[4], DType::of::<i64>(), true);
            let begins = [18_262, 18_263, i64::MIN, 18_264];
            let failed = busday_count(
                &view(&begins, &[4], "M8[D]"),
                &view(&[18_293], &[], "M8[D]"),
                &calendar(&[]),
                Some(&out),
            );
            assert_eq!(
                message(failed),
                "Cannot compute a business day count with a NaT (not-a-time) date"
            );
            assert_eq!(counts, [23, 22, 7, 7]);
        }
    }

    #[test]
    fn holiday_arrays() {
        // SAFETY: valid arrays.
        let read = |array: &RawArray| {
            unsafe { holidays(array) }.map_err(|error| error.message().to_owned())
        };
        let swapped = [602i64, 605, i64::MIN, 602].map(i64::swap_bytes);
        assert_eq!(
            read(&view(&swapped, &[4], ">M8[M]")),
            Ok(vec![18_322, 18_414, i64::MIN, 18_322])
        );
        assert_eq!(
            read(&view(&DATES, &[2], "M8[h]")),
            Err("Cannot safely convert provided holidays input into an array of dates".into())
        );
        assert_eq!(
            read(&view(&DATES, &[2, 1], "M8[D]")),
            Err("holidays must be a provided as a one-dimensional array".into())
        );
    }
}
