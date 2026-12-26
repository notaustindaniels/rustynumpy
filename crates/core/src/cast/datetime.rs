//! Conversions where one side is `datetime64` or `timedelta64` and the other one is
//! that, a number or a string (`datetime.c`, `dtype_transfer.c`, `arraytypes.c.src`).

use super::numeric::time_kernel;
use super::steps::{chain, copy_loop, is_aligned, swap_loop, swapping};
use super::strings::codec::{self, Layout};
use super::strings::{self, fallible_loop};
use super::{CastInfo, CastLevel, CastLoop, Place, no_cast_error};
use crate::args::{Casting, Strides};
use crate::array::NdArray;
use crate::datetime::calendar::{DateTimeFields, TimeCast, time_cast_level};
use crate::datetime::iso::{
    IsoOptions, combine_string_metadata, iso_8601_strlen, parse_iso_8601_datetime,
    timedelta_from_string, write_iso_8601_datetime,
};
use crate::dtype::{DType, DTypeClass, DateTimeMeta, TypeNum};
use crate::element::Element;
use crate::error::Result;
use crate::printing::scalar_str;
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder};

/// Size of an element.
const SIZE: usize = size_of::<i64>();

/// Characters that the text of a `timedelta64` gets. NumPy forgot about the unit.
const TIMEDELTA_CHARS: usize = 21;

/// See [`super::cast_info`].
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    use TypeNum::*;
    let (f, Some(t)) = (from.num(), to.type_num()) else { return Ok(None) };
    let to = match (given, t) {
        (Some(given), _) => given.clone(),
        (None, _) if t == f => from.to_native(),
        (None, DateTime) if f == TimeDelta => DType::datetime(from.datetime_meta()),
        (None, TimeDelta) if f == DateTime => DType::timedelta(from.datetime_meta()),
        (None, String) => DType::bytes(chars_needed(from)),
        (None, Unicode) => DType::str_(chars_needed(from)),
        (None, _) => to.default_dtype(),
    };
    if t == f {
        let same_order = from.is_swapped() == to.is_swapped();
        let (level, view) =
            time_cast_level(from.datetime_meta(), to.datetime_meta(), f == TimeDelta, same_order);
        let level = match level {
            Casting::No => CastLevel::No,
            Casting::Equiv => CastLevel::Equiv,
            Casting::Safe => CastLevel::Safe,
            Casting::SameKind => CastLevel::SameKind,
            _ => CastLevel::Unsafe,
        };
        let mut info = CastInfo::new(to, level);
        info.view_offset = view.then_some(0);
        return Ok(Some(info));
    }
    // A duration without unit is a number, but only integers know that.
    let level = match (f, t) {
        (_, TimeDelta) if f.is_unsigned() && f.itemsize() == SIZE => CastLevel::SameKind,
        (_, TimeDelta) if f.is_integer() || f.is_bool() => CastLevel::Safe,
        _ => CastLevel::Unsafe,
    };
    Ok(Some(CastInfo::new(to, level)))
}

/// Length of the strings that `from` becomes if nobody asks for another one.
fn chars_needed(from: &DType) -> usize {
    match from.num() {
        TypeNum::DateTime => iso_8601_strlen(false, Some(from.datetime_meta().base)),
        _ => TIMEDELTA_CHARS,
    }
}

/// `datetime64` with the unit that the texts in `a` need (`find_string_array_datetime64_type`).
pub(super) fn discover_dtype(a: &NdArray) -> Result<DType> {
    let mut meta = DateTimeMeta::GENERIC;
    if a.size() == 0 {
        return Ok(DType::datetime(meta));
    }
    // The order decides which mistake is reported. It has to be settled before the conversion
    // to bytes, which leaves positive steps only.
    let a = &forward(a)?;
    let a = match a.dtype().num() {
        // This raises the error for characters that are not ASCII.
        TypeNum::Unicode => &a.astype(DType::bytes(a.dtype().itemsize() / 4))?,
        _ => a,
    };
    let size = a.dtype().itemsize();
    let nest = LoopNest::new(a.shape(), &[(a.data_ptr(), a.strides())], NestOrder::K);
    // SAFETY: the elements of the array are valid, and they are `size` bytes long.
    unsafe {
        nest.run(|ptrs, steps, n| {
            for i in 0..n as isize {
                let text = text_at(ptrs[0].wrapping_offset(i * steps[0]), size);
                meta = combine_string_metadata(meta, text)?;
            }
            Ok(())
        })?;
    }
    Ok(DType::datetime(meta))
}

/// `a`, which is not empty, with all axes reversed that run backwards in memory.
fn forward(a: &NdArray) -> Result<NdArray> {
    let mut offset = 0;
    let mut strides = Strides::from_slice(a.strides());
    for (step, &n) in strides.iter_mut().zip(a.shape()) {
        if *step < 0 {
            offset += *step * (n as isize - 1);
            *step = -*step;
        }
    }
    a.view_layout(offset, a.shape().into(), strides)
}

/// The bytes of a string of at most `size` bytes up to the first NUL.
///
/// # Safety
/// `ptr` must be readable for `size` bytes, which must not change during `'a`.
#[inline(always)]
unsafe fn text_at<'a>(ptr: *const u8, size: usize) -> &'a [u8] {
    if size == 0 {
        // The pointer may be anything.
        return &[];
    }
    // SAFETY: guaranteed by the caller.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, size) };
    &bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(size)]
}

/// See [`super::get_cast`].
pub(super) fn cast_loop(from: &DType, to: &DType, place: Place) -> Result<CastLoop> {
    let (f, t) = (from.num(), to.num());
    match (f.is_datetime(), t.is_datetime()) {
        (true, true) => between_times(from, to),
        (true, false) => match Layout::of(to) {
            Some(layout) if f == TypeNum::TimeDelta => Ok(timedelta_to_text(from, layout)),
            Some(layout) => datetime_to_text(from, to, layout),
            None if t.is_number() || t.is_bool() => with_numbers(from, to),
            None => Err(no_cast_error(from, to)),
        },
        _ => match Layout::of(from) {
            Some(layout) if t == TypeNum::TimeDelta => {
                Ok(text_to_timedelta(from, layout, to, place))
            }
            Some(_) => text_to_datetime(from, to),
            None if f.is_number() || f.is_bool() => with_numbers(from, to),
            None => Err(no_cast_error(from, to)),
        },
    }
}

/// Times to numbers and back.
fn with_numbers(from: &DType, to: &DType) -> Result<CastLoop> {
    let kernel = time_kernel(from.num(), to.num());
    let cast = if from.is_swapped() || to.is_swapped() {
        // SAFETY: `swapping` passes on what its caller guarantees.
        swapping(from, to, move |src, ss, dst, ds, n| unsafe { kernel(src, ss, dst, ds, n) })
    } else {
        CastLoop::direct(kernel)
    };
    let exact = |d: &DType| d.num().is_datetime() || d.num().is_integer() || d.num().is_bool();
    Ok(if exact(from) && exact(to) { cast.no_fpe() } else { cast })
}

fn between_times(from: &DType, to: &DType) -> Result<CastLoop> {
    let (src, dst) = (from.datetime_meta(), to.datetime_meta());
    if from.num() != to.num() || src == dst {
        // Dates and durations have nothing in common but their bits.
        return Ok(match from.is_swapped() == to.is_swapped() {
            true => copy_loop(SIZE),
            false => swap_loop(SIZE, SIZE),
        });
    }
    let cast = TimeCast::new(src, dst, from.num() == TypeNum::TimeDelta)?;
    let kernel = move |src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize| {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` valid elements at these strides.
            unsafe {
                let v = cast.apply(i64::read(src.wrapping_offset(i * ss)))?;
                i64::write(dst.wrapping_offset(i * ds), v);
            }
        }
        Ok(())
    };
    if !from.is_swapped() && !to.is_swapped() {
        return Ok(CastLoop::from_closure(kernel).no_fpe());
    }
    // An error leaves the results before it, unless NumPy puts them into a buffer as well: then
    // it drops those of the last block.
    let one_by_one = swapping(from, to, kernel);
    let finish = if to.is_swapped() { swap_loop(SIZE, SIZE) } else { copy_loop(SIZE) };
    let in_blocks = chain(swapping(from, &to.to_native(), kernel), SIZE, finish);
    Ok(by_alignment(SIZE, one_by_one, in_blocks).no_fpe())
}

/// Chooses between two loops for sources of `size` bytes and times.
fn by_alignment(size: usize, aligned: CastLoop, unaligned: CastLoop) -> CastLoop {
    let flags = aligned.flags & unaligned.flags;
    let mut cast = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        let fits = is_aligned(src, ss, n, size) && is_aligned(dst, ds, n, SIZE);
        // SAFETY: the caller keeps the contract of a kernel.
        unsafe { if fits { &aligned } else { &unaligned }.call(src, ss, dst, ds, n) }
    });
    cast.flags = flags;
    cast
}

/// Reads dates in native byte order from either.
fn after_swap(from: &DType, cast: CastLoop) -> CastLoop {
    if from.is_swapped() { chain(swap_loop(SIZE, SIZE), SIZE, cast) } else { cast }
}

/// ISO 8601 texts. An error if one does not fit.
fn datetime_to_text(from: &DType, to: &DType, layout: Layout) -> Result<CastLoop> {
    let meta = from.datetime_meta();
    let options =
        IsoOptions { unit: Some(meta.base), casting: Casting::Unsafe, ..IsoOptions::default() };
    let width = layout.width;
    let write = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` valid elements, those of the target with
            // `width` bytes. No reference to them exists if there are none.
            unsafe {
                let value = i64::read(src.wrapping_offset(i * ss));
                let fields = DateTimeFields::from_value(value, meta)?;
                let text: &mut [u8] = match width {
                    0 => &mut [],
                    _ => std::slice::from_raw_parts_mut(dst.wrapping_offset(i * ds), width),
                };
                text.fill(0);
                write_iso_8601_datetime(&fields, text, &options)?;
            }
        }
        Ok(())
    });
    let write = after_swap(from, write);
    if layout.is_bytes {
        return Ok(write);
    }
    Ok(chain(write, width, strings::cast_loop(&DType::bytes(width), to, Place::Array)?))
}

/// `str(np.timedelta64)`, cut or filled up with NULs.
fn timedelta_to_text(from: &DType, to: Layout) -> CastLoop {
    let meta = from.datetime_meta();
    let write = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` valid elements at these strides.
            unsafe {
                let value = i64::read(src.wrapping_offset(i * ss));
                let text = scalar_str(&Scalar::TimeDelta(value, meta))?;
                let text = text.bytes().take(TIMEDELTA_CHARS).map(u32::from);
                to.store(dst.wrapping_offset(i * ds), text);
            }
        }
        Ok(())
    });
    after_swap(from, write)
}

/// Dates written as in ISO 8601, which must not be more precise than the unit.
fn text_to_datetime(from: &DType, to: &DType) -> Result<CastLoop> {
    let meta = to.datetime_meta();
    let width = Layout::of(from).expect("a string dtype").width;
    let mut parse = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` valid elements, those of the source with
            // `width` bytes.
            unsafe {
                let text = text_at(src.wrapping_offset(i * ss), width);
                let parsed = parse_iso_8601_datetime(text, Some(meta.base), Casting::SameKind)?;
                i64::write(dst.wrapping_offset(i * ds), parsed.fields.to_value(meta)?);
            }
        }
        Ok(())
    });
    if to.is_swapped() {
        parse = chain(parse, SIZE, swap_loop(SIZE, SIZE));
    }
    if from.num() == TypeNum::String {
        return Ok(parse);
    }
    // Text that is not ASCII is an error even behind a NUL.
    let encode = strings::cast_loop(from, &DType::bytes(width), Place::Array)?;
    let in_blocks = chain(parse.clone(), SIZE, copy_loop(SIZE));
    let [one_by_one, in_blocks] =
        [parse, in_blocks].map(|parse| chain(encode.clone(), width, parse));
    // An error leaves the results before it, unless NumPy takes the operands for unaligned
    // for most lengths of the text: then it drops those of the last block.
    Ok(by_alignment(from.itemsize(), one_by_one, in_blocks))
}

/// Integers and `NaT`.
fn text_to_timedelta(from: &DType, layout: Layout, to: &DType, place: Place) -> CastLoop {
    let meta = to.datetime_meta();
    let finish = to.is_swapped().then(|| swap_loop(SIZE, SIZE));
    fallible_loop(from, to, place, finish, move |src, dst| {
        // SAFETY: `fallible_loop` calls this with pointers to valid elements.
        let chars = unsafe { layout.read(src)? };
        let text = if layout.is_bytes {
            let bytes: Vec<u8> = chars.iter().map(|&c| c as u8).collect();
            codec::decode_utf8(&bytes)?;
            bytes
        } else {
            codec::text_to_utf8(&chars)?
        };
        let (value, _) = timedelta_from_string(&text, Some(meta), Casting::SameKind)?;
        // SAFETY: as above.
        unsafe { i64::write(dst, value) };
        Ok(())
    })
}
