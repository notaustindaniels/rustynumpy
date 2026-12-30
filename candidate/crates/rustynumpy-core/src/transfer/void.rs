//! Casts from and to `void`: structured dtypes, subarrays and plain bytes.
//!
//! Ported from the subarray and field transfer functions of
//! `multiarray/dtype_transfer.c` and the loops for void of
//! `multiarray/convert_datatype.c`.

use super::copy::{ReadAhead, copy_bytes, swap_bytes, swap_unit};
use super::numcast::Bool;
use super::text::{
    ReadNumber, ReadNumbers, Source, Ucs4In, integer_range, narrow_complex, narrowed, read_float,
    resize,
};
use super::{BLOCK, LoopFlags, Request, Transfer, cannot_cast};
use crate::dtype::{DType, ItemFlags, TypeNum, cast_info};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::match_numeric;
use crate::math::{c64, c128, f16};
use crate::refs;
use rnp_format::parse::python::{
    FromPythonInt, Literal, float_from_double, half_from_double, int_from_bytes,
};
use smallvec::SmallVec;

/// The cast between two dtypes at least one of which is `void`, while the other one is
/// neither `object` nor a `StringDType`.
pub(super) fn find(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let Request { src, dst, .. } = *request;
    let (from_void, to_void) = (src.num() == TypeNum::Void, dst.num() == TypeNum::Void);
    // Numbers may have fields, too, but this alone does not make them structured.
    let is_struct =
        from_void && src.any_fields().is_some() || to_void && dst.any_fields().is_some();
    if is_struct && from_void && to_void && src == dst && is_trivially_copyable(dst) {
        // Copies the padding as well.
        return Ok(copy_bytes(src.itemsize()));
    }
    if cast_info(src, dst).is_none() {
        return Err(cannot_cast(src, dst));
    }
    if is_struct {
        return fields(request);
    }
    if src.has_subarray() || dst.has_subarray() {
        return subarrays(request);
    }
    if from_void && to_void {
        return Ok(resize(src.itemsize(), dst.itemsize(), 1));
    }
    if src.num().is_user() || dst.num().is_user() {
        // The cast exists, but there is no way to register the function for it.
        return Err(Error::value("No cast function available."));
    }
    // Buffers are used like for strings, except that data of any alignment is fine for the
    // casts to `void`.
    let buffered = if from_void {
        !request.aligned || dst.is_swapped()
    } else {
        src.is_swapped()
    };
    let inner = if from_void {
        from_bytes(src.itemsize(), dst, buffered)
    } else {
        to_bytes(src, dst.itemsize(), buffered)
    };
    Ok(if buffered {
        Box::new(ReadAhead {
            inner,
            src_size: src.itemsize(),
            dst_size: dst.itemsize(),
            block: BLOCK,
        })
    } else {
        inner
    })
}

/// `PyDataType_ISTRIVIALLYCOPYABLE`
fn is_trivially_copyable(dtype: &DType) -> bool {
    !dtype
        .flags()
        .intersects(ItemFlags::NOT_TRIVIALLY_COPYABLE | ItemFlags::REFCOUNT)
}

/// Combines what is known about the parts of a transfer
/// (`PyArrayMethod_COMBINED_FLAGS`).
fn combined(flags: impl Iterator<Item = LoopFlags>) -> LoopFlags {
    const ANY: LoopFlags = LoopFlags::NEEDS_HOST;
    const ALL: LoopFlags = LoopFlags::NO_FP_ERRORS.with(LoopFlags::UNALIGNED_OK);
    flags.fold(ALL, |a, b| (a | b) & ANY | a & b & ALL)
}

// Structured dtypes.

/// One of the fields of a structured dtype and where it goes.
struct FieldTransfer {
    src_offset: usize,
    dst_offset: usize,
    transfer: Box<dyn Transfer>,
}

/// Copies one field after the other for each block of elements
/// (`_strided_to_strided_field_transfer`).
struct Fields(SmallVec<[FieldTransfer; 4]>);

/// `get_fields_transfer_function`. Here the fields of numbers do count.
fn fields(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let Request { src, dst, .. } = *request;
    let single = |src_offset: usize, src: &DType, dst_offset: usize, dst: &DType| {
        let request = Request {
            src,
            dst,
            aligned: false,
            // NumPy only passes this on to the outermost cast, and does not allow it for
            // structured dtypes anyway.
            same_value: false,
            ..*request
        };
        Ok(FieldTransfer {
            src_offset,
            dst_offset,
            transfer: super::find(&request)?,
        })
    };
    let transfers: Result<_> = match (src.any_fields(), dst.any_fields()) {
        // The same value goes into every field.
        (None, Some(to)) => to
            .iter()
            .map(|to| single(0, src, to.offset, &to.dtype))
            .collect(),
        (Some([from]), None) => [single(from.offset, &from.dtype, 0, dst)]
            .into_iter()
            .collect(),
        (Some(from), Some(to)) if from.len() == to.len() => {
            let pairs = from.iter().zip(to);
            pairs
                .map(|(from, to)| single(from.offset, &from.dtype, to.offset, &to.dtype))
                .collect()
        }
        (Some(_), Some(_)) => return Err(Error::value("structures must have the same size")),
        (Some(_), None) | (None, None) => return Err(cannot_cast(src, dst)),
    };
    Ok(Box::new(Fields(transfers?)))
}

impl Transfer for Fields {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        for start in (0..n).step_by(BLOCK) {
            let count = BLOCK.min(n - start);
            for field in &self.0 {
                // SAFETY: the caller vouches for both runs, and fields are within the
                // elements.
                unsafe {
                    let src = src.offset(start as isize * ss).add(field.src_offset);
                    let dst = dst.offset(start as isize * ds).add(field.dst_offset);
                    field.transfer.run(src, ss, dst, ds, count)?;
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        combined(self.0.iter().map(|field| field.transfer.flags()))
    }
}

// Subarrays.

/// `get_subarray_transfer_function`
fn subarrays(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    request.src.check_storage()?;
    request.dst.check_storage()?;
    fn parts(dtype: &DType) -> (&DType, &[isize]) {
        match dtype.subarray_info() {
            Some((base, shape)) => (base, shape),
            None => (dtype, &[]),
        }
    }
    let Request {
        src, dst, aligned, ..
    } = *request;
    let ((src_base, src_shape), (dst_base, dst_shape)) = (parts(src), parts(dst));
    let size = |shape: &[isize]| shape.iter().product::<isize>() as usize;
    let (src_size, dst_size) = (size(src_shape), size(dst_shape));
    let find = |strides: Option<(isize, isize)>| {
        super::find(&Request {
            src: src_base,
            dst: dst_base,
            aligned,
            src_stride: strides.map(|s| s.0),
            dst_stride: strides.map(|s| s.1),
            same_value: false,
        })
    };
    let (ss, ds) = (src_base.itemsize() as isize, dst_base.itemsize() as isize);
    // Without a shape a dtype is like a subarray without dimensions, which is not the same
    // as any other shape.
    let same_shape = src.has_subarray() && dst.has_subarray() && src_shape == dst_shape;
    if src_size == 1 && dst_size == 1 {
        // The elements are the same as those of the base.
        return super::find(&Request {
            src: src_base,
            dst: dst_base,
            same_value: false,
            ..*request
        });
    }
    if same_shape || src_size == 1 {
        let step = if same_shape { ss } else { 0 };
        let transfer = find(Some((step, ds)))?;
        return Ok(Box::new(Repeated {
            transfer,
            count: dst_size,
            strides: (step, ds),
        }));
    }
    let runs = broadcast_runs(src_shape, dst_shape, dst_size, src_base.itemsize());
    Ok(Box::new(Broadcast {
        transfer: find(Some((ss, ds)))?,
        runs,
        dst_base: dst_base.clone(),
        strides: (ss, ds),
    }))
}

/// Fills each subarray with the elements of another one, or with a single value
/// (`_strided_to_strided_n_to_n`, `_strided_to_strided_one_to_n`).
struct Repeated {
    transfer: Box<dyn Transfer>,
    count: usize,
    strides: (isize, isize),
}

impl Transfer for Repeated {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs of subarrays.
            unsafe {
                let (src, dst) = (src.offset(i * ss), dst.offset(i * ds));
                self.transfer
                    .run(src, self.strides.0, dst, self.strides.1, self.count)?;
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.transfer.flags()
    }
}

/// Adjacent elements of a subarray that come from adjacent elements of another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    /// Where they start in bytes, or `None` if there are no such elements.
    offset: Option<usize>,
    count: usize,
}

/// Finds where the elements of a subarray come from
/// (`get_subarray_broadcast_transfer_function`). Unlike for arrays, the shapes need not
/// match: what is too much is dropped and what is missing becomes zero.
fn broadcast_runs(
    src_shape: &[isize],
    dst_shape: &[isize],
    dst_size: usize,
    src_itemsize: usize,
) -> Vec<Run> {
    let source_of = |mut index: isize| {
        let (mut src_index, mut factor) = (0, 1);
        let ndim = src_shape.len().max(dst_shape.len());
        for i in 0..ndim {
            // From the last dimension to the first.
            let mut coord = 0;
            if let Some(&dim) = dst_shape.iter().rev().nth(i) {
                coord = index % dim;
                index /= dim;
            }
            if let Some(&dim) = src_shape.iter().rev().nth(i)
                && dim != 1
            {
                if coord >= dim {
                    return None;
                }
                src_index += factor * coord;
                factor *= dim;
            }
        }
        Some(src_index as usize * src_itemsize)
    };
    let mut runs: Vec<Run> = Vec::new();
    for index in 0..dst_size {
        let offset = source_of(index as isize);
        if let Some(run) = runs.last_mut()
            && run.offset.map(|start| start + run.count * src_itemsize) == offset
        {
            run.count += 1;
        } else {
            runs.push(Run { offset, count: 1 });
        }
    }
    runs
}

/// `_strided_to_strided_subarray_broadcast`
struct Broadcast {
    transfer: Box<dyn Transfer>,
    runs: Vec<Run>,
    dst_base: DType,
    strides: (isize, isize),
}

impl Transfer for Broadcast {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let (src_step, dst_step) = self.strides;
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs of subarrays, and the runs within are
            // parts of them.
            unsafe {
                let src = src.offset(i * ss);
                let mut dst = dst.offset(i * ds);
                for run in &self.runs {
                    match run.offset {
                        Some(offset) => {
                            self.transfer.run(
                                src.add(offset),
                                src_step,
                                dst,
                                dst_step,
                                run.count,
                            )?;
                        }
                        None => {
                            refs::clear_strided(&self.dst_base, dst, dst_step, run.count);
                            std::ptr::write_bytes(dst, 0, run.count * dst_step as usize);
                        }
                    }
                    dst = dst.add(run.count * dst_step as usize);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        let mut flags = self.transfer.flags();
        flags.set(
            LoopFlags::NEEDS_HOST,
            flags.contains(LoopFlags::NEEDS_HOST) || self.dst_base.needs_api(),
        );
        flags
    }
}

// Plain bytes. NumPy looks for floating point errors after all of these casts, although
// there cannot be any. That is only noticed if something else in a structured dtype raises
// them.

/// The cast to plain bytes, which get the memory of the scalar in native byte order.
fn to_bytes(src: &DType, size: usize, buffered: bool) -> Box<dyn Transfer> {
    let unit = swap_unit(src);
    match src.num() {
        TypeNum::Bool => Box::new(BoolToBytes(size)),
        TypeNum::Unicode => Box::new(UnicodeToBytes {
            text: Ucs4In::of(src),
            size,
            buffered,
        }),
        _ => Box::new(NumberToBytes {
            src: src.itemsize(),
            dst: size,
            unit,
        }),
    }
}

/// `VOID_setitem` for something with `src` bytes.
///
/// # Safety
/// `dst` must be writable for `size` bytes.
unsafe fn store_bytes(src: &[u8], dst: *mut u8, size: usize) {
    let keep = src.len().min(size);
    // SAFETY: guaranteed by the caller.
    unsafe {
        std::ptr::copy(src.as_ptr(), dst, keep);
        std::ptr::write_bytes(dst.add(keep), 0, size - keep);
    }
}

/// `BOOL_to_VOID`. The scalar is either true or false.
struct BoolToBytes(usize);

impl Transfer for BoolToBytes {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let value = src.offset(i * ss).read() != 0;
                store_bytes(&[value.into()], dst.offset(i * ds), self.0);
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

/// `INT_to_VOID` and its like, also for `S`.
struct NumberToBytes {
    src: usize,
    dst: usize,
    unit: usize,
}

impl Transfer for NumberToBytes {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut item: SmallVec<[u8; 32]> = SmallVec::from_elem(0, self.src);
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                std::ptr::copy_nonoverlapping(src.offset(i * ss), item.as_mut_ptr(), self.src);
                swap_bytes(&mut item, self.unit);
                store_bytes(&item, dst.offset(i * ds), self.dst);
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

/// `UNICODE_to_VOID`
struct UnicodeToBytes {
    text: Ucs4In,
    size: usize,
    /// Whether nothing of a block is written if one of its elements is invalid.
    buffered: bool,
}

impl Transfer for UnicodeToBytes {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut buffer = Default::default();
        for i in 0..n {
            // SAFETY: the caller vouches for both runs; characters are plain data.
            unsafe {
                if self.buffered && i % BLOCK == 0 {
                    for i in i..n.min(i + BLOCK) {
                        self.text.read(src.offset(i as isize * ss), &mut buffer)?;
                    }
                }
                let i = i as isize;
                let text = self.text.read(src.offset(i * ss), &mut buffer)?;
                let bytes = std::slice::from_raw_parts(text.as_ptr().cast::<u8>(), 4 * text.len());
                store_bytes(bytes, dst.offset(i * ds), self.size);
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

/// The cast from plain bytes, which NumPy reads like Python reads `bytes` objects.
fn from_bytes(size: usize, dst: &DType, buffered: bool) -> Box<dyn Transfer> {
    let to = dst.num();
    let reader = ReadBytes { size, to };
    match to {
        TypeNum::Bool => ReadNumbers::<_, Bool>::boxed(reader, dst, buffered),
        TypeNum::Datetime => Box::new(NotFromBytes("Could not convert object to NumPy datetime")),
        TypeNum::Timedelta => Box::new(NotFromBytes("Could not convert object to NumPy timedelta")),
        _ => match_numeric!(
            to,
            T => ReadNumbers::<_, T>::boxed(reader, dst, buffered),
            _ => Box::new(NotFromBytes("setting an array element with a sequence"))
        ),
    }
}

/// Fails for any element.
struct NotFromBytes(&'static str);

impl Transfer for NotFromBytes {
    unsafe fn run(&self, _: *const u8, _: isize, _: *mut u8, _: isize, n: usize) -> Result<()> {
        if n > 0 {
            Err(Error::value(self.0))
        } else {
            Ok(())
        }
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

/// Makes numbers from void scalars of this size.
struct ReadBytes {
    size: usize,
    to: TypeNum,
}

impl<T: FromVoid> ReadNumber<T> for ReadBytes {
    const WARNS: bool = T::WARNS;
    type Buffer = ();

    #[inline]
    unsafe fn read(&self, item: *const u8, _: &mut ()) -> Result<T> {
        // SAFETY: guaranteed by the caller.
        T::from_void(
            unsafe { std::slice::from_raw_parts(item, self.size) },
            self.to,
        )
    }
}

/// Numbers that can be made from a void scalar.
trait FromVoid: Element {
    /// See [`ReadNumber::WARNS`].
    const WARNS: bool = false;

    fn from_void(bytes: &[u8], to: TypeNum) -> Result<Self>;
}

impl FromVoid for Bool {
    fn from_void(bytes: &[u8], _: TypeNum) -> Result<Bool> {
        Ok(Bool(bytes.iter().any(|&byte| byte != 0).into()))
    }
}

macro_rules! integers {
    ($($int:ty)*) => {$(
        impl FromVoid for $int {
            fn from_void(bytes: &[u8], to: TypeNum) -> Result<$int> {
                Ok(<$int>::from_python_int(int_from_bytes(bytes)?, integer_range(to))?)
            }
        }
    )*};
}
integers!(i8 u8 i16 u16 i32 u32 i64 u64);

/// The void scalar looks like a sequence to the functions for real numbers, except for
/// longdouble.
#[cold]
fn sequence_error(error: Error) -> Error {
    Error::value("setting an array element with a sequence.").caused_by(error)
}

impl FromVoid for f64 {
    fn from_void(bytes: &[u8], to: TypeNum) -> Result<f64> {
        read_float(bytes, Literal::Python).map_err(|error| match to {
            TypeNum::LongDouble => error,
            _ => sequence_error(error),
        })
    }
}

rnp_math::extended_only! {
    impl FromVoid for rnp_math::LongDouble {
        fn from_void(bytes:&[u8],to:TypeNum) -> Result<Self>{
            f64::from_void(bytes,to).map(super::numcast::CastTo::cast_to)
        }
    }
    impl FromVoid for rnp_math::CLongDouble {
        fn from_void(bytes:&[u8],to:TypeNum) -> Result<Self>{
            c128::from_void(bytes,to).map(super::numcast::CastTo::cast_to)
        }
    }
}

impl FromVoid for f32 {
    const WARNS: bool = true;

    fn from_void(bytes: &[u8], to: TypeNum) -> Result<f32> {
        narrowed(float_from_double(f64::from_void(bytes, to)?))
    }
}

impl FromVoid for f16 {
    const WARNS: bool = true;

    fn from_void(bytes: &[u8], to: TypeNum) -> Result<f16> {
        narrowed(half_from_double(f64::from_void(bytes, to)?))
    }
}

impl FromVoid for c128 {
    fn from_void(bytes: &[u8], _: TypeNum) -> Result<c128> {
        Ok(c128 {
            re: read_float(bytes, Literal::Python)?,
            im: 0.0,
        })
    }
}

impl FromVoid for c64 {
    const WARNS: bool = true;

    fn from_void(bytes: &[u8], to: TypeNum) -> Result<c64> {
        narrow_complex(c128::from_void(bytes, to)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::ByteOrderChange;
    use crate::transfer::cast_element;

    fn cast(from: &DType, item: &[u8], to: &DType) -> Result<Vec<u8>> {
        assert_eq!(item.len(), from.itemsize());
        let mut out = vec![0xaa; to.itemsize()];
        // SAFETY: both are single elements.
        unsafe { cast_element(from, item.as_ptr(), to, out.as_mut_ptr())? };
        Ok(out)
    }

    fn block(base: &DType, shape: &[isize]) -> DType {
        DType::subarray(base.clone(), shape).unwrap()
    }

    #[test]
    fn bytes_from_numbers() {
        let check = |from: &DType, item: &[u8], size, expected: &[u8]| {
            assert_eq!(cast(from, item, &DType::void(size)).unwrap(), expected);
        };
        let int = DType::of::<i32>();
        let item = 0x0102_0304i32.to_ne_bytes();
        let mut reversed = item;
        reversed.reverse();
        check(&int, &item, 4, &item);
        check(
            &int.new_byteorder(ByteOrderChange::Swap),
            &reversed,
            4,
            &item,
        );
        check(&int, &item, 2, &item[..2]);
        check(&int, &item, 6, &[item[0], item[1], item[2], item[3], 0, 0]);
        check(&DType::boolean(), &[7], 2, &[1, 0]);
        check(&DType::bytes(2), b"ab", 3, b"ab\0");
        let text = DType::unicode(2);
        check(&text, b"a\0\0\0b\0\0\0", 10, b"a\0\0\0b\0\0\0\0\0");
    }

    #[test]
    fn numbers_from_bytes() {
        let read =
            |item: &[u8], to: TypeNum| cast(&DType::void(item.len()), item, &DType::builtin(to));
        assert_eq!(read(b"12 ", TypeNum::Int).unwrap(), 12i32.to_ne_bytes());
        assert_eq!(read(b"1.5", TypeNum::Double).unwrap(), 1.5f64.to_ne_bytes());
        assert_eq!(read(b"\0\0", TypeNum::Bool).unwrap(), [0]);
        assert_eq!(read(b"\0\x01", TypeNum::Bool).unwrap(), [1]);
        let error = |item, to| read(item, to).unwrap_err();
        assert_eq!(
            error(b"1\0", TypeNum::Int).message(),
            r"invalid literal for int() with base 10: b'1\x00'"
        );
        let mut sequence = error(b"abc", TypeNum::Double);
        assert_eq!(
            sequence.message(),
            "setting an array element with a sequence."
        );
        assert_eq!(
            sequence.take_cause().unwrap().message(),
            "could not convert string to float: b'abc'"
        );
        assert_eq!(
            error(b"abc", TypeNum::CDouble).message(),
            "could not convert string to float: b'abc'"
        );
        assert_eq!(
            error(b"abc", TypeNum::String).message(),
            "setting an array element with a sequence"
        );
        assert_eq!(
            error(b"abc", TypeNum::Datetime).message(),
            "Could not convert object to NumPy datetime"
        );
    }

    #[test]
    fn fields_by_position() {
        let (byte, short) = (DType::of::<i8>(), DType::of::<i16>());
        let from = DType::structured([("a", byte.clone()), ("b", short.clone())], false).unwrap();
        let to = DType::structured([("b", short.clone()), ("c", byte.clone())], true).unwrap();
        let item = [&[5][..], &300i16.to_ne_bytes()].concat();
        // The padding stays as it is.
        let expected = [&5i16.to_ne_bytes()[..], &[300i16 as u8, 0xaa]].concat();
        assert_eq!(cast(&from, &item, &to).unwrap(), expected);
        // One value for all fields, and the other way round.
        assert_eq!(
            cast(&byte, &[7], &to).unwrap(),
            [&7i16.to_ne_bytes()[..], &[7, 0xaa]].concat()
        );
        let single = DType::structured([("a", short.clone())], false).unwrap();
        assert_eq!(cast(&single, &9i16.to_ne_bytes(), &byte).unwrap(), [9]);
        let error = cast(&from, &item, &byte).unwrap_err();
        assert_eq!(
            error.message(),
            "Cannot cast array data from dtype([('a', 'i1'), ('b', '<i2')]) to dtype('int8')."
        );
    }

    #[test]
    fn subarrays_of_other_shapes() {
        let byte = DType::of::<u8>();
        let check = |src: &[isize], dst: &[isize], expected: &[u8]| {
            let (from, to) = (block(&byte, src), block(&byte, dst));
            let item: Vec<u8> = (1..=from.itemsize() as u8).collect();
            assert_eq!(
                cast(&from, &item, &to).unwrap(),
                expected,
                "{src:?} {dst:?}"
            );
        };
        // np.zeros((), "(3,)u1").astype("(2,3)u1") and so on
        check(&[3], &[2, 3], &[1, 2, 3, 1, 2, 3]);
        check(&[1], &[3], &[1, 1, 1]);
        check(&[2, 1], &[2, 3], &[1, 1, 1, 2, 2, 2]);
        check(&[2, 2], &[2, 2], &[1, 2, 3, 4]);
        // What is missing becomes zero, what is too much is ignored.
        check(&[2], &[4], &[1, 2, 0, 0]);
        check(&[2, 3], &[3, 2], &[1, 2, 4, 5, 0, 0]);
        check(&[4], &[2], &[1, 2]);
    }

    #[test]
    fn runs_within_subarrays() {
        let run = |offset, count| Run { offset, count };
        assert_eq!(
            broadcast_runs(&[3], &[2, 3], 6, 4),
            [run(Some(0), 3), run(Some(0), 3)]
        );
        assert_eq!(
            broadcast_runs(&[2], &[4], 4, 4),
            [run(Some(0), 2), run(None, 2)]
        );
    }
}
