//! Packing booleans into bits and back.
//!
//! Ported from `pack_bits` and `unpack_bits` in `multiarray/compiled_base.c`.

use crate::alloc::Allocated;
use crate::dims::check_flat_ndim;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::raw::RawArray;
use crate::select::lanes::{AxisView, check_axis, lanes};

/// Which bit of a byte belongs to the first of eight elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BitOrder {
    /// The most significant bit.
    #[default]
    Big,
    /// The least significant bit.
    Little,
}

impl BitOrder {
    /// The `bitorder` argument of `np.packbits`.
    pub fn for_packing(name: &str) -> Result<BitOrder> {
        if name.starts_with("little") {
            Ok(BitOrder::Little)
        } else if name.starts_with("big") {
            Ok(BitOrder::Big)
        } else {
            let message = "'order' must be either 'little' or 'big'";
            Err(Error::value(message))
        }
    }

    /// The `bitorder` argument of `np.unpackbits`, of which only the first character
    /// matters.
    pub fn for_unpacking(name: &str) -> Result<BitOrder> {
        match name.as_bytes().first() {
            Some(b'l') => Ok(BitOrder::Little),
            Some(b'b') => Ok(BitOrder::Big),
            _ => Err(Error::value("'order' must begin with 'l' or 'b'")),
        }
    }
}

/// Packs 64 bytes. The first one becomes the least significant bit.
#[cfg(target_arch = "x86_64")]
#[inline]
fn pack_64(bytes: &[u8; 64]) -> u64 {
    use std::arch::x86_64::{
        _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_setzero_si128,
    };
    let (chunks, _) = bytes.as_chunks::<16>();
    let zeros = chunks.iter().enumerate().fold(0, |bits, (i, chunk)| {
        // SAFETY: every x86-64 processor has these instructions, and the chunk has 16
        // bytes.
        let mask = unsafe {
            let chunk = _mm_loadu_si128(chunk.as_ptr().cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, _mm_setzero_si128()))
        };
        bits | u64::from(mask as u16) << (16 * i)
    });
    !zeros
}

/// Packs 64 bytes. The first one becomes the least significant bit.
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn pack_64(bytes: &[u8; 64]) -> u64 {
    let (chunks, _) = bytes.as_chunks::<8>();
    chunks.iter().enumerate().fold(0, |bits, (i, chunk)| {
        bits | u64::from(pack_8(u64::from_le_bytes(*chunk))) << (8 * i)
    })
}

/// Packs 8 bytes. The first one becomes the least significant bit.
#[inline]
fn pack_8(bytes: [u8; 8]) -> u8 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let bytes = u64::from_le_bytes(bytes);
    // The top bit of each byte that is not zero.
    let ones = (((bytes & LOW) + LOW) | bytes) & !LOW;
    // The product adds up copies shifted by multiples of 7. This puts the bit of byte i
    // at 56 + i.
    ((ones >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// Elements along an axis: the address of the first one and the distance between them.
#[derive(Clone, Copy)]
struct Lane {
    first: *mut u8,
    stride: isize,
}

/// Packs `n` integers into `n.div_ceil(8)` bytes.
///
/// # Safety
/// The integers must be readable and the bytes writable, without overlap.
unsafe fn pack_lane<T: Copy + Default + PartialEq>(
    src: Lane,
    n: usize,
    mut dst: Lane,
    order: BitOrder,
) {
    let mut done = 0;
    let in_place = size_of::<T>() == 1 && src.stride == 1;
    if in_place && dst.stride == 1 {
        let blocks = n / 64;
        // SAFETY: guaranteed by the caller.
        let (bytes, out) = unsafe {
            (
                std::slice::from_raw_parts(src.first, 64 * blocks),
                std::slice::from_raw_parts_mut(dst.first, 8 * blocks),
            )
        };
        let out = out.as_chunks_mut::<8>().0;
        for (block, out) in bytes.as_chunks::<64>().0.iter().zip(out) {
            let bits = pack_64(block);
            *out = match order {
                BitOrder::Big => bits.reverse_bits().to_be_bytes(),
                BitOrder::Little => bits.to_le_bytes(),
            };
        }
        done = 64 * blocks;
        dst.first = dst.first.wrapping_add(8 * blocks);
    }
    let mut store = |bits: u8| {
        let bits = match order {
            BitOrder::Big => bits.reverse_bits(),
            BitOrder::Little => bits,
        };
        // SAFETY: called once for each byte of the output.
        unsafe { *dst.first = bits };
        dst.first = dst.first.wrapping_offset(dst.stride);
    };
    if in_place {
        // SAFETY: guaranteed by the caller.
        let bytes = unsafe { std::slice::from_raw_parts(src.first.add(done), n - done) };
        let (blocks, rest) = bytes.as_chunks::<8>();
        blocks.iter().for_each(|&block| store(pack_8(block)));
        done = n - rest.len();
    }
    let mut item = src
        .first
        .wrapping_offset(done as isize * src.stride)
        .cast::<T>();
    while done < n {
        let count = (n - done).min(8);
        let bits = (0..count).fold(0, |bits, i| {
            // SAFETY: there are as many elements left.
            let is_true = unsafe { item.read_unaligned() } != T::default();
            item = item.wrapping_byte_offset(src.stride);
            bits | u8::from(is_true) << i
        });
        store(bits);
        done += count;
    }
}

/// The order of a new array that has the layout of `array` if that is contiguous.
fn contiguous_order(array: &RawArray) -> Order {
    if array.is_f_contiguous() && !array.is_c_contiguous() {
        Order::F
    } else {
        Order::C
    }
}

/// Calls `f` with all lanes along `axis` of two arrays that have the same shape apart
/// from that axis, unless there is nothing to write.
fn for_lanes(
    src: &RawArray,
    dst: &RawArray,
    axis: usize,
    mut f: impl FnMut(Lane, Lane),
) -> Result<()> {
    check_flat_ndim(src.ndim())?;
    if dst.size() == 0 {
        return Ok(());
    }
    let ops = [src, dst].map(|array| (array.data, &array.strides[..]));
    lanes(&src.shape, axis, ops).for_each(|mut first, steps, count| {
        for _ in 0..count {
            let lane = |array: &RawArray, first| Lane {
                first,
                stride: array.strides[axis],
            };
            f(lane(src, first[0]), lane(dst, first[1]));
            first = std::array::from_fn(|i| first[i].wrapping_offset(steps[i]));
        }
        Ok(())
    })
}

/// Packs booleans, or integers that are zero or not, into the bits of bytes
/// (`np.packbits`).
///
/// Packs all elements into an array with one dimension if there is no axis. The last
/// byte is filled up with zeros.
///
/// # Safety
/// The array must be readable.
pub unsafe fn packbits(
    array: &RawArray,
    axis: Option<isize>,
    order: BitOrder,
) -> Result<Allocated> {
    let num = array.dtype.num();
    if !num.is_bool() && !num.is_integer() {
        let message = "Expected an input array of integer or boolean data type";
        return Err(Error::type_(message));
    }
    // SAFETY: guaranteed by the caller.
    let (array, axis) = unsafe { check_axis(array, axis)? };
    let n = array.shape[axis] as usize;
    let mut shape = array.shape.clone();
    shape[axis] = n.div_ceil(8) as isize;
    let out = Allocated::uninit(&shape, DType::of::<u8>(), contiguous_order(&array))?;
    let pack = match array.itemsize() {
        1 => pack_lane::<u8>,
        2 => pack_lane::<u16>,
        4 => pack_lane::<u32>,
        _ => pack_lane::<u64>,
    };
    for_lanes(&array, &out, axis, |src, dst| {
        // SAFETY: visits each lane of both arrays once.
        unsafe { pack(src, n, dst, order) };
    })?;
    Ok(out)
}

/// The bits of all bytes.
type Bits = [[u8; 8]; 256];

const fn bits_of_bytes(order: BitOrder) -> Bits {
    let mut table = [[0; 8]; 256];
    let mut i = 0;
    while i < 256 * 8 {
        let shift = match order {
            BitOrder::Big => 7 - i % 8,
            BitOrder::Little => i % 8,
        };
        table[i / 8][i % 8] = (((i / 8) >> shift) & 1) as u8;
        i += 1;
    }
    table
}

static BIG: Bits = bits_of_bytes(BitOrder::Big);
static LITTLE: Bits = bits_of_bytes(BitOrder::Little);

/// Unpacks `n` bits and appends `padding` zeros.
///
/// # Safety
/// The bytes that contain the bits must be readable and the elements writable, without
/// overlap.
unsafe fn unpack_lane(mut src: Lane, n: usize, mut dst: Lane, padding: usize, order: BitOrder) {
    let table = match order {
        BitOrder::Big => &BIG,
        BitOrder::Little => &LITTLE,
    };
    let mut next = || {
        // SAFETY: called for as many bytes as contain the bits.
        let byte = unsafe { *src.first };
        src.first = src.first.wrapping_offset(src.stride);
        &table[usize::from(byte)]
    };
    let rest = n % 8;
    if dst.stride == 1 {
        // SAFETY: guaranteed by the caller.
        let out = unsafe { std::slice::from_raw_parts_mut(dst.first, n + padding) };
        let (out, padding) = out.split_at_mut(n);
        let (blocks, tail) = out.as_chunks_mut::<8>();
        blocks.iter_mut().for_each(|block| *block = *next());
        if rest > 0 {
            tail.copy_from_slice(&next()[..rest]);
        }
        padding.fill(0);
        return;
    }
    let mut store = |bits: &[u8]| {
        for &bit in bits {
            // SAFETY: writes each element once.
            unsafe { *dst.first = bit };
            dst.first = dst.first.wrapping_offset(dst.stride);
        }
    };
    for _ in 0..n / 8 {
        store(next());
    }
    if rest > 0 {
        store(&next()[..rest]);
    }
    (0..padding).for_each(|_| store(&[0]));
}

/// Bytes that are going to be unpacked, the first half of [`unpackbits`].
///
/// NumPy checks the array and the axis before it looks at the number of bits. This type
/// allows doing the same.
pub struct PackedBits<'a> {
    bytes: AxisView<'a>,
    axis: usize,
}

impl<'a> PackedBits<'a> {
    /// Checks that the elements have type `uint8`, and the axis along which to unpack
    /// them.
    ///
    /// # Safety
    /// The array must be readable for as long as the result is used.
    pub unsafe fn new(array: &'a RawArray, axis: Option<isize>) -> Result<PackedBits<'a>> {
        if array.dtype.num() != TypeNum::UByte {
            let message = "Expected an input array of unsigned byte data type";
            return Err(Error::type_(message));
        }
        // SAFETY: guaranteed by the caller.
        let (bytes, axis) = unsafe { check_axis(array, axis)? };
        Ok(PackedBits { bytes, axis })
    }

    /// Unpacks `count` bits along the axis, see [`unpackbits`].
    pub fn unpack(&self, count: Option<isize>, order: BitOrder) -> Result<Allocated> {
        let (bytes, axis) = (&*self.bytes, self.axis);
        // There are arrays with more elements than this, whose strides are zero or that are
        // empty because of another axis. The product shows up as a negative length in NumPy
        // unless it overflows again.
        let available = bytes.shape[axis].saturating_mul(8);
        let n = match count {
            None if available == isize::MAX => {
                return Err(Error::value("negative dimensions are not allowed"));
            }
            None => available,
            Some(count) if count < 0 => available + count,
            Some(count) => count,
        };
        if n < 0 {
            return Err(Error::value("-count larger than number of elements"));
        }
        let mut shape = bytes.shape.clone();
        shape[axis] = n;
        let out = Allocated::uninit(&shape, DType::of::<u8>(), contiguous_order(bytes))?;
        let bits = n.min(available);
        let (bits, padding) = (bits as usize, (n - bits) as usize);
        for_lanes(bytes, &out, axis, |src, dst| {
            // SAFETY: visits each lane of both arrays once. The caller of `new`
            // guarantees that the bytes can be read.
            unsafe { unpack_lane(src, bits, dst, padding, order) };
        })?;
        Ok(out)
    }
}

/// Unpacks the bits of an array of type `uint8` into zeros and ones, also of type
/// `uint8` (`np.unpackbits`).
///
/// Unpacks all elements into an array with one dimension if there is no axis. With a
/// `count` the result has this many elements along the axis; zeros are added if there
/// are not enough bits. A negative one says how many bits to leave out at the end.
///
/// # Safety
/// The array must be readable.
pub unsafe fn unpackbits(
    array: &RawArray,
    axis: Option<isize>,
    count: Option<isize>,
    order: BitOrder,
) -> Result<Allocated> {
    // SAFETY: guaranteed by the caller.
    unsafe { PackedBits::new(array, axis)? }.unpack(count, order)
}
