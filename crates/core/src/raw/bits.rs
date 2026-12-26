//! `np.packbits` and `np.unpackbits` (`multiarray/compiled_base.c`).

use std::str::FromStr;

use crate::args::{Dims, Order, Strides, normalize_axis_index};
use crate::array::NdArray;
use crate::bail;
use crate::create::{IntoArray, asarray};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::loops::kernel::{CpuLevel, cpu_level};
use crate::strided::{LoopNest, NestOrder};

/// Which bit of a byte belongs to the first of eight elements (`bitorder=`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BitOrder {
    /// `"big"`: the most significant one, so that `[1, 1, 0, 0, 0, 0, 0, 0]` is `0b11000000`.
    #[default]
    Big,
    /// `"little"`: the least significant one, so that it is `0b00000011`.
    Little,
}

/// The names that `np.packbits` accepts.
impl FromStr for BitOrder {
    type Err = Error;
    fn from_str(s: &str) -> Result<BitOrder> {
        // Whatever follows is ignored, as in NumPy.
        if s.starts_with("little") {
            Ok(BitOrder::Little)
        } else if s.starts_with("big") {
            Ok(BitOrder::Big)
        } else {
            bail!(Value, "'order' must be either 'little' or 'big'")
        }
    }
}

impl BitOrder {
    /// The names that `np.unpackbits` accepts: only the first letter matters.
    pub fn parse_for_unpackbits(s: &str) -> Result<BitOrder> {
        match s.as_bytes().first() {
            Some(b'l') => Ok(BitOrder::Little),
            Some(b'b') => Ok(BitOrder::Big),
            _ => bail!(Value, "'order' must begin with 'l' or 'b'"),
        }
    }
}

/// Options of [`packbits_with`].
#[derive(Clone, Debug, Default)]
pub struct PackbitsOpts {
    /// The dimension to pack along; without one the array is flattened first.
    pub axis: Option<isize>,
    pub bitorder: BitOrder,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`unpackbits_with`].
#[derive(Clone, Debug, Default)]
pub struct UnpackbitsOpts {
    /// The dimension to unpack along; without one the array is flattened first.
    pub axis: Option<isize>,
    /// Number of elements along the axis. Missing ones are zero, and if it is negative, so
    /// many are left out at the end.
    pub count: Option<isize>,
    pub bitorder: BitOrder,
    #[doc(hidden)]
    pub __more: (),
}

/// Pack the elements of a boolean or integer array into the bits of a `uint8` array:
/// `np.packbits(a)`. Everything but zero counts as one, and the end is filled up with zeros.
///
/// ```
/// use rustynumpy_core::raw::packbits;
/// let bits = packbits([true, false, true, true, false, false, false, false, true])?;
/// assert_eq!(bits.to_vec::<u8>()?, [0b10110000, 0b10000000]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn packbits(a: impl IntoArray) -> Result<NdArray> {
    packbits_with(a, &PackbitsOpts::default())
}

/// `np.packbits(a, axis, bitorder)`
pub fn packbits_with(a: impl IntoArray, opts: &PackbitsOpts) -> Result<NdArray> {
    let a = asarray(a)?;
    if !a.dtype().num().is_bool() && !a.dtype().num().is_integer() {
        bail!(Type, "Expected an input array of integer or boolean data type");
    }
    let (a, axis) = check_axis(a, opts.axis)?;
    let n = a.shape()[axis];
    let mut shape = Dims::from_slice(a.shape());
    shape[axis] = n.div_ceil(8);
    // SAFETY: the loops below write all elements.
    let out = unsafe { NdArray::uninit(shape, DType::U8, order_like(&a))? };
    let pack = Packer {
        n,
        itemsize: a.itemsize(),
        from: a.strides()[axis],
        to: out.strides()[axis],
        order: opts.bitorder,
        wide: cpu_level() >= CpuLevel::V3,
    };
    // SAFETY: `n` elements of `a` become `n.div_ceil(8)` elements of `out`.
    unsafe { for_each_lane(&a, &out, axis, |from, to| pack.run(from, to))? };
    Ok(out)
}

/// Unpack the bits of a `uint8` array into zeros and ones: `np.unpackbits(a)`.
///
/// ```
/// use rustynumpy_core::raw::unpackbits;
/// assert_eq!(unpackbits([0b10110000u8])?.to_vec::<u8>()?, [1, 0, 1, 1, 0, 0, 0, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unpackbits(a: impl IntoArray) -> Result<NdArray> {
    unpackbits_with(a, &UnpackbitsOpts::default())
}

/// `np.unpackbits(a, axis, count, bitorder)`
pub fn unpackbits_with(a: impl IntoArray, opts: &UnpackbitsOpts) -> Result<NdArray> {
    let a = asarray(a)?;
    if a.dtype().num() != TypeNum::UByte {
        bail!(Type, "Expected an input array of unsigned byte data type");
    }
    let (a, axis) = check_axis(a, opts.axis)?;
    // Axes without memory can have any length.
    let bits = a.shape()[axis].saturating_mul(8);
    let len = match opts.count {
        None if bits > isize::MAX as usize => bail!(Value, "negative dimensions are not allowed"),
        None => bits,
        Some(count) => match usize::try_from(count) {
            Ok(count) => count,
            Err(_) => match bits.checked_sub(count.unsigned_abs()) {
                Some(len) => len,
                None => bail!(Value, "-count larger than number of elements"),
            },
        },
    };
    let mut shape = Dims::from_slice(a.shape());
    shape[axis] = len;
    // SAFETY: the loops below write all elements.
    let out = unsafe { NdArray::uninit(shape, DType::U8, order_like(&a))? };
    let (from, to, order) = (a.strides()[axis], out.strides()[axis], opts.bitorder);
    let used = len.min(bits);
    // SAFETY: the first `used` elements come from `used.div_ceil(8)` bytes of `a`.
    unsafe {
        for_each_lane(&a, &out, axis, |p, q| {
            unpack_lane(p, from, q, to, used, order);
            fill_zeros(q.wrapping_offset(used as isize * to), to, len - used);
        })?
    };
    Ok(out)
}

/// `PyArray_CheckAxis`: without an axis, and for a single element, the array is flattened.
fn check_axis(a: NdArray, axis: Option<isize>) -> Result<(NdArray, usize)> {
    let a = if a.ndim() == 0 || (axis.is_none() && a.ndim() != 1) { a.ravel()? } else { a };
    let axis = normalize_axis_index(axis.unwrap_or(0), a.ndim(), None)?;
    Ok((a, axis))
}

fn order_like(a: &NdArray) -> Order {
    if a.flags().fnc() { Order::F } else { Order::C }
}

/// Call `lane` with the first elements of all lanes along `axis`.
///
/// # Safety
/// `lane` may only touch the lanes that start there. The arrays must have the same shape
/// but for `axis`.
unsafe fn for_each_lane(
    a: &NdArray,
    out: &NdArray,
    axis: usize,
    mut lane: impl FnMut(*const u8, *mut u8),
) -> Result<()> {
    if out.shape()[axis] == 0 {
        return Ok(());
    }
    let without = |s: &[isize]| -> Strides { [&s[..axis], &s[axis + 1..]].concat().into() };
    let shape = [&a.shape()[..axis], &a.shape()[axis + 1..]].concat();
    let (from, to) = (without(a.strides()), without(out.strides()));
    let operands = [(a.data_ptr(), &from[..]), (out.data_ptr(), &to[..])];
    let nest = LoopNest::new(&shape, &operands, NestOrder::K);
    // SAFETY: the pointers are the first elements of lanes.
    unsafe {
        nest.run(|p, s, n| {
            for i in 0..n as isize {
                lane(p[0].wrapping_offset(i * s[0]), p[1].wrapping_offset(i * s[1]));
            }
            Ok(())
        })
    }
}

/// How all lanes are packed.
struct Packer {
    n: usize,
    itemsize: usize,
    from: isize,
    to: isize,
    order: BitOrder,
    /// Use AVX2.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    wide: bool,
}

impl Packer {
    /// # Safety
    /// `n` elements are read from `p` and `n.div_ceil(8)` bytes written to `q`.
    unsafe fn run(&self, p: *const u8, q: *mut u8) {
        let run = match self.itemsize {
            1 => Self::run_sized::<u8>,
            2 => Self::run_sized::<u16>,
            4 => Self::run_sized::<u32>,
            _ => Self::run_sized::<u64>,
        };
        unsafe { run(self, p, q) }
    }

    /// # Safety
    /// See [`Packer::run`]; `T` must be as large as an element.
    unsafe fn run_sized<T: Copy + PartialEq + Default>(&self, mut p: *const u8, mut q: *mut u8) {
        let dense = self.from == size_of::<T>() as isize;
        // SAFETY: the caller promises that there are enough elements.
        let load = |p: *const u8, i: usize| unsafe {
            let at =
                if dense { i as isize * size_of::<T>() as isize } else { i as isize * self.from };
            (p.wrapping_offset(at).cast::<T>().read_unaligned() != T::default()) as u8
        };
        let mut left = self.n;
        #[cfg(target_arch = "x86_64")]
        if self.wide && dense && size_of::<T>() == 1 && self.to == 1 {
            let blocks = left / 64;
            // SAFETY: the CPU has AVX2, and the caller promises that there is enough memory.
            unsafe { x86::pack_avx2(p, q, blocks, self.order) };
            (p, q) = (p.wrapping_add(64 * blocks), q.wrapping_add(8 * blocks));
            left %= 64;
        }
        while left >= 64 {
            // SAFETY: there are 64 elements and room for 8 bytes.
            unsafe {
                let bits = if dense && size_of::<T>() == 1 {
                    self.pack64(p)
                } else {
                    let mut truth = [0u8; 64];
                    for (i, t) in truth.iter_mut().enumerate() {
                        *t = load(p, i);
                    }
                    self.pack64(truth.as_ptr())
                };
                if self.to == 1 {
                    q.cast::<[u8; 8]>().write(bits);
                } else {
                    for (i, &byte) in bits.iter().enumerate() {
                        q.wrapping_offset(i as isize * self.to).write(byte);
                    }
                }
            }
            p = p.wrapping_offset(64 * self.from);
            q = q.wrapping_offset(8 * self.to);
            left -= 64;
        }
        while left > 0 {
            let count = left.min(8);
            let mut truth = [0u8; 8];
            for (i, t) in truth[..count].iter_mut().enumerate() {
                *t = load(p, i);
            }
            // SAFETY: there is room for one byte for up to 8 elements.
            unsafe { q.write(pack8(u64::from_le_bytes(truth), self.order)) };
            p = p.wrapping_offset(8 * self.from);
            q = q.wrapping_offset(self.to);
            left -= count;
        }
    }

    /// Pack 64 bytes into 8.
    ///
    /// # Safety
    /// `p` must point to 64 bytes.
    #[inline(always)]
    unsafe fn pack64(&self, p: *const u8) -> [u8; 8] {
        // SAFETY: the same condition.
        #[cfg(target_arch = "x86_64")]
        return unsafe { x86::pack64(p, self.order) };
        #[cfg(not(target_arch = "x86_64"))]
        std::array::from_fn(|i| {
            // SAFETY: byte `i` of the result comes from 8 of the 64 bytes.
            let group = unsafe { p.add(8 * i).cast::<[u8; 8]>().read() };
            let group = group.map(|b| (b != 0) as u8);
            pack8(u64::from_le_bytes(group), self.order)
        })
    }
}

/// Pack 8 bytes that are 0 or 1, the first one in the lowest bits of `truth`.
#[inline(always)]
fn pack8(truth: u64, order: BitOrder) -> u8 {
    // The product brings the bits next to each other in its highest byte.
    let gather = match order {
        BitOrder::Big => 0x8040_2010_0804_0201,
        BitOrder::Little => 0x0102_0408_1020_4080,
    };
    (truth.wrapping_mul(gather) >> 56) as u8
}

/// Unpack 8 bits to 8 bytes, the first one in the lowest bits.
#[inline(always)]
fn unpack8(byte: u8, order: BitOrder) -> u64 {
    // A different bit is left over in each copy.
    let copies = u64::from(byte) * 0x0101_0101_0101_0101;
    let bits = match order {
        BitOrder::Big => copies & 0x0102_0408_1020_4080,
        BitOrder::Little => copies & 0x8040_2010_0804_0201,
    };
    ((bits + 0x7f7f_7f7f_7f7f_7f7f) >> 7) & 0x0101_0101_0101_0101
}

/// Unpack the first `n` bits that start at `p`.
///
/// # Safety
/// `n.div_ceil(8)` bytes are read from `p` and `n` written to `q`.
unsafe fn unpack_lane(
    mut p: *const u8,
    from: isize,
    mut q: *mut u8,
    to: isize,
    n: usize,
    order: BitOrder,
) {
    let mut left = n;
    unsafe {
        #[cfg(target_arch = "x86_64")]
        while left >= 64 && to == 1 {
            let bytes = if from == 1 {
                p.cast::<[u8; 8]>().read()
            } else {
                std::array::from_fn(|i| p.wrapping_offset(i as isize * from).read())
            };
            x86::unpack64(bytes, q, order);
            p = p.wrapping_offset(8 * from);
            q = q.wrapping_add(64);
            left -= 64;
        }
        while left > 0 {
            let count = left.min(8);
            let bytes = unpack8(p.read(), order).to_le_bytes();
            if to == 1 && count == 8 {
                q.cast::<[u8; 8]>().write(bytes);
            } else {
                for (i, &b) in bytes[..count].iter().enumerate() {
                    q.wrapping_offset(i as isize * to).write(b);
                }
            }
            p = p.wrapping_offset(from);
            q = q.wrapping_offset(8 * to);
            left -= count;
        }
    }
}

/// # Safety
/// `n` bytes at distance `step` are written.
unsafe fn fill_zeros(q: *mut u8, step: isize, n: usize) {
    unsafe {
        if step == 1 {
            q.write_bytes(0, n);
        } else {
            for i in 0..n as isize {
                q.wrapping_offset(i * step).write(0);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::BitOrder;

    /// Reverse the bits of every byte.
    #[inline(always)]
    fn reverse_bits(v: u64) -> u64 {
        v.swap_bytes().reverse_bits()
    }

    /// # Safety
    /// `p` must point to 64 bytes.
    #[inline(always)]
    pub unsafe fn pack64(p: *const u8, order: BitOrder) -> [u8; 8] {
        // SAFETY: SSE2 is part of x86-64.
        let zeros = |i: usize| unsafe {
            let v = _mm_loadu_si128(p.add(16 * i).cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) as u16 as u64
        };
        let bits = !(zeros(0) | zeros(1) << 16 | zeros(2) << 32 | zeros(3) << 48);
        match order {
            BitOrder::Big => reverse_bits(bits).to_le_bytes(),
            BitOrder::Little => bits.to_le_bytes(),
        }
    }

    /// Pack `blocks` times 64 bytes into 8.
    ///
    /// # Safety
    /// There must be so many bytes at `p` and `q`, and the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn pack_avx2(p: *const u8, q: *mut u8, blocks: usize, order: BitOrder) {
        // Reverse the bytes of each group of eight.
        let backwards = _mm256_broadcastsi128_si256(_mm_set_epi64x(
            0x0809_0a0b_0c0d_0e0f,
            0x0001_0203_0405_0607,
        ));
        let zeros = |i: usize| {
            // SAFETY: vector `i` is within the memory.
            let v = unsafe { _mm256_loadu_si256(p.add(32 * i).cast()) };
            let v = match order {
                BitOrder::Big => _mm256_shuffle_epi8(v, backwards),
                BitOrder::Little => v,
            };
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())) as u32 as u64
        };
        for block in 0..blocks {
            let bits = !(zeros(2 * block) | zeros(2 * block + 1) << 32);
            // SAFETY: there is room for 8 bytes per block.
            unsafe { q.add(8 * block).cast::<[u8; 8]>().write(bits.to_le_bytes()) };
        }
    }

    /// Unpack 8 bytes to 64.
    ///
    /// # Safety
    /// `q` must have room for 64 bytes.
    #[inline(always)]
    pub unsafe fn unpack64(bytes: [u8; 8], q: *mut u8, order: BitOrder) {
        // SAFETY: SSE2 is part of x86-64.
        unsafe {
            let mask = match order {
                BitOrder::Big => 0x0102_0408_1020_4080,
                BitOrder::Little => 0x8040_2010_0804_0201_u64 as i64,
            };
            let (mask, one) = (_mm_set1_epi64x(mask), _mm_set1_epi8(1));
            // Every byte eight times, by doubling.
            let v = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
            let v = _mm_unpacklo_epi8(v, v);
            for (i, v) in [_mm_unpacklo_epi16(v, v), _mm_unpackhi_epi16(v, v)].iter().enumerate() {
                for (k, v) in
                    [_mm_unpacklo_epi32(*v, *v), _mm_unpackhi_epi32(*v, *v)].into_iter().enumerate()
                {
                    let set = _mm_cmpeq_epi8(_mm_and_si128(v, mask), mask);
                    let to = q.add(32 * i + 16 * k);
                    _mm_storeu_si128(to.cast(), _mm_and_si128(set, one));
                }
            }
        }
    }
}
