//! Loops that convert between bool, integers, floating point and complex numbers.
//!
//! Ported from the casts of `multiarray/lowlevel_strided_loops.c.src` and
//! `get_nbo_cast_numeric_transfer_function` in `multiarray/dtype_transfer.c`.

use super::copy::{MIN_FILL, are_disjoint, copy_bytes, copy_swapped, fill, order_unit, swap_unit};
use super::numcast::{self, CastTo, Unaligned};
use super::{BLOCK, LoopFlags, Request, Transfer, same_value};
use crate::dtype::{LONG_IS_64, TypeNum, same_representation};
use crate::element::Element;
use crate::error::Result;
use crate::warn::{WarningKind, warn};
use rnp_math::{c64, c128, f16};
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// The loop between two numeric dtypes of any byte order.
pub(super) fn find(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let Request { src, dst, .. } = *request;
    let (from, to) = (src.num(), dst.num());
    // NumPy forgets about `casting="same_value"` if a cast takes more than one step.
    let check = request.same_value && !src.is_swapped() && !dst.is_swapped();
    if from == to || same_representation(from, to) && !(check && from.is_inexact()) {
        let size = src.itemsize();
        let same_order = src.is_swapped() == dst.is_swapped();
        return Ok(if same_order {
            copy_bytes(size)
        } else {
            copy_swapped(size, order_unit(src))
        });
    }
    if from.is_complex() && !to.is_complex() && !to.is_bool() {
        warn(
            WarningKind::Complex,
            "Casting complex values to real discards the imaginary part",
        )?;
    }
    if check {
        return Ok(same_value::numeric(from, to, request.aligned));
    }
    // With buffers on both sides, the loop between them works on aligned data.
    let aligned = request.aligned || src.is_swapped() && dst.is_swapped();
    let inner = numeric(from, to, aligned);
    if !src.is_swapped() && !dst.is_swapped() {
        return Ok(inner);
    }
    Ok(Box::new(ThroughNative {
        inner,
        src_size: src.itemsize(),
        dst_size: dst.itemsize(),
        src_swap: swap_unit(src),
        dst_swap: swap_unit(dst),
    }))
}

/// The loop between two numeric types in native byte order. It works on data of any
/// alignment; `aligned` says which of NumPy's loops it stands for.
pub(super) fn numeric(src: TypeNum, dst: TypeNum, aligned: bool) -> Box<dyn Transfer> {
    use TypeNum::*;
    // The two have the same elements on Windows.
    let dst = if dst == ULong && !LONG_IS_64 {
        UInt
    } else {
        dst
    };
    match (src, dst) {
        // NumPy rounds these to single precision first.
        (LongDouble, Half) => Numeric::<numcast::LongDouble, f16>::boxed(),
        (CLongDouble, Half) => Numeric::<numcast::CLongDouble, f16>::boxed(),
        (CFloat, Bool) if !aligned => Numeric::<Unaligned<c64>, numcast::Bool>::boxed(),
        (CFloat, UInt) if !aligned => Numeric::<Unaligned<c64>, u32>::boxed(),
        (CDouble | CLongDouble, Bool) if !aligned && src.itemsize() == size_of::<c128>() => {
            Numeric::<Unaligned<c128>, numcast::Bool>::boxed()
        }
        (CDouble | CLongDouble, UInt) if !aligned && src.itemsize() == size_of::<c128>() => {
            Numeric::<Unaligned<c128>, u32>::boxed()
        }
        _ => with_types!(src, dst, S, D => Numeric::<S, D>::boxed()),
    }
}

/// Expands `$body` with `$S` and `$D` bound to the types that represent two numeric type
/// numbers.
macro_rules! with_types {
    ($src:expr, $dst:expr, $S:ident, $D:ident => $body:expr) => {
        with_types!(@one $src, $S => with_types!(@one $dst, $D => $body))
    };
    (@one $num:expr, $T:ident => $body:expr) => {
        if $num == $crate::dtype::TypeNum::Bool {
            type $T = $crate::transfer::numcast::Bool;
            $body
        } else {
            $crate::match_numeric!($num, $T => $body, _ => unreachable!("a numeric dtype"))
        }
    };
}
pub(super) use with_types;

/// Converts numbers of any alignment in native byte order.
struct Numeric<S, D>(PhantomData<fn(S) -> D>);

impl<S: Element + CastTo<D>, D: Element> Numeric<S, D> {
    fn boxed() -> Box<dyn Transfer> {
        Box::new(Numeric::<S, D>(PhantomData))
    }
}

impl<S: Element + CastTo<D>, D: Element> Transfer for Numeric<S, D> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (from, to) = (size_of::<S>(), size_of::<D>());
        let is_disjoint = || are_disjoint((src, ss, from), (dst, ds, to), n);
        // SAFETY: the caller vouches for both runs.
        unsafe {
            if ss == from as isize && ds == to as isize {
                // Elements of the same size may also replace those that have been read.
                if from == to && dst.addr() <= src.addr() || is_disjoint() {
                    numcast::cast_adjacent::<S, D>(src.cast(), dst.cast(), n);
                    return Ok(());
                }
            } else if ss == 0 && n >= MIN_FILL && is_disjoint() {
                fill::<D>(src.cast::<S>().read_unaligned().cast_to(), dst, ds, n);
                return Ok(());
            }
            for i in 0..n as isize {
                let value = src.offset(i * ss).cast::<S>().read_unaligned();
                dst.offset(i * ds)
                    .cast::<D>()
                    .write_unaligned(value.cast_to());
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        // NumPy looks for floating point errors even if there cannot be any. This matters for
        // structured dtypes: then it also finds those of the casts of other fields that it
        // would not look for otherwise.
        LoopFlags::UNALIGNED_OK
    }
}

/// Runs a loop for aligned data in native byte order on other data, a block at a time
/// (`_strided_to_strided_multistep_cast`). Elements have at most 32 bytes.
pub(super) struct ThroughNative {
    pub(super) inner: Box<dyn Transfer>,
    pub(super) src_size: usize,
    pub(super) dst_size: usize,
    /// See [`swap_unit`].
    pub(super) src_swap: usize,
    pub(super) dst_swap: usize,
}

/// Room for a block of elements.
type Buffer = [u128; BLOCK * 2];

impl Transfer for ThroughNative {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut from = MaybeUninit::<Buffer>::uninit();
        let mut to = MaybeUninit::<Buffer>::uninit();
        let any_alignment = self.inner.flags().contains(LoopFlags::UNALIGNED_OK);
        let step = |size, swap| (swap != 1 || !any_alignment).then(|| copy_swapped(size, swap));
        let before = step(self.src_size, self.src_swap);
        let after = step(self.dst_size, self.dst_swap);
        for start in (0..n).step_by(BLOCK) {
            let count = BLOCK.min(n - start);
            // SAFETY: the buffers have room for `BLOCK` elements of at most 32 bytes; the
            // caller vouches for the runs.
            unsafe {
                let mut src = (src.offset(start as isize * ss), ss);
                let dst = (dst.offset(start as isize * ds), ds);
                if let Some(copy) = &before {
                    let buffer = (from.as_mut_ptr().cast::<u8>(), self.src_size as isize);
                    copy.run(src.0, src.1, buffer.0, buffer.1, count)?;
                    src = (buffer.0, buffer.1);
                }
                if let Some(copy) = &after {
                    let buffer = (to.as_mut_ptr().cast::<u8>(), self.dst_size as isize);
                    self.inner.run(src.0, src.1, buffer.0, buffer.1, count)?;
                    copy.run(buffer.0, buffer.1, dst.0, dst.1, count)?;
                } else {
                    self.inner.run(src.0, src.1, dst.0, dst.1, count)?;
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.inner.flags() | LoopFlags::UNALIGNED_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{ByteOrderChange, DType};

    fn numbers() -> impl Iterator<Item = TypeNum> {
        TypeNum::ALL.into_iter().filter(|num| num.is_numeric())
    }

    /// Converts a run that starts at `src` and gives the elements of the result.
    fn cast(request: Request<'_>, src: *const u8, ss: isize, n: usize, step: isize) -> Vec<u8> {
        let size = request.dst.itemsize() as isize;
        // Unaligned, and with room between the elements.
        let mut out = vec![0xaa; 1 + n * (step.abs() * size) as usize];
        let start = if step < 0 {
            (1 - n as isize) * step * size
        } else {
            0
        };
        let transfer = find(&request).unwrap();
        // SAFETY: the tests pass valid runs, and `out` has room for theirs.
        unsafe {
            let dst = out.as_mut_ptr().offset(1 + start);
            transfer.run(src, ss, dst, step * size, n).unwrap();
        }
        let elements = (0..n as isize).flat_map(|i| {
            let at = (1 + start + i * step * size) as usize;
            out[at..at + size as usize].to_vec()
        });
        elements.collect()
    }

    #[test]
    fn all_ways_give_the_same() {
        const N: usize = 300;
        let ints: Vec<i64> = (0..N as i64).map(|i| i * 7 % 128).collect();
        let long = DType::of::<i64>();
        let orders = [ByteOrderChange::Little, ByteOrderChange::Big];
        for from in numbers() {
            for order in orders {
                let src = DType::builtin(from).new_byteorder(order);
                let request = Request::new(&long, &src);
                let data = cast(request, ints.as_ptr().cast(), 8, N, 1);
                let size = src.itemsize() as isize;
                for (to, order) in numbers().flat_map(|to| orders.map(|order| (to, order))) {
                    let dst = DType::builtin(to).new_byteorder(order);
                    let request = Request::new(&src, &dst);
                    let whole = cast(request, data.as_ptr(), size, N, 1);
                    let ones: Vec<u8> = (0..N)
                        .flat_map(|i| cast(request, &raw const data[i * size as usize], size, 1, 1))
                        .collect();
                    assert_eq!(whole, ones, "{src:?} {dst:?}");
                    let apart = cast(request, data.as_ptr(), size, N, 3);
                    assert_eq!(whole, apart, "{src:?} {dst:?}");
                    // Every other element, from the end.
                    let last = &raw const data[(N - 1) * size as usize];
                    let some = cast(request, last, -2 * size, N / 2, -1);
                    let expected: Vec<u8> = (0..N / 2)
                        .flat_map(|i| {
                            let at = (N - 1 - 2 * i) * dst.itemsize();
                            whole[at..at + dst.itemsize()].to_vec()
                        })
                        .collect();
                    assert_eq!(some, expected, "{src:?} {dst:?}");
                    // The first one everywhere.
                    let first = cast(request, data.as_ptr(), 0, N, 1);
                    assert_eq!(first, whole[..dst.itemsize()].repeat(N), "{src:?} {dst:?}");
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn complex_numbers_out_of_range() {
        // np.full(n, 5e9, src).astype("u4") has zeros as far as it is done with vectors.
        fn zeros<S: Element + CastTo<u32>>(value: S, aligned: bool, n: usize) -> usize {
            let (src, dst) = (DType::of::<S>(), DType::of::<u32>());
            let request = Request {
                aligned,
                ..Request::new(&src, &dst)
            };
            let data = vec![value; n];
            let out = cast(request, data.as_ptr().cast(), size_of::<S>() as isize, n, 1);
            let is_zero = |item: &[u8]| match u32::from_ne_bytes(item.try_into().unwrap()) {
                0 => true,
                705_032_704 => false,
                other => panic!("{other}"),
            };
            let count = out.chunks(4).take_while(|item| is_zero(item)).count();
            assert!(!out.chunks(4).skip(count).any(is_zero));
            count
        }
        for (n, singles, doubles) in [(4, 0, 0), (5, 4, 0), (6, 4, 4), (9, 8, 8), (12, 8, 8)] {
            assert_eq!(zeros(c64 { re: 5e9, im: 0.0 }, true, n), singles);
            assert_eq!(zeros(c128 { re: 5e9, im: 0.0 }, true, n), doubles);
            assert_eq!(zeros(c64 { re: 5e9, im: 0.0 }, false, n), 0);
            assert_eq!(zeros(c128 { re: 5e9, im: 0.0 }, false, n), 0);
            assert_eq!(zeros(5e9f64, false, n), n / 4 * 4);
        }
    }
}
