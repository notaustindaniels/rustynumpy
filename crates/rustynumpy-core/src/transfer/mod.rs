//! Moving elements between strided memory of any two dtypes.
//!
//! [`find`] picks a [`Transfer`] for a pair of dtypes, which converts runs of equally spaced
//! elements. The functions in `assign` apply transfers to whole arrays, with broadcasting,
//! masks and overlap handling.
//!
//! Ported from `multiarray/dtype_transfer.c`, `multiarray/lowlevel_strided_loops.c.src`,
//! `multiarray/convert_datatype.c`, `multiarray/array_assign_*.c`, and the casts of
//! `multiarray/arraytypes.c.src`.

mod assign;
mod copy;
mod datetime;
mod half;
pub mod numcast;
mod numeric;
mod object;
mod same_value;
mod steps;
mod strtod;
mod swap;
mod text;
mod user;
mod void;
mod vstring;

pub use assign::{
    assign_array, assign_scalar, assign_zero, cast_element, cast_raw_arrays, check_cast,
    check_scalar_cast, check_writeable, copy_as_flat, copy_element, fill_with_object,
    invalid_cast_error, is_copy_aligned, is_same_view, repeat_scalar, to_new,
};
pub use copy::swap_bytes;
pub(crate) use datetime::describe_error;
pub use swap::swap_in_place;
pub(crate) use swap::swap_run;
pub(crate) use text::undecodable;

use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::bit_flags;
use numeric::{ThroughNative, numeric};

/// How many elements NumPy converts at once if that takes several steps
/// (`NPY_LOWLEVEL_BUFFER_BLOCKSIZE`). What has been written when an error occurs, and how
/// overlapping runs are converted, depends on it.
const BLOCK: usize = 128;

bit_flags! {
    /// What a strided loop needs from its caller (`NPY_ARRAYMETHOD_FLAGS`).
    LoopFlags: u32 {
        /// Uses the host's objects: keep its interpreter lock.
        NEEDS_HOST = 0x1;
        /// Raises no meaningful floating point flags: skip the check.
        NO_FP_ERRORS = 0x2;
        /// Works on unaligned data.
        UNALIGNED_OK = 0x4;
        /// The result of a reduction does not depend on the order.
        REORDERABLE = 0x8;
        /// Inputs may be cast to the loop's dtypes whatever the casting rule
        /// says. Set for the boolean loops of `logical_and` and friends, where
        /// that cast is what defines the truth value.
        FORCE_CAST_INPUTS = 0x10;
        /// An error does not end the iteration that calls the loop: the other elements
        /// are computed as well, and the last error is raised in the end. All that the
        /// older loops of NumPy can do is to leave an exception behind, which nobody
        /// looks for before.
        DEFERS_ERRORS = 0x20;
    }
}

/// A one-dimensional copy or cast from one dtype to another.
///
/// Destination elements must be valid or zeroed before the call, because what they own is
/// released when they are overwritten.
pub trait Transfer: Send + Sync {
    /// Converts `n` elements, one after the other. This order can be relied on if the runs
    /// overlap, except where NumPy converts a block of elements at a time.
    ///
    /// # Safety
    /// Both runs must be valid for the dtypes the transfer was made for, and aligned if it
    /// was requested for aligned data.
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()>;

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS
    }
}

/// What [`find`] needs to know.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub src: &'a DType,
    pub dst: &'a DType,
    /// Whether both sides are aligned according to [`is_copy_aligned`].
    pub aligned: bool,
    /// Strides if they are the same for every call. This is a hint that no loop makes use of so
    /// far, because all of them look at the strides of the run.
    pub src_stride: Option<isize>,
    pub dst_stride: Option<isize>,
    /// Fail if a number does not have the same value afterwards (`casting="same_value"`).
    pub same_value: bool,
}

impl<'a> Request<'a> {
    pub fn new(src: &'a DType, dst: &'a DType) -> Request<'a> {
        Request {
            src,
            dst,
            aligned: false,
            src_stride: None,
            dst_stride: None,
            same_value: false,
        }
    }
}

/// Finds the loop that converts between two dtypes (`PyArray_GetDTypeTransferFunction`).
/// Whether the cast is *allowed* is the caller's business.
///
/// This warns about casts from complex to real numbers.
pub fn find(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let (src, dst) = (request.src.num(), request.dst.num());
    if src.is_numeric() && dst.is_numeric() {
        return numeric::find(request);
    }
    let either = |test: fn(TypeNum) -> bool| test(src) || test(dst);
    if either(|num| num == TypeNum::Object) {
        return Ok(object::find(request));
    }
    if either(TypeNum::is_user) && !either(|num| num == TypeNum::Void) {
        return user::find(request);
    }
    let found = if either(|num| num == TypeNum::VString) {
        vstring::find(request)?
    } else if either(|num| num == TypeNum::Void) {
        Some(void::find(request)?)
    } else if either(TypeNum::is_datetime) {
        datetime::find(request)?
    } else {
        Some(text::find(request))
    };
    found.ok_or_else(|| cannot_cast(request.src, request.dst))
}

/// The error for dtypes that cannot be cast, such as structs with different numbers of
/// fields.
#[cold]
fn cannot_cast(src: &DType, dst: &DType) -> Error {
    Error::type_(format!("Cannot cast array data from {src:?} to {dst:?}."))
}

/// Calls `f(start, len)` for every run of true mask values.
///
/// # Safety
/// The mask must be readable for `n` elements.
pub unsafe fn for_true_runs(
    mask: *const u8,
    stride: isize,
    n: usize,
    mut f: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    /// The number of elements from `i` on whose truth value is `expected`.
    unsafe fn count(
        mask: *const u8,
        stride: isize,
        mut i: usize,
        n: usize,
        expected: bool,
    ) -> usize {
        let start = i;
        // SAFETY: guaranteed by the caller, `i` stays below `n`.
        unsafe {
            if stride == 1 {
                // Eight at once.
                while i + 8 <= n {
                    let bytes = mask.add(i).cast::<u64>().read_unaligned();
                    // Bits that are set for each zero, and maybe for ones above the first.
                    let zeros =
                        bytes.wrapping_sub(0x0101_0101_0101_0101) & !bytes & 0x8080_8080_8080_8080;
                    if if expected { zeros != 0 } else { bytes != 0 } {
                        break;
                    }
                    i += 8;
                }
            }
            while i < n && (*mask.offset(i as isize * stride) != 0) == expected {
                i += 1;
            }
        }
        i - start
    }
    let mut i = 0;
    loop {
        // SAFETY: guaranteed by the caller.
        i += unsafe { count(mask, stride, i, n, false) };
        if i >= n {
            return Ok(());
        }
        // SAFETY: as above.
        let len = unsafe { count(mask, stride, i, n, true) };
        f(i, len)?;
        i += len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::LONG_IS_64;

    /// `np.array([(np.nan, x)], "e, " + src).astype("S3, " + dst)` warns about an invalid value,
    /// which comes from the first field, if NumPy looks for errors because of the second one.
    #[test]
    fn checks_for_floating_point_errors() {
        let twins = if LONG_IS_64 { ["q", "l"] } else { ["i", "l"] };
        for (src, targets, expected) in [
            ("i4", "i8 V4 V5 ? u4 M8[s] m8[s] f4", true),
            ("i4", "i4 >i4 S3 U3 O", false),
            ("M8[s]", "m8[s] S30 U30", true),
            ("M8[s]", "M8[ms] M8[s] >M8[s]", false),
            ("m8[s]", "i8 S30 M8[s]", true),
            ("V4", "f4 S4", true),
            ("V4", "V8 V4", false),
            ("S4", "V4 i8 M8[s] m8[s]", true),
            ("S4", "S8 U4", false),
            ("U4", "V4 V16 c16 M8[s]", true),
            ("U4", "S4 U1", false),
            ("?", "i1", true),
            (twins[0], twins[1], false),
            ("l", "L", true),
        ] {
            let src = DType::parse(src).unwrap();
            for dst in targets.split(' ') {
                let dst = DType::parse(dst).unwrap();
                let flags = find(&Request::new(&src, &dst)).unwrap().flags();
                let checks = !flags.contains(LoopFlags::NO_FP_ERRORS);
                assert_eq!(checks, expected, "{src} to {dst}");
            }
        }
    }

    #[test]
    fn runs_of_masks() {
        let mask: Vec<u8> = (0..100)
            .map(|i| if i % 37 < 20 || i > 90 { 1 + i } else { 0 })
            .collect();
        for step in [1, 2, 3] {
            for start in 0..12 {
                let n = (mask.len() - start).div_ceil(step);
                let mut found = vec![false; n];
                // SAFETY: within the mask.
                unsafe {
                    for_true_runs(mask.as_ptr().add(start), step as isize, n, |at, len| {
                        assert!(len > 0 && !found[at.saturating_sub(1)]);
                        found[at..at + len].fill(true);
                        Ok(())
                    })
                    .unwrap();
                }
                let expected: Vec<bool> = mask[start..]
                    .iter()
                    .step_by(step)
                    .map(|&m| m != 0)
                    .collect();
                assert_eq!(found, expected);
            }
        }
    }
}
