//! Kernels for dtypes with fields, subarrays and plain `void` (`dtype_transfer.c`:
//! `get_fields_transfer_function`, `get_subarray_transfer_function`).

use smallvec::SmallVec;

use super::super::numeric::normalize_bool;
use super::super::steps::{BLOCK, chain, swap_loop, swap_unit};
use super::super::strings::{checked_copy, pad_loop, void_to_number};
use super::super::{
    CastFlags, CastLoop, CastOpts, Place, cast_info, clear_elements, copy_loop, kernel,
    no_cast_error,
};
use crate::dtype::{DType, ExtKind, Field, TypeNum};
use crate::error::{ErrorKind, Result};
use crate::object::{clone_elements, release_elements};
use crate::{bail, err};

/// See [`super::super::get_cast`].
pub(in super::super) fn cast_loop(
    from: &DType,
    to: &DType,
    opts: CastOpts,
    place: Place,
) -> Result<CastLoop> {
    // Fields without a conversion make one of the whole dtypes impossible.
    find_loop(from, to, opts, place).map_err(|e| match cast_info(from, to) {
        Ok(None) if e.kind() == ErrorKind::Type => no_cast_error(from, to),
        _ => e,
    })
}

fn find_loop(from: &DType, to: &DType, opts: CastOpts, place: Place) -> Result<CastLoop> {
    // Bytes between the fields stay as they are, except for the padding of aligned fields.
    if from.is_equivalent(to) && !to.is_refcounted() && !from.has_holes() && !to.has_holes() {
        return Ok(copy_loop(to.itemsize()));
    }
    let (kernel, in_place) = match (from.ext_kind(), to.ext_kind()) {
        (ExtKind::Struct { fields: a, .. }, ExtKind::Struct { fields: b, .. }) => {
            if a.len() != b.len() {
                return Err(no_cast_error(from, to));
            }
            fields_loop(a.iter().map(as_part).zip(b.iter().map(as_part)), opts)?
        }
        (ExtKind::Struct { fields, .. }, _) => {
            let [field] = &fields[..] else {
                return Err(no_cast_error(from, to));
            };
            fields_loop([(as_part(field), (to, 0))].into_iter(), opts)?
        }
        // The value goes into all fields.
        (_, ExtKind::Struct { fields, .. }) => {
            fields_loop(fields.iter().map(|f| ((from, 0), as_part(f))), opts)?
        }
        (ExtKind::SubArray { .. }, _) | (_, ExtKind::SubArray { .. }) => {
            subarray_loop(from, to, opts, place)?
        }
        _ => return plain_void_loop(from, to, place),
    };
    let size = to.itemsize();
    Ok(if in_place || from.itemsize() != size { kernel } else { through_copy(kernel, from) })
}

/// A dtype and its offset in the structure.
type Part<'a> = (&'a DType, usize);

fn as_part(field: &Field) -> Part<'_> {
    (&field.dtype, field.offset)
}

/// Does every conversion write only what it alone reads, if both elements are in the same
/// place?
fn works_in_place(pairs: &[(Part, Part)]) -> bool {
    let mut parts: SmallVec<[(usize, usize); 8]> = SmallVec::new();
    for &((from, from_offset), (to, to_offset)) in pairs {
        if from.itemsize() != to.itemsize() || from_offset != to_offset {
            return false;
        }
        parts.push((from_offset, from_offset + from.itemsize()));
    }
    parts.sort_unstable();
    parts.windows(2).all(|w| w[0].1 <= w[1].0)
}

struct FieldCast {
    from: usize,
    to: usize,
    kernel: CastLoop,
}

/// Convert one field after the other, block by block. Also tells if that works in place.
fn fields_loop<'a>(
    pairs: impl Iterator<Item = (Part<'a>, Part<'a>)>,
    opts: CastOpts,
) -> Result<(CastLoop, bool)> {
    let mut casts: SmallVec<[FieldCast; 4]> = SmallVec::new();
    let mut flags = CastFlags::all();
    let pairs: SmallVec<[(Part, Part); 4]> = pairs.collect();
    for (from, to) in &pairs {
        let kernel = kernel(from.0, to.0, opts, Place::Structure)?;
        flags &= kernel.flags;
        casts.push(FieldCast { from: from.1, to: to.1, kernel });
    }
    let mut kernel = CastLoop::from_closure(move |mut src, ss, mut dst, ds, mut n| {
        while n > 0 {
            let len = n.min(BLOCK);
            for f in &casts {
                // SAFETY: fields lie within the elements, of which there are `n` according to
                // the caller.
                unsafe { f.kernel.call(src.add(f.from), ss, dst.add(f.to), ds, len)? };
            }
            src = src.wrapping_offset(len as isize * ss);
            dst = dst.wrapping_offset(len as isize * ds);
            n -= len;
        }
        Ok(())
    });
    kernel.flags = flags;
    Ok((kernel, works_in_place(&pairs)))
}

/// A kernel that may write parts of an element before it has read others, made safe for
/// elements that are converted where they are.
fn through_copy(kernel: CastLoop, from: &DType) -> CastLoop {
    let flags = kernel.flags;
    let from = from.clone();
    let mut guarded = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        if !std::ptr::eq(src, dst) || n == 0 {
            // SAFETY: guaranteed by the caller.
            return unsafe { kernel.call(src, ss, dst, ds, n) };
        }
        let size = from.itemsize();
        let mut copy: SmallVec<[u128; 4]> = SmallVec::from_elem(0, size.div_ceil(16));
        let copy = copy.as_mut_ptr() as *mut u8;
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` valid elements. The copy has its own
            // references, so that they outlive those that the kernel overwrites.
            unsafe {
                std::ptr::copy_nonoverlapping(src.wrapping_offset(i * ss), copy, size);
                clone_elements(copy, &from, 1);
                let result = kernel.call(copy, 0, dst.wrapping_offset(i * ds), 0, 1);
                release_elements(copy, &from, 1);
                result?;
            }
        }
        Ok(())
    });
    guarded.flags = flags;
    guarded
}

/// Elements that follow each other in both subarrays.
struct Run {
    /// Position in the source, `None` for elements that it does not have.
    from: Option<usize>,
    count: usize,
}

/// Which elements of a subarray of shape `from` go into one of shape `to`. Shapes are
/// compared from their last dimensions. Dimensions of length one are repeated; all others
/// need not fit: what the source has too much is ignored.
fn broadcast_runs(from: &[usize], to: &[usize]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let to_len = to.iter().product();
    if from.contains(&0) {
        // The other dimensions can be of any length.
        runs.push(Run { from: None, count: to_len });
        return runs;
    }
    for at in 0..to_len {
        let mut rest = at;
        let mut factor = 1;
        let mut position = Some(0);
        for i in 1..=from.len().max(to.len()) {
            let mut coord = 0;
            if let Some(axis) = to.len().checked_sub(i) {
                coord = rest % to[axis];
                rest /= to[axis];
            }
            let Some(axis) = from.len().checked_sub(i) else { continue };
            let len = from[axis];
            if len == 1 {
                continue;
            }
            if coord >= len {
                position = None;
                break;
            }
            position = position.map(|p| p + factor * coord);
            factor *= len;
        }
        match (runs.last_mut(), position) {
            (Some(run @ Run { from: None, .. }), None) => run.count += 1,
            (Some(Run { from: Some(start), count }), Some(p)) if p == *start + *count => {
                *count += 1;
            }
            _ => runs.push(Run { from: position, count: 1 }),
        }
    }
    runs
}

/// Also tells if the conversion works in place.
fn subarray_loop(
    from: &DType,
    to: &DType,
    opts: CastOpts,
    place: Place,
) -> Result<(CastLoop, bool)> {
    let shape = |dtype: &DType| dtype.subarray_parts().map(|(_, s)| s.to_vec()).unwrap_or_default();
    let (from_shape, to_shape) = (shape(from), shape(to));
    // `DType::subarray` makes sure that this does not overflow.
    let (from_len, to_len): (usize, usize) =
        (from_shape.iter().product(), to_shape.iter().product());
    let (from_base, to_base) = (from.base(), to.base());
    let (from_size, to_size) = (from_base.itemsize(), to_base.itemsize());
    let kernel = kernel(from_base, to_base, opts, place)?;
    let flags = kernel.flags;
    let strides = (from_size as isize, to_size as isize);

    let one_to_one = from_shape == to_shape || from_len == 1 && to_len == 1;
    if one_to_one && to_len == 1 {
        return Ok((kernel, from_size == to_size));
    }
    let mut whole = if one_to_one || from_len == 1 {
        let from_stride = if one_to_one { strides.0 } else { 0 };
        CastLoop::from_closure(move |src, ss, dst, ds, n| {
            for i in 0..n as isize {
                let (s, d) = (src.wrapping_offset(i * ss), dst.wrapping_offset(i * ds));
                // SAFETY: each element consists of a subarray of this length.
                unsafe { kernel.call(s, from_stride, d, strides.1, to_len)? };
            }
            Ok(())
        })
    } else {
        let runs = broadcast_runs(&from_shape, &to_shape);
        let to_base = to_base.clone();
        CastLoop::from_closure(move |src, ss, dst, ds, n| {
            for i in 0..n as isize {
                let s = src.wrapping_offset(i * ss);
                let mut d = dst.wrapping_offset(i * ds);
                for run in &runs {
                    // SAFETY: the runs cover the target, and stay within the source.
                    unsafe {
                        if let Some(start) = run.from {
                            let s = s.add(start * from_size);
                            kernel.call(s, strides.0, d, strides.1, run.count)?;
                        } else {
                            clear_elements(d, &to_base, run.count);
                        }
                        d = d.add(run.count * to_size);
                    }
                }
            }
            Ok(())
        })
    };
    whole.flags = flags;
    Ok((whole, one_to_one && from_size == to_size))
}

/// One side is plain `void`, the other one is neither a structure nor a subarray. NumPy
/// makes a scalar of each element and stores that.
fn plain_void_loop(from: &DType, to: &DType, place: Place) -> Result<CastLoop> {
    if from.num() == TypeNum::User || to.num() == TypeNum::User {
        bail!(Value, "No cast function available.");
    }
    if to.num() == TypeNum::Void {
        // The bytes of the scalar, which has native byte order.
        let bytes = match from.num() {
            TypeNum::Bool => normalize_bool(),
            TypeNum::Unicode => checked_copy(from),
            _ if from.is_swapped() => swap_loop(from.itemsize(), swap_unit(from)),
            _ => copy_loop(from.itemsize()),
        };
        return Ok(cut_or_pad(bytes, from.itemsize(), to.itemsize()));
    }
    let failing = |message: &'static str| {
        CastLoop::from_closure(move |_, _, _, _, n| match n {
            0 => Ok(()),
            _ => Err(err!(Value, "{message}")),
        })
    };
    Ok(match to.num() {
        n if n.is_number() => void_to_number(from, to, place),
        TypeNum::String | TypeNum::Unicode => failing("setting an array element with a sequence"),
        TypeNum::DateTime => failing("Could not convert object to NumPy datetime"),
        TypeNum::TimeDelta => failing("Could not convert object to NumPy timedelta"),
        _ => return Err(no_cast_error(from, to)),
    })
}

/// `kernel` for elements of `from` bytes, of which the target keeps the first `to` ones, or
/// all followed by zeros.
fn cut_or_pad(kernel: CastLoop, from: usize, to: usize) -> CastLoop {
    if from <= to {
        return pad_loop(kernel, from, to);
    }
    chain(kernel, from, copy_loop(to))
}
