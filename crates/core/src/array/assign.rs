//! Assignment between arrays (`array_assign_array.c`, `array_assign_scalar.c`,
//! `PyArray_CopyObject`, `PyArray_Pack`).

use smallvec::SmallVec;

use super::NdArray;
use crate::args::{Casting, Order, Strides, fmt_shape};
use crate::cast::{self, CastLoop, CastOpts};
use crate::create::store_weak;
use crate::dtype::{DType, TypeNum, can_cast_dtypes};
use crate::error::{Error, Result};
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};

impl NdArray {
    /// `self[...] = src` with broadcasting and unchecked ("unsafe") casting.
    ///
    /// If the two share memory, the result is that of assigning a copy. As in NumPy,
    /// the only exception are overlapping one-dimensional views whose strides have
    /// the same sign but different lengths.
    pub fn assign(&self, src: &NdArray) -> Result<()> {
        assign_with(self, src, Casting::Unsafe, None)
    }

    /// `self[...] = value`. Plain numbers must fit the dtype.
    pub fn assign_operand(&self, value: &Operand) -> Result<()> {
        match value {
            Operand::Array(a) => self.assign(a),
            Operand::Weak(w) => {
                self.require_writeable("assignment destination")?;
                if self.ndim() == 0 && self.dtype.subarray_parts().is_none() {
                    // SAFETY: the only element of a writeable array.
                    return unsafe { store_weak(w, &self.dtype, self.data) };
                }
                self.assign(&w.to_array(&self.dtype)?)
            }
        }
    }
}

/// Fails unless `casting` permits the conversion of `from` to `to`. A size that
/// `to` leaves open is taken to fit.
pub(crate) fn require_cast(
    from: &DType,
    to: &DType,
    casting: Casting,
    is_scalar: bool,
) -> Result<()> {
    if casting != Casting::SameValue && from.is_same(to) {
        return Ok(());
    }
    if can_cast(from, to, casting) {
        Ok(())
    } else {
        Err(cast::cast_error(from, to, casting, is_scalar))
    }
}

/// [`require_cast`] for the conversion of an operand to the common dtype of several. That can be
/// `complex128` for `longdouble`.
pub(crate) fn require_common_cast(a: &NdArray, dtype: &DType) -> Result<()> {
    if can_cast_dtypes(&a.dtype, dtype, Casting::Safe) {
        return Ok(());
    }
    require_cast(&a.dtype, dtype, Casting::Safe, a.ndim() == 0)
}

/// `PyArray_CanCastTypeTo`: does the rule permit the conversion? A conversion
/// that does not exist is no error but not permitted.
pub(crate) fn can_cast(from: &DType, to: &DType, casting: Casting) -> bool {
    let long = (is_long(from), is_long(to));
    match casting {
        Casting::No | Casting::Equiv if long.0 != long.1 => return false,
        Casting::Safe if long == (true, false) && to.num().is_number() => return false,
        _ => {}
    }
    can_cast_dtypes(from, to, casting)
}

/// `longdouble` or `clongdouble`. As in NumPy on Linux, they do not count as
/// `float64` and `complex128`, although they have the same precision here.
pub(super) fn is_long(dtype: &DType) -> bool {
    matches!(dtype.num(), TypeNum::LongDouble | TypeNum::CLongDouble)
}

/// `dst[mask] = src` as `np.copyto` does it: both are broadcast to `dst`.
/// `mask` must be a bool array.
pub(crate) fn assign_with(
    dst: &NdArray,
    src: &NdArray,
    casting: Casting,
    mask: Option<&NdArray>,
) -> Result<()> {
    debug_assert!(mask.is_none_or(|m| m.dtype.num().is_bool()));
    if src.ndim() == 0 {
        return assign_scalar(dst, src, casting, mask);
    }
    // After `a[i] += x` the result of `a[i]` is assigned to itself.
    if src.data == dst.data
        && src.shape == dst.shape
        && src.strides == dst.strides
        && src.dtype.is_same(&dst.dtype)
    {
        return Ok(());
    }
    dst.require_writeable("assignment destination")?;
    if mask.is_none() && casting != Casting::SameValue && is_same_block(src, dst) {
        // SAFETY: both are `nbytes` long without gaps, and may overlap in any way.
        unsafe { std::ptr::copy(src.data, dst.data, dst.nbytes()) };
        return Ok(());
    }
    require_cast(&src.dtype, &dst.dtype, casting, false)?;

    let overlap = may_overlap(src, dst);
    let copied;
    let mut src = src;
    // Equal directions along one axis need no copy, only the right order.
    let ordered = dst.ndim() == 1
        && dst.strides[0].signum() * src.strides[src.ndim() - 1].signum() >= 0
        && !dst.dtype.has_fields();
    if overlap && dst.ndim() > 0 && !ordered {
        // SAFETY: `assign` writes every element.
        copied = unsafe { dst.uninit_like(None, &dst.dtype, Order::K)? };
        copied.assign(src)?;
        src = &copied;
    }
    let src_st = broadcast_source(dst, src)?;
    let mask = match mask {
        Some(m) if m.ndim() == 0 => {
            if unsafe { *m.data == 0 } {
                return Ok(());
            }
            None
        }
        m => m,
    };
    let mask = broadcast_mask(dst, mask)?;
    let opts = CastOpts { same_value: casting == Casting::SameValue };
    let kernel = cast::get_cast(&src.dtype, &dst.dtype, opts)?;
    kernel.checked(|| {
        if overlap && ordered {
            return assign_in_order(dst, src, src_st[0], mask, &kernel);
        }
        run(dst, src.data, &src_st, &src.dtype, mask, &kernel)
    })
}

/// Do the two arrays hold elements of one plain dtype at the same places of a block
/// without gaps? Structured elements do not count, because their padding is not copied.
fn is_same_block(a: &NdArray, b: &NdArray) -> bool {
    a.dtype.is_same(&b.dtype)
        && a.dtype.num() != TypeNum::Void
        && !a.dtype.is_refcounted()
        && a.shape == b.shape
        && (a.is_c_contiguous() && b.is_c_contiguous()
            || a.is_f_contiguous() && b.is_f_contiguous())
}

/// `PyArray_AssignRawScalar` for the element of the 0-d array `src`.
fn assign_scalar(
    dst: &NdArray,
    src: &NdArray,
    casting: Casting,
    mask: Option<&NdArray>,
) -> Result<()> {
    dst.require_writeable("assignment destination")?;
    require_cast(&src.dtype, &dst.dtype, casting, true)?;
    let opts = CastOpts { same_value: casting == Casting::SameValue };
    if dst.ndim() == 0 && mask.is_none() {
        if src.data == dst.data && src.dtype.is_same(&dst.dtype) {
            return Ok(());
        }
        if may_overlap(src, dst) {
            return assign_scalar(dst, &src.detached()?, casting, None);
        }
        let kernel = cast::get_cast(&src.dtype, &dst.dtype, opts)?;
        // SAFETY: two single elements that do not overlap.
        return kernel.checked(|| unsafe { kernel.call(src.data, 0, dst.data, 0, 1) });
    }
    // Convert once, and detach the value from memory that is about to change.
    let equivalent = cast::equiv_types(&dst.dtype, &src.dtype);
    let converted;
    let mut src = src;
    if dst.size() > 1 && !equivalent && !dst.dtype.is_refcounted() {
        converted = src.detached_as(&dst.dtype, opts)?;
        src = &converted;
    } else if may_overlap(src, dst) {
        converted = src.detached()?;
        src = &converted;
    }
    let mask = broadcast_mask(dst, mask)?;
    let kernel = cast::get_cast(&src.dtype, &dst.dtype, opts)?;
    let still: Strides = Strides::from_elem(0, dst.ndim());
    kernel.checked(|| run(dst, src.data, &still, &src.dtype, mask, &kernel))
}

impl NdArray {
    /// Copy of a zero-dimensional array that keeps its dtype as it is, even if
    /// that is a subarray.
    fn detached(&self) -> Result<NdArray> {
        self.detached_as(&self.dtype, CastOpts::default())
    }

    fn detached_as(&self, dtype: &DType, opts: CastOpts) -> Result<NdArray> {
        let block = NdArray::zeros((), dtype)?;
        // SAFETY: `block` was made for one element of `dtype`; a subarray has
        // become dimensions of it, which this handle undoes.
        let out = unsafe {
            block.view_raw(block.data, dtype.clone(), Default::default(), Default::default())
        };
        let kernel = cast::get_cast(&self.dtype, dtype, opts)?;
        // SAFETY: two single elements in different blocks.
        kernel.checked(|| unsafe { kernel.call(self.data, 0, out.data, 0, 1) })?;
        Ok(out)
    }
}

/// Strides of `src` broadcast to `dst`, ignoring surplus leading ones.
fn broadcast_source(dst: &NdArray, src: &NdArray) -> Result<Strides> {
    let surplus = src.ndim().saturating_sub(dst.ndim());
    let ones = src.shape.iter().take(surplus).take_while(|&&n| n == 1).count();
    broadcast(dst, &src.shape[ones..], &src.strides[ones..], "input array")
}

type Mask = (*mut u8, Strides);

fn broadcast_mask(dst: &NdArray, mask: Option<&NdArray>) -> Result<Option<Mask>> {
    let Some(m) = mask else { return Ok(None) };
    Ok(Some((m.data, broadcast(dst, &m.shape, &m.strides, "where mask")?)))
}

fn broadcast(dst: &NdArray, shape: &[usize], strides: &[isize], what: &str) -> Result<Strides> {
    let mut out: Strides = Strides::from_elem(0, dst.ndim());
    let fits = dst.ndim().checked_sub(shape.len()).is_some_and(|lead| {
        shape.iter().zip(strides).enumerate().all(|(i, (&n, &s))| {
            out[lead + i] = if n == 1 { 0 } else { s };
            n == 1 || n == dst.shape[lead + i]
        })
    });
    if fits {
        return Ok(out);
    }
    Err(Error::value(format!(
        "could not broadcast {what} from shape {} into shape {}",
        fmt_shape(shape),
        fmt_shape(&dst.shape)
    )))
}

/// Can the two arrays have a byte in common, judging by their extents?
pub(crate) fn may_overlap(a: &NdArray, b: &NdArray) -> bool {
    let (a, b) = (extent(a), extent(b));
    a.0 < b.1 && b.0 < a.1 && a.0 < a.1 && b.0 < b.1
}

/// First address of the elements and the one after the last.
fn extent(a: &NdArray) -> (usize, usize) {
    let (mut lo, mut hi) = (a.data as usize, a.data as usize);
    for (&n, &s) in a.shape.iter().zip(&a.strides) {
        if n == 0 {
            return (lo, lo);
        }
        let reach = s.wrapping_mul(n as isize - 1);
        if reach < 0 {
            lo = lo.wrapping_add_signed(reach);
        } else {
            hi = hi.wrapping_add_signed(reach);
        }
    }
    (lo, hi.wrapping_add(a.dtype.itemsize()))
}

/// Convert elements that do not overlap, or only with themselves.
fn run(
    dst: &NdArray,
    src: *mut u8,
    src_st: &[isize],
    src_dtype: &DType,
    mask: Option<Mask>,
    kernel: &CastLoop,
) -> Result<()> {
    // Objects can observe the order in which they are used: that of the target.
    let objects = dst.dtype.is_refcounted() || src_dtype.is_refcounted();
    if mask.is_none() && !objects && overlaps_itself(dst) {
        return run_in_target_order(dst, src, src_st, kernel);
    }
    let order = if objects { NestOrder::Like(0) } else { NestOrder::Any };
    let Some((mask, mask_st)) = mask else {
        let nest = LoopNest::new(&dst.shape, &[(dst.data, &dst.strides), (src, src_st)], order);
        // SAFETY: the strides stay inside of both arrays, and `CastFn` allows
        // unaligned elements.
        return unsafe { nest.run(|p, s, n| kernel.call(p[1], s[1], p[0], s[0], n)) };
    };
    let ops = [(dst.data, &dst.strides[..]), (src, src_st), (mask, &mask_st[..])];
    let nest = LoopNest::new(&dst.shape, &ops, NestOrder::Like(0));
    // SAFETY: as above.
    unsafe {
        nest.run(|p, s, n| {
            let at = |k: usize, i: usize| p[k].wrapping_offset(i as isize * s[k]);
            let mut i = 0;
            while i < n {
                if s[2] == 1 {
                    i += zeros_ahead(at(2, i), n - i);
                }
                while i < n && *at(2, i) == 0 {
                    i += 1;
                }
                let start = i;
                while i < n && *at(2, i) != 0 {
                    i += 1;
                }
                if i > start {
                    kernel.call(at(1, start), s[1], at(0, start), s[0], i - start)?;
                }
            }
            Ok(())
        })
    }
}

/// Can two elements share memory? False if each axis steps over all of the shorter ones.
fn overlaps_itself(a: &NdArray) -> bool {
    if a.is_c_contiguous() {
        return false;
    }
    let axes = a.shape.iter().zip(&a.strides).filter(|(n, _)| **n > 1);
    let mut axes: SmallVec<[(usize, usize); 4]> =
        axes.map(|(&n, s)| (s.unsigned_abs(), n)).collect();
    axes.sort_unstable();
    let mut extent = a.dtype.itemsize();
    axes.iter().any(|&(step, n)| {
        let overlap = step < extent;
        extent = extent.saturating_add(step.saturating_mul(n - 1));
        overlap
    })
}

/// NumPy's order of an assignment (`PyArray_PrepareTwoRawArrayIter`): along the target, whatever the
/// steps of the source are. Of elements that share memory the last one remains.
fn run_in_target_order(
    dst: &NdArray,
    src: *mut u8,
    src_st: &[isize],
    kernel: &CastLoop,
) -> Result<()> {
    let mut axes: SmallVec<[usize; 4]> = (0..dst.ndim()).collect();
    axes.sort_by_key(|&i| std::cmp::Reverse(dst.strides[i].unsigned_abs()));
    let mut ptrs = [dst.data, src];
    let mut shape: SmallVec<[usize; 4]> = SmallVec::new();
    let (mut to, mut from) = (Strides::new(), Strides::new());
    for i in axes {
        let (n, mut steps) = (dst.shape[i], [dst.strides[i], src_st[i]]);
        if n > 0 && steps[0] < 0 {
            for (p, step) in ptrs.iter_mut().zip(&mut steps) {
                *p = p.wrapping_offset(*step * (n as isize - 1));
                *step = -*step;
            }
        }
        shape.push(n);
        to.push(steps[0]);
        from.push(steps[1]);
    }
    let nest = LoopNest::new(&shape, &[(ptrs[0], &to), (ptrs[1], &from)], NestOrder::C);
    // SAFETY: the elements of both arrays in another order.
    unsafe { nest.run(|p, s, n| kernel.call(p[1], s[1], p[0], s[0], n)) }
}

/// Number of zeros at the start of `n` bytes, rounded down to whole words.
///
/// # Safety
/// The bytes must be readable.
unsafe fn zeros_ahead(bytes: *const u8, n: usize) -> usize {
    const WORD: usize = size_of::<u64>();
    let mut i = 0;
    // SAFETY: guaranteed by the caller.
    while i + WORD <= n && unsafe { (bytes.add(i) as *const u64).read_unaligned() } == 0 {
        i += WORD;
    }
    i
}

/// Assignment along one axis between overlapping arrays. Like NumPy, start at
/// the end if the target lies behind the source, and convert one element after
/// the other. That equals assigning a copy whenever the strides are equal.
fn assign_in_order(
    dst: &NdArray,
    src: &NdArray,
    src_step: isize,
    mask: Option<Mask>,
    kernel: &CastLoop,
) -> Result<()> {
    let n = dst.shape[0];
    let last = n as isize - 1;
    let size = dst.dtype.itemsize();
    let refcounted = dst.dtype.is_refcounted();
    let step = dst.strides[0];
    let plain = !refcounted && src.dtype.is_equivalent(&dst.dtype);
    if plain && mask.is_none() && step == src_step && step.unsigned_abs() == size {
        let lowest = |p: *mut u8| p.wrapping_offset((last * step).min(0));
        // SAFETY: `ptr::copy` permits any overlap of the two contiguous runs.
        unsafe { std::ptr::copy(lowest(src.data), lowest(dst.data), n * size) };
        return Ok(());
    }

    let (mut d, mut ds) = (dst.data, step);
    let (mut s, mut ss) = (src.data as *const u8, src_step);
    let masked = mask.is_some();
    let (mut m, mut ms) = mask.map_or((std::ptr::null_mut(), 0), |(p, st)| (p, st[0]));
    let mut reverse = |d: &mut *mut u8, s: &mut *const u8| {
        *d = d.wrapping_offset(last * ds);
        *s = s.wrapping_offset(last * ss);
        m = m.wrapping_offset(last * ms);
        (ds, ss, ms) = (-ds, -ss, -ms);
        ss
    };
    let mut to_right = src_step;
    if step < 0 {
        to_right = reverse(&mut d, &mut s);
    }
    let src_end = (s as usize).wrapping_add_signed(to_right.wrapping_mul(n as isize));
    if (s as usize) < d as usize && src_end > d as usize {
        reverse(&mut d, &mut s);
    }
    // A target element may overlap the source of another size or offset.
    let mut element = vec![0u8; if refcounted { 0 } else { size }];
    for i in 0..n as isize {
        // SAFETY: element `i` of each array. Elements holding references are
        // identical or disjoint, all others go through `element`.
        unsafe {
            if masked && *m.wrapping_offset(i * ms) == 0 {
                continue;
            }
            let (s, d) = (s.wrapping_offset(i * ss), d.wrapping_offset(i * ds));
            if refcounted {
                kernel.call(s, 0, d, 0, 1)?;
            } else {
                kernel.call(s, 0, element.as_mut_ptr(), 0, 1)?;
                std::ptr::copy_nonoverlapping(element.as_ptr(), d, size);
            }
        }
    }
    Ok(())
}
