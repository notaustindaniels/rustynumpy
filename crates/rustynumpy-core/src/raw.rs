//! Raw strided arrays: a pointer, a shape, strides and a dtype.
//!
//! [`RawArray`] is what the engine's kernels operate on. It owns nothing. The safe type
//! `Array` in the crate `rustynumpy` and the Python extension's `ndarray` both lend
//! their memory to the engine in this form.

use crate::dims::{Dims, c_strides, copy_dims, f_strides, product, shape_string};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Order};
use crate::overlap;
use crate::transfer;
use crate::warn::{WarningKind, warn};
use smallvec::SmallVec;

/// The warning about writing to a result of `np.broadcast_arrays`. See
/// [`RawArray::fail_unless_writeable`].
pub const WRITE_WARNING: &str = "Numpy has detected that you (may be) writing to an array with\n\
     overlapping memory from np.broadcast_arrays. If this is intentional\n\
     set the WRITEABLE flag True or make a copy immediately before writing.";

/// An unowned n-dimensional view of memory.
///
/// Creating one is safe; dereferencing its pointer is not. Every `unsafe` engine
/// function that takes a `RawArray` requires for the duration of the call, unless it
/// says otherwise:
///
/// * `shape` and `strides` have the same length, at most [`MAXDIMS`](crate::dims::MAXDIMS). No
///   dimension is negative. Their product fits into an `isize`, also times the item size, and
///   `flags` are those that [`RawArray::new`] finds.
/// * `data` is not null, not even if there are no elements.
/// * The dtype is not a subarray: the axes of `(float, 2)` belong to the array.
/// * All elements reachable through `data`, `shape` and `strides` can be read, and written if
///   the function changes them. All their bytes are initialised, also those between the fields of
///   a struct. Booleans may have any value.
/// * Elements that own memory are valid. They may also be zeroed in arrays that the function only
///   writes to.
/// * Nobody else writes to them, or reads those that the function changes. They may overlap each
///   other and those of the other arrays, but not a part of an element that owns memory.
/// * If a function needs the host, the current thread may use it.
///
/// The arrays in an [`Index`](crate::index::Index) have no lifetime. All of this is about them,
/// too, until the function that uses the index returns.
#[derive(Debug)]
pub struct RawArray {
    pub data: *mut u8,
    pub shape: Dims,
    pub strides: Dims,
    pub dtype: DType,
    pub flags: ArrayFlags,
}

impl Clone for RawArray {
    #[inline]
    fn clone(&self) -> RawArray {
        RawArray {
            data: self.data,
            shape: copy_dims(&self.shape),
            strides: copy_dims(&self.strides),
            dtype: self.dtype.clone(),
            flags: self.flags,
        }
    }
}

/// The same as a [`RawArray`], but borrowed.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub data: *mut u8,
    pub shape: &'a [isize],
    pub strides: &'a [isize],
    pub dtype: &'a DType,
    pub flags: ArrayFlags,
}

impl<'a> From<&'a RawArray> for View<'a> {
    #[inline]
    fn from(array: &'a RawArray) -> View<'a> {
        View {
            data: array.data,
            shape: &array.shape,
            strides: &array.strides,
            dtype: &array.dtype,
            flags: array.flags,
        }
    }
}

impl View<'_> {
    /// Recomputes the contiguity and alignment flags.
    #[inline]
    pub fn update_flags(&mut self) {
        let (c, f) = contiguity(self.shape, self.strides, self.dtype.itemsize() as isize);
        let alignment = self.dtype.alignment();
        let aligned = is_aligned_for(self.data, self.shape, self.strides, alignment);
        self.flags.set(ArrayFlags::C_CONTIGUOUS, c);
        self.flags.set(ArrayFlags::F_CONTIGUOUS, f);
        self.flags.set(ArrayFlags::ALIGNED, aligned);
    }
}

impl RawArray {
    /// Describes strided memory; contiguity and alignment flags are computed.
    pub fn new(
        data: *mut u8,
        shape: &[isize],
        strides: &[isize],
        dtype: DType,
        writeable: bool,
    ) -> RawArray {
        debug_assert_eq!(shape.len(), strides.len());
        let mut raw = RawArray {
            data,
            shape: SmallVec::from_slice(shape),
            strides: SmallVec::from_slice(strides),
            dtype,
            flags: if writeable {
                ArrayFlags::WRITEABLE
            } else {
                ArrayFlags::NONE
            },
        };
        raw.update_flags();
        raw
    }

    /// Describes C-contiguous memory.
    pub fn contiguous(data: *mut u8, shape: &[isize], dtype: DType, writeable: bool) -> RawArray {
        let strides = c_strides(shape, dtype.itemsize() as isize);
        let mut raw = RawArray::new(data, shape, &strides, dtype, writeable);
        raw.set_order(Order::C);
        raw
    }

    /// A 0-d view of one element.
    pub fn scalar(data: *mut u8, dtype: DType) -> RawArray {
        RawArray::new(data, &[], &[], dtype, true)
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Number of elements.
    #[inline]
    pub fn size(&self) -> usize {
        product(&self.shape) as usize
    }

    #[inline]
    pub fn itemsize(&self) -> usize {
        self.dtype.itemsize()
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.size() * self.itemsize()
    }

    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        self.flags.contains(ArrayFlags::C_CONTIGUOUS)
    }

    #[inline]
    pub fn is_f_contiguous(&self) -> bool {
        self.flags.contains(ArrayFlags::F_CONTIGUOUS)
    }

    /// Fortran-contiguous, but not C-contiguous at the same time (`PyArray_ISFORTRAN`).
    #[inline]
    pub fn is_fortran(&self) -> bool {
        self.is_f_contiguous() && !self.is_c_contiguous()
    }

    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.flags.contains(ArrayFlags::ALIGNED)
    }

    /// Whether NumPy takes the array for aligned when it casts or copies elements
    /// ([`transfer::is_copy_aligned`]).
    pub fn is_copy_aligned(&self) -> bool {
        transfer::is_copy_aligned(self.data, &self.shape, &self.strides, &self.dtype)
    }

    #[inline]
    pub fn is_writeable(&self) -> bool {
        self.flags.contains(ArrayFlags::WRITEABLE)
    }

    /// Fails if the array is read-only; `name` starts the message. Gives the [`WRITE_WARNING`]
    /// for an array that came out of `np.broadcast_arrays` (`PyArray_FailUnlessWriteable`): the
    /// host has to clear [`WARN_ON_WRITE`](ArrayFlags::WARN_ON_WRITE) in the array object and
    /// its bases, so that there is only one warning.
    pub fn fail_unless_writeable(&self, name: &str) -> Result<()> {
        if !self.is_writeable() {
            return Err(Error::value(format!("{name} is read-only")));
        }
        if self.flags.contains(ArrayFlags::WARN_ON_WRITE) {
            warn(WarningKind::Deprecation, WRITE_WARNING)?;
        }
        Ok(())
    }

    /// Aligned and in native byte order, so elements can be read directly.
    #[inline]
    pub fn is_behaved_ro(&self) -> bool {
        self.is_aligned() && !self.dtype.is_swapped()
    }

    /// Recomputes the contiguity flags.
    pub fn update_contiguity(&mut self) {
        let (c, f) = contiguity(&self.shape, &self.strides, self.itemsize() as isize);
        self.flags.set(ArrayFlags::C_CONTIGUOUS, c);
        self.flags.set(ArrayFlags::F_CONTIGUOUS, f);
    }

    /// Recomputes the contiguity and alignment flags.
    pub fn update_flags(&mut self) {
        let mut view = View::from(&*self);
        view.update_flags();
        self.flags = view.flags;
    }

    /// The same memory with other axes. It is up to the caller that they do not lead
    /// out of the array.
    pub fn with_layout(&self, shape: &[isize], strides: &[isize]) -> RawArray {
        let mut out = RawArray {
            data: self.data,
            shape: Dims::from_slice(shape),
            strides: Dims::from_slice(strides),
            dtype: self.dtype.clone(),
            flags: self
                .flags
                .without(ArrayFlags::OWNDATA | ArrayFlags::WRITEBACKIFCOPY),
        };
        out.update_flags();
        out
    }

    /// The same memory with other axes and without gaps, in C order, or in Fortran order for
    /// [`Order::F`].
    pub fn with_order(&self, shape: &[isize], order: Order) -> RawArray {
        let mut out = self.with_layout(shape, &strides_for(shape, self.itemsize(), order));
        out.set_order(order);
        out
    }

    /// Sets the contiguity flags for strides from [`strides_for`] (`_array_fill_strides`). They
    /// only differ from what the strides say if the elements have no size: then arrays with
    /// several axes have just the order that they were made with.
    pub fn set_order(&mut self, order: Order) {
        let is_both =
            self.shape.contains(&0) || self.shape.iter().filter(|&&len| len != 1).count() <= 1;
        self.flags
            .set(ArrayFlags::C_CONTIGUOUS, is_both || order != Order::F);
        self.flags
            .set(ArrayFlags::F_CONTIGUOUS, is_both || order == Order::F);
    }

    /// Same memory seen with other axes; `axes` is a permutation.
    pub fn transpose(&self, axes: &[usize]) -> RawArray {
        debug_assert_eq!(axes.len(), self.ndim());
        let shape: Dims = axes.iter().map(|&a| self.shape[a]).collect();
        let strides: Dims = axes.iter().map(|&a| self.strides[a]).collect();
        let mut out = RawArray {
            shape,
            strides,
            ..self.clone()
        };
        out.update_flags();
        out
    }

    /// Reversed axes, `arr.T`.
    pub fn reversed(&self) -> RawArray {
        let mut out = self.clone();
        out.shape.reverse();
        out.strides.reverse();
        out.update_flags();
        out
    }

    /// The sub-array at index `i` of `axis`, without that axis. No bounds check.
    pub fn index_axis(&self, axis: usize, i: isize) -> RawArray {
        let mut out = self.clone();
        out.data = self.data.wrapping_offset(i * self.strides[axis]);
        out.shape.remove(axis);
        out.strides.remove(axis);
        out.update_flags();
        out
    }

    /// Strides to view this array with a larger shape by repeating length-1 and
    /// missing leading dimensions. Extra leading dimensions of length 1 are dropped.
    pub fn broadcast_strides(&self, shape: &[isize]) -> Result<Dims> {
        let extra = self.ndim().saturating_sub(shape.len());
        let extra = self.shape[..extra]
            .iter()
            .take_while(|&&dim| dim == 1)
            .count();
        broadcast_strides(
            shape,
            &self.shape[extra..],
            &self.strides[extra..],
            "input array",
        )
    }

    /// Read-only broadcast view.
    pub fn broadcast_to(&self, shape: &[isize]) -> Result<RawArray> {
        let strides = self.broadcast_strides(shape)?;
        Ok(RawArray::new(
            self.data,
            shape,
            &strides,
            self.dtype.clone(),
            false,
        ))
    }

    /// The lowest and one-past-the-highest byte the array can touch
    /// (`offset_bounds_from_strides`). Equal when there are no elements.
    pub fn byte_bounds(&self) -> (usize, usize) {
        let (lower, upper) = overlap::offset_bounds(&self.shape, &self.strides, self.itemsize());
        let base = self.data as usize;
        (
            base.wrapping_add_signed(lower),
            base.wrapping_add_signed(upper),
        )
    }

    /// Cheap overlap test on address ranges, the same as
    /// [`arrays_overlap`](overlap::arrays_overlap).
    /// False positives are possible, false negatives are not.
    pub fn may_overlap(&self, other: &RawArray) -> bool {
        overlap::arrays_overlap(self, other)
    }
}

/// `(c_contiguous, f_contiguous)`, ignoring axes of length 1. Arrays without
/// elements are both.
pub fn contiguity(shape: &[isize], strides: &[isize], itemsize: isize) -> (bool, bool) {
    if let ([dim], [stride]) = (shape, strides) {
        let is_contiguous = *dim <= 1 || *stride == itemsize;
        return (is_contiguous, is_contiguous);
    }
    let mut c = true;
    let mut expected = itemsize;
    for (&dim, &stride) in shape.iter().zip(strides).rev() {
        if dim == 0 {
            return (true, true);
        }
        if dim != 1 {
            c &= stride == expected;
            expected = expected.wrapping_mul(dim);
        }
    }
    let mut f = true;
    let mut expected = itemsize;
    for (&dim, &stride) in shape.iter().zip(strides) {
        if dim != 1 {
            f &= stride == expected;
            expected = expected.wrapping_mul(dim);
        }
    }
    (c, f)
}

/// Whether every element sits at a multiple of `alignment`
/// (`raw_array_is_aligned`).
pub fn is_aligned_for(
    data: *const u8,
    shape: &[isize],
    strides: &[isize],
    alignment: usize,
) -> bool {
    if alignment <= 1 {
        return true;
    }
    let mut bits = data as usize;
    for (&dim, &stride) in shape.iter().zip(strides) {
        match dim {
            0 => return true,
            1 => {}
            _ => bits |= stride as usize,
        }
    }
    bits & (alignment - 1) == 0
}

/// `broadcast_strides`: strides for viewing `from_shape` as `to_shape`.
pub fn broadcast_strides(
    to_shape: &[isize],
    from_shape: &[isize],
    from_strides: &[isize],
    what: &str,
) -> Result<Dims> {
    let fail = || {
        Error::value(format!(
            "could not broadcast {what} from shape {} into shape {}",
            shape_string(from_shape),
            shape_string(to_shape)
        ))
    };
    let Some(lead) = to_shape.len().checked_sub(from_shape.len()) else {
        return Err(fail());
    };
    let mut out: Dims = SmallVec::from_elem(0, to_shape.len());
    for i in 0..from_shape.len() {
        if from_shape[i] == 1 {
            continue;
        }
        if from_shape[i] != to_shape[lead + i] {
            return Err(fail());
        }
        out[lead + i] = from_strides[i];
    }
    Ok(out)
}

/// Strides for a new array of `shape` laid out in `order` (`Any` and `Keep` mean C).
pub fn strides_for(shape: &[isize], itemsize: usize, order: Order) -> Dims {
    match order {
        Order::F => f_strides(shape, itemsize as isize),
        _ => c_strides(shape, itemsize as isize),
    }
}

/// Lockstep iteration over `N` strided operands of the same shape, handing out
/// one-dimensional runs.
///
/// Axes are merged where all operands allow it, so contiguous arrays arrive as a
/// single run. This is the counterpart of NumPy's `NPY_RAW_ITER_*` helpers, for
/// code that does not need the buffering and casting of the full `nditer`.
pub struct StridedLoop<const N: usize> {
    /// Innermost axis first.
    shape: Dims,
    strides: SmallVec<[[isize; N]; 4]>,
    data: [*mut u8; N],
}

impl<const N: usize> StridedLoop<N> {
    /// Visits elements in an unspecified order that suits the first operand's
    /// memory layout. Use for operations where order cannot matter.
    pub fn new(shape: &[isize], ops: [(*mut u8, &[isize]); N]) -> StridedLoop<N> {
        let mut this = Self::collect(shape, ops);
        // Largest stride of the leading operand outermost; stable, so that
        // ties keep C order.
        let mut order: SmallVec<[usize; 4]> = (0..this.shape.len()).collect();
        order.sort_by_key(|&i| this.strides[i][0].unsigned_abs());
        this.shape = order.iter().map(|&i| this.shape[i]).collect();
        this.strides = order.iter().map(|&i| this.strides[i]).collect();
        // Walk the leading operand upwards in memory.
        for (dim, strides) in this.shape.iter().zip(this.strides.iter_mut()) {
            if strides[0] < 0 {
                for (p, s) in this.data.iter_mut().zip(strides.iter_mut()) {
                    *p = p.wrapping_offset(s.wrapping_mul(dim - 1));
                    *s = s.wrapping_neg();
                }
            }
        }
        this.coalesce();
        this
    }

    /// Visits elements in C order, as `arr.flat` does.
    pub fn new_c_order(shape: &[isize], ops: [(*mut u8, &[isize]); N]) -> StridedLoop<N> {
        let mut this = Self::collect(shape, ops);
        this.coalesce();
        this
    }

    /// Prepares for copying from the second operand to the first when they share memory: if
    /// a single run covers everything, and the source starts before the target and reaches
    /// into it, the run goes from the end to the start. Then no element is overwritten
    /// before it was read, unless the steps of the operands differ.
    pub fn against_overwriting(mut self) -> StridedLoop<N> {
        let last = self.shape[0] - 1;
        let steps = &mut self.strides[0];
        let (dst, src) = (self.data[0].addr(), self.data[1].addr());
        if self.shape.len() == 1
            && src < dst
            && src.wrapping_add_signed(steps[1].wrapping_mul(last + 1)) > dst
        {
            for (p, step) in self.data.iter_mut().zip(steps) {
                *p = p.wrapping_offset(*step * last);
                *step = -*step;
            }
        }
        self
    }

    fn collect(shape: &[isize], ops: [(*mut u8, &[isize]); N]) -> StridedLoop<N> {
        let mut this = StridedLoop {
            shape: Dims::new(),
            strides: SmallVec::new(),
            data: ops.map(|(p, _)| p),
        };
        if shape.contains(&0) {
            // The strides of arrays without elements may be anything, even numbers that are
            // too large to compute with.
            this.shape.push(0);
            this.strides.push([0; N]);
            return this;
        }
        for (axis, &dim) in shape.iter().enumerate().rev() {
            if dim != 1 {
                this.shape.push(dim);
                this.strides.push(ops.map(|(_, s)| s[axis]));
            }
        }
        this
    }

    fn coalesce(&mut self) {
        if self.shape.is_empty() {
            self.shape.push(1);
            self.strides.push([0; N]);
            return;
        }
        let mut last = 0;
        for i in 1..self.shape.len() {
            let mergeable = (0..N).all(|k| {
                self.strides[i][k] == self.strides[last][k].wrapping_mul(self.shape[last])
            });
            if mergeable {
                self.shape[last] *= self.shape[i];
            } else {
                last += 1;
                self.shape[last] = self.shape[i];
                self.strides[last] = self.strides[i];
            }
        }
        self.shape.truncate(last + 1);
        self.strides.truncate(last + 1);
    }

    /// Calls `f(pointers, strides, count)` for each run. Runs are never empty.
    ///
    /// The closure decides what to do with the pointers; this method itself
    /// dereferences nothing.
    pub fn for_each(
        &self,
        mut f: impl FnMut([*mut u8; N], [isize; N], usize) -> Result<()>,
    ) -> Result<()> {
        if self.shape.contains(&0) {
            return Ok(());
        }
        let (count, inner) = (self.shape[0] as usize, self.strides[0]);
        let mut ptrs = self.data;
        let mut index: Dims = SmallVec::from_elem(0, self.shape.len());
        loop {
            f(ptrs, inner, count)?;
            let mut axis = 1;
            loop {
                if axis == self.shape.len() {
                    return Ok(());
                }
                index[axis] += 1;
                if index[axis] < self.shape[axis] {
                    for k in 0..N {
                        ptrs[k] = ptrs[k].wrapping_offset(self.strides[axis][k]);
                    }
                    break;
                }
                index[axis] = 0;
                for k in 0..N {
                    let distance = self.strides[axis][k].wrapping_mul(self.shape[axis] - 1);
                    ptrs[k] = ptrs[k].wrapping_offset(distance.wrapping_neg());
                }
                axis += 1;
            }
        }
    }

    /// True when a single run covers everything.
    pub fn is_one_run(&self) -> bool {
        self.shape.len() == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(shape: &[isize], strides: &[isize]) -> RawArray {
        RawArray::new(64 as *mut u8, shape, strides, DType::of::<f64>(), true)
    }

    #[test]
    fn contiguity_flags() {
        let a = view(&[2, 3], &[24, 8]);
        assert!(a.is_c_contiguous() && !a.is_f_contiguous() && a.is_aligned());
        assert!(a.reversed().is_f_contiguous());
        let one = view(&[1, 3], &[999, 8]);
        assert!(one.is_c_contiguous() && one.is_f_contiguous());
        let empty = view(&[0, 3], &[5, 7]);
        assert!(empty.is_c_contiguous() && empty.is_f_contiguous() && empty.is_aligned());
        assert!(!view(&[4], &[4]).is_aligned());
        // The strides of elements without a size say nothing.
        let void = RawArray::contiguous(64 as *mut u8, &[2, 3], DType::void(0), true);
        assert!(void.is_c_contiguous() && !void.is_f_contiguous());
        assert!(void.with_order(&[2, 3], Order::F).is_fortran());
        assert!(void.with_order(&[1, 3], Order::F).is_c_contiguous());
        assert!(void.with_layout(&[2, 3], &[0, 0]).is_f_contiguous());
    }

    #[test]
    fn loops_merge_axes() {
        let runs = |shape: &[isize], strides: &[isize]| {
            let mut out = vec![];
            StridedLoop::new(shape, [(std::ptr::null_mut(), strides)])
                .for_each(|[p], [s], n| {
                    out.push((p as isize, s, n));
                    Ok(())
                })
                .unwrap();
            out
        };
        assert_eq!(runs(&[2, 3], &[24, 8]), [(0, 8, 6)]);
        assert_eq!(runs(&[3, 2], &[8, 24]), [(0, 8, 6)]);
        assert_eq!(runs(&[2, 3], &[32, 8]), [(0, 8, 3), (32, 8, 3)]);
        assert_eq!(runs(&[], &[]), [(0, 0, 1)]);
        assert_eq!(runs(&[0, 3], &[24, 8]), []);
        // Strides without a meaning.
        assert_eq!(runs(&[3, 0, 2], &[isize::MIN, 1, isize::MAX]), []);
        assert_eq!(runs(&[1, 3, 1], &[isize::MIN, 8, isize::MAX]), [(0, 8, 3)]);
        assert_eq!(runs(&[4], &[-8]), [(-24, 8, 4)]);
    }

    #[test]
    fn broadcasting_strides() {
        let a = view(&[3, 1], &[8, 8]);
        assert_eq!(
            a.broadcast_strides(&[2, 3, 4]).unwrap().as_slice(),
            [0, 8, 0]
        );
        let e = a.broadcast_strides(&[4]).unwrap_err();
        assert_eq!(
            e.message(),
            "could not broadcast input array from shape (3,1) into shape (4,)"
        );
        let a = view(&[1, 1, 3], &[8, 8, 8]);
        assert_eq!(a.broadcast_strides(&[2, 3]).unwrap().as_slice(), [0, 8]);
        let e = a.broadcast_strides(&[2]).unwrap_err();
        assert_eq!(
            e.message(),
            "could not broadcast input array from shape (3,) into shape (2,)"
        );
        let e = broadcast_strides(&[3], &[1, 3], &[8, 8], "where mask").unwrap_err();
        assert_eq!(
            e.message(),
            "could not broadcast where mask from shape (1,3) into shape (3,)"
        );
    }

    #[test]
    fn overlap_bounds() {
        let a = view(&[4], &[8]);
        let mut b = a.clone();
        b.data = b.data.wrapping_add(32);
        assert!(!a.may_overlap(&b));
        b.data = b.data.wrapping_sub(1);
        assert!(a.may_overlap(&b));
        assert_eq!(view(&[4], &[-8]).byte_bounds(), (40, 72));
    }
}
