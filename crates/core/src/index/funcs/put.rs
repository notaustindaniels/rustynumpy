//! `np.put`, `np.putmask` and `np.place` (`PyArray_PutTo`, `PyArray_PutMask` in
//! `multiarray/item_selection.c`; `arr_place` in `multiarray/compiled_base.c`).

use super::mode::wrap_around;
use super::{ClipMode, as_positions, converted, detached, overlap, positions, writeback_copy};
use crate::args::{Casting, Order};
use crate::array::NdArray;
use crate::bail;
use crate::cast::{CastLoop, CastOpts, get_cast};
use crate::create::IntoArray;
use crate::dtype::DType;
use crate::dtype_ops::any_nonzero;
use crate::error::Result;
use crate::index::advanced::kernels::{Element, with_element, wrap};
use crate::index::advanced::out_of_bounds;

/// Run `$body` with the [`Write`] for two contiguous arrays of the same dtype.
macro_rules! with_writer {
    ($array:expr, $values:expr, |$writer:ident| $body:expr) => {{
        let (array, values): (&NdArray, &NdArray) = ($array, $values);
        let dtype = array.dtype();
        let size =
            if dtype.is_refcounted() || dtype.is_structured() { 0 } else { dtype.itemsize() };
        match size {
            1 | 2 | 4 | 8 | 16 => with_element!(size, T => {
                let (dst, src) = (array.data_ptr() as *mut T, values.data_ptr() as *const T);
                let $writer = Plain { dst, src };
                $body
            }),
            _ => {
                let copy = get_cast(dtype, dtype, CastOpts::default())?;
                let (dst, src) = (array.data_ptr(), values.data_ptr() as *const u8);
                let $writer = Copied { dst, src, size: dtype.itemsize(), copy };
                $body
            }
        }
    }};
}

/// Optional arguments of [`put_with`].
#[derive(Clone, Debug, Default)]
pub struct PutOpts {
    /// What to do with positions that are out of bounds.
    pub mode: ClipMode,
    #[doc(hidden)]
    pub __more: (),
}

/// Replace elements of the flattened array: `a.flat[ind] = v`. Values are used again from
/// the start if there are fewer than positions.
pub fn put(a: &NdArray, ind: impl IntoArray, v: impl IntoArray) -> Result<()> {
    a.put(ind, v)
}

/// `np.put(a, ind, v, mode)`
pub fn put_with(a: &NdArray, ind: impl IntoArray, v: impl IntoArray, opts: &PutOpts) -> Result<()> {
    a.put_with(ind, v, opts)
}

/// Replace the elements for which `mask`, an array of the same size, is true. Each one
/// gets the value at its own position; the values are repeated if there are fewer.
pub fn putmask(a: &NdArray, mask: impl IntoArray, values: impl IntoArray) -> Result<()> {
    a.require_writeable("putmask: output array")?;
    let mask = converted(mask, &DType::BOOL, Casting::Unsafe)?;
    if mask.size() != a.size() {
        bail!(Value, "putmask: mask and data must be the same size");
    }
    let values = converted(values, a.dtype(), Casting::Safe)?;
    let count = values.size();
    if count == 0 {
        return Ok(());
    }
    let shared = overlap(a, &values) || overlap(a, &mask);
    let copy = if shared || !a.is_c_contiguous() { Some(a.copy_order(Order::C)?) } else { None };
    let target = copy.as_ref().unwrap_or(a);
    let mask = Flags::new(&mask);
    // SAFETY: contiguous arrays of the right sizes, and the values are not in `target`.
    unsafe {
        with_writer!(target, &values, |writer| {
            if count == 1 {
                writer.fill(&mask)?;
            } else if count == mask.count {
                writer.blend(&mask)?;
            } else {
                mask.each(|i| writer.write(i, i % count))?;
            }
        })
    }
    copy.map_or(Ok(()), |c| a.assign(&c))
}

/// Replace the elements for which `mask`, an array of the same size, is true with the
/// first values, one after the other. The values are repeated if there are fewer.
pub fn place(arr: &NdArray, mask: impl IntoArray, vals: impl IntoArray) -> Result<()> {
    let copy = writeback_copy(arr)?;
    let target = copy.as_ref().unwrap_or(arr);
    let mask = converted(mask, &DType::BOOL, Casting::Unsafe)?;
    if mask.size() != arr.size() {
        bail!(Value, "place: mask and data must be the same size");
    }
    let values = converted(vals, arr.dtype(), Casting::Safe)?;
    let count = values.size();
    if count == 0 {
        // SAFETY: the elements of the mask.
        if unsafe { any_nonzero(&DType::BOOL, mask.data_ptr(), 1, mask.size())? } {
            bail!(Value, "Cannot insert from an empty array!");
        }
        return Ok(());
    }
    let plain = arr.dtype().check_fields_copyswap();
    // SAFETY: the elements of the mask.
    if plain.is_err() && unsafe { any_nonzero(&DType::BOOL, mask.data_ptr(), 1, mask.size())? } {
        return plain;
    }
    // Values and flags that are part of the array are read one by one, also those that were
    // written before, as in NumPy.
    let mut next = 0;
    // SAFETY: contiguous arrays of the right sizes.
    unsafe {
        with_writer!(target, &values, |writer| {
            Flags::new(&mask).each(|i| {
                writer.write(i, next)?;
                next = if next + 1 == count { 0 } else { next + 1 };
                Ok(())
            })?
        })
    }
    copy.map_or(Ok(()), |c| arr.assign(&c))
}

impl NdArray {
    /// `a.put(ind, v)`: see [`put`].
    pub fn put(&self, ind: impl IntoArray, v: impl IntoArray) -> Result<()> {
        self.put_with(ind, v, &PutOpts::default())
    }

    /// `a.put(ind, v, mode)`: see [`put`]. If a position is out of bounds, the elements
    /// before it may have been replaced already.
    pub fn put_with(&self, ind: impl IntoArray, v: impl IntoArray, opts: &PutOpts) -> Result<()> {
        self.require_writeable("put: output array")?;
        let indices = positions(ind, Casting::Safe)?;
        let n = self.size();
        if indices.size() > 0 && n == 0 {
            bail!(Index, "cannot replace elements of an empty array");
        }
        let values = converted(v, self.dtype(), Casting::Unsafe)?;
        let count = values.size();
        if count == 0 {
            return Ok(());
        }
        let shared = overlap(self, &values) || overlap(self, &indices);
        let copy =
            if shared || !self.is_c_contiguous() { Some(self.copy_order(Order::C)?) } else { None };
        let target = copy.as_ref().unwrap_or(self);
        let indices = detached(indices, self.dtype())?;
        // SAFETY: contiguous arrays that do not overlap, and positions within bounds.
        unsafe {
            let indices = as_positions(&indices);
            with_writer!(target, &values, |writer| {
                put_all(&writer, indices, n as isize, count, opts.mode)?
            })
        }
        copy.map_or(Ok(()), |c| self.assign(&c))
    }
}

/// Write the values, over and over again, to the elements at `indices`.
///
/// # Safety
/// `writer` must be valid for `n` elements and `count` values.
#[inline(always)]
unsafe fn put_all(
    writer: &impl Write,
    indices: &[isize],
    n: isize,
    count: usize,
    mode: ClipMode,
) -> Result<()> {
    #[inline(always)]
    fn walk(
        indices: &[isize],
        count: usize,
        mut write: impl FnMut(isize, usize) -> Result<()>,
    ) -> Result<()> {
        let mut next = 0;
        for &i in indices {
            write(i, next)?;
            next = if next + 1 == count { 0 } else { next + 1 };
        }
        Ok(())
    }
    // SAFETY: the positions are within bounds.
    unsafe {
        match mode {
            ClipMode::Raise => walk(indices, count, |i, k| {
                if i < -n || i >= n {
                    return Err(out_of_bounds(i, Some(0), n as usize));
                }
                writer.write(wrap(i, n) as usize, k)
            }),
            ClipMode::Wrap => {
                walk(indices, count, |i, k| writer.write(wrap_around(i, n) as usize, k))
            }
            ClipMode::Clip => {
                walk(indices, count, |i, k| writer.write(i.clamp(0, n - 1) as usize, k))
            }
        }
    }
}

/// Copies values to elements of an array, both contiguous and of the same dtype.
trait Write {
    /// Element `to` becomes value `from`.
    unsafe fn write(&self, to: usize, from: usize) -> Result<()>;

    /// All elements whose flag is set become the first value.
    unsafe fn fill(&self, mask: &Flags) -> Result<()> {
        // SAFETY: passed on to the caller.
        unsafe { mask.each(|i| self.write(i, 0)) }
    }

    /// All elements whose flag is set become the value at their position.
    unsafe fn blend(&self, mask: &Flags) -> Result<()> {
        // SAFETY: passed on to the caller.
        unsafe { mask.each(|i| self.write(i, i)) }
    }
}

/// Elements of 1, 2, 4, 8 or 16 bytes without references.
struct Plain<T> {
    dst: *mut T,
    src: *const T,
}

impl<T: Element> Write for Plain<T> {
    #[inline(always)]
    unsafe fn write(&self, to: usize, from: usize) -> Result<()> {
        // SAFETY: passed on to the caller.
        unsafe { self.dst.add(to).write_unaligned(self.src.add(from).read_unaligned()) };
        Ok(())
    }
    unsafe fn fill(&self, mask: &Flags) -> Result<()> {
        // SAFETY: as above. Writing the old elements as well makes for faster code.
        unsafe {
            let new = self.src.read_unaligned();
            for i in 0..mask.count {
                let old = self.dst.add(i).read_unaligned();
                self.dst.add(i).write_unaligned(T::select(*mask.ptr.add(i) != 0, new, old));
            }
        }
        Ok(())
    }
    unsafe fn blend(&self, mask: &Flags) -> Result<()> {
        // SAFETY: as above.
        unsafe {
            for i in 0..mask.count {
                let new = self.src.add(i).read_unaligned();
                let old = self.dst.add(i).read_unaligned();
                self.dst.add(i).write_unaligned(T::select(*mask.ptr.add(i) != 0, new, old));
            }
        }
        Ok(())
    }
}

/// All other elements.
struct Copied {
    dst: *mut u8,
    src: *const u8,
    size: usize,
    copy: CastLoop,
}

impl Write for Copied {
    unsafe fn write(&self, to: usize, from: usize) -> Result<()> {
        let (to, from) =
            (self.dst.wrapping_add(to * self.size), self.src.wrapping_add(from * self.size));
        // SAFETY: passed on to the caller. Values may be part of the array, but then they are
        // whole elements.
        unsafe { self.copy.call(from, 0, to, 0, 1) }
    }
}

/// The elements of a contiguous mask.
struct Flags {
    ptr: *const u8,
    count: usize,
}

impl Flags {
    fn new(mask: &NdArray) -> Flags {
        debug_assert!(mask.is_c_contiguous() && mask.dtype().num().is_bool());
        Flags { ptr: mask.data_ptr(), count: mask.size() }
    }

    /// Call `f` for the position of every flag that is set.
    ///
    /// # Safety
    /// The memory of the mask must be valid.
    #[inline(always)]
    unsafe fn each(&self, mut f: impl FnMut(usize) -> Result<()>) -> Result<()> {
        for i in 0..self.count {
            // SAFETY: a flag of the mask.
            if unsafe { *self.ptr.add(i) != 0 } {
                f(i)?;
            }
        }
        Ok(())
    }
}
