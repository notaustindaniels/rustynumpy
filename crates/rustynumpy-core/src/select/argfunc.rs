//! `argmax` and `argmin`.
//!
//! Ported from `_PyArray_ArgMinMaxCommon` in `multiarray/calculation.c`, and from the
//! versions of `argmax` and `argmin` for objects and strings in
//! `multiarray/arraytypes.c.src` and `multiarray/stringdtype/dtype.c`.

use super::compare::Comparator;
use super::convert::check_safe_cast;
use super::extreme::{FindFn, find_fn};
use super::lanes::{Scratch, check_axis, lanes};
use crate::alloc::Allocated;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::object::{self, Compare, ObjPtr, ObjectVTable};
use crate::raw::RawArray;
use crate::transfer;

/// How to find the extreme element of a lane.
enum Method {
    /// Contiguous numbers, or elements of a user-defined type.
    Numbers(FindFn),
    Maximum(crate::dtype::user::Maximum),
    Minimum(crate::dtype::user::Minimum),
    Objects(&'static ObjectVTable),
    Strings(Comparator),
}

impl Method {
    fn new<const MAX: bool>(dtype: &DType) -> Result<Method> {
        if let Some(find) = find_fn::<MAX>(dtype) {
            return Ok(Method::Numbers(find));
        }
        let not_ordered = || Error::type_("data type not ordered");
        match dtype.num() {
            TypeNum::Object => Ok(Method::Objects(object::vtable()?)),
            TypeNum::Void => Err(not_ordered()),
            TypeNum::User(user) => if MAX {
                user.argmax().map(Method::Maximum)
            } else {
                user.argmin().map(Method::Minimum)
            }
            .ok_or_else(not_ordered),
            _ => Ok(Method::Strings(Comparator::new(dtype)?)),
        }
    }
}

/// The index of the first largest element along an axis, or among all elements in C
/// order for `None` (`ndarray.argmax`, `PyArray_ArgMax`).
///
/// The first NaN or NaT counts as the largest element. The result has type `intp`. It
/// lacks the axis, or has length 1 there with `keepdims`. It is returned unless there
/// is an `out` array for it, which can have any type that `intp` can be made from
/// safely.
///
/// # Safety
/// The array must be readable and `out` valid. Comparing objects requires the host's
/// interpreter lock.
pub unsafe fn argmax(
    array: &RawArray,
    axis: Option<isize>,
    out: Option<&RawArray>,
    keepdims: bool,
) -> Result<Option<Allocated>> {
    // SAFETY: guaranteed by the caller.
    unsafe { extreme_index::<true>(array, axis, out, keepdims, "argmax") }
}

/// The index of the first smallest element along an axis, or among all elements in C
/// order for `None` (`ndarray.argmin`, `PyArray_ArgMin`). The first NaN or NaT counts
/// as the smallest element. Otherwise like [`argmax`].
///
/// # Safety
/// As for [`argmax`].
pub unsafe fn argmin(
    array: &RawArray,
    axis: Option<isize>,
    out: Option<&RawArray>,
    keepdims: bool,
) -> Result<Option<Allocated>> {
    // SAFETY: guaranteed by the caller.
    unsafe { extreme_index::<false>(array, axis, out, keepdims, "argmin") }
}

unsafe fn extreme_index<const MAX: bool>(
    array: &RawArray,
    axis: Option<isize>,
    out: Option<&RawArray>,
    keepdims: bool,
    name: &str,
) -> Result<Option<Allocated>> {
    let mut out_shape = array.shape.clone();
    // SAFETY: guaranteed by the caller.
    let (array, axis_index) = unsafe { check_axis(array, axis)? };
    let array: &RawArray = &array;
    if keepdims {
        match axis {
            None => out_shape.fill(1),
            Some(_) if !out_shape.is_empty() => out_shape[axis_index] = 1,
            Some(_) => {}
        }
    } else {
        out_shape = array.shape.clone();
        out_shape.remove(axis_index);
    }
    let method = Method::new::<MAX>(&array.dtype)?;
    let len = array.shape[axis_index] as usize;
    if len == 0 {
        return Err(Error::value(format!(
            "attempt to get {name} of an empty sequence"
        )));
    }

    let Some(out) = out else {
        let result = Allocated::uninit(&out_shape, DType::intp(), Order::C)?;
        // SAFETY: the result has one element for each lane.
        unsafe { fill::<MAX>(array, axis_index, &method, result.data.cast())? };
        return Ok(Some(result));
    };
    if out.shape != out_shape {
        let message = format!("output array does not match result of np.{name}.");
        return Err(Error::value(message));
    }
    check_safe_cast(out, &DType::intp())?;
    let is_plain =
        |array: &RawArray| array.is_c_contiguous() && array.is_aligned() && array.is_writeable();
    let direct = is_plain(out) && out.dtype.equiv(&DType::intp());
    if !direct {
        out.fail_unless_writeable("WRITEBACKIFCOPY base")?;
    }
    // NumPy reads everything before it writes if the array is not contiguous after
    // the axis was moved to the end.
    let reads_first = array.dtype.is_swapped() || !is_plain(&axis_last(array, axis_index));
    // SAFETY: as above.
    unsafe {
        if direct && !(reads_first && out.may_overlap(array)) {
            fill::<MAX>(array, axis_index, &method, out.data.cast())?;
        } else {
            let result = Allocated::uninit(&out_shape, DType::intp(), Order::C)?;
            fill::<MAX>(array, axis_index, &method, result.data.cast())?;
            transfer::assign_array(out, &result, None, Casting::Unsafe)?;
        }
    }
    Ok(None)
}

fn axis_last(array: &RawArray, axis: usize) -> RawArray {
    let axes: Vec<usize> = (0..array.ndim())
        .filter(|&i| i != axis)
        .chain([axis])
        .collect();
    array.transpose(&axes)
}

/// Writes the index of the extreme element of every lane to contiguous memory.
///
/// # Safety
/// The array must be readable, its axis not empty, and there must be space for the
/// result.
unsafe fn fill<const MAX: bool>(
    array: &RawArray,
    axis: usize,
    method: &Method,
    mut out: *mut isize,
) -> Result<()> {
    if array.size() == 0 {
        return Ok(());
    }
    let (len, stride) = (array.shape[axis] as usize, array.strides[axis]);
    let mut scratch = match method {
        Method::Numbers(_) | Method::Maximum(_) | Method::Minimum(_) => {
            Scratch::if_needed(array, axis, len)?
        }
        _ => None,
    };
    // Like NumPy, goes on with the next lane if two objects cannot be compared, and
    // reports the last of these errors.
    let mut error = None;
    lanes(&array.shape, axis, [(array.data, &array.strides)]).for_each(|[p], [step], n| {
        for i in 0..n as isize {
            let lane = p.wrapping_offset(i * step);
            // SAFETY: the lane is part of the array and has at least one element. There
            // is an element in the output for every lane.
            unsafe {
                let index = match (method, &mut scratch) {
                    (Method::Numbers(find), None) => find(lane, len),
                    (Method::Numbers(find), Some(scratch)) => {
                        scratch.load(lane, stride, len)?;
                        find(scratch.as_ptr(), len)
                    }
                    (Method::Maximum(find), scratch) => {
                        let data = if let Some(s) = scratch {
                            s.load(lane, stride, len)?;
                            s.as_ptr()
                        } else {
                            lane
                        };
                        find.call(data, len)
                    }
                    (Method::Minimum(find), scratch) => {
                        let data = if let Some(s) = scratch {
                            s.load(lane, stride, len)?;
                            s.as_ptr()
                        } else {
                            lane
                        };
                        find.call(data, len)
                    }
                    (Method::Objects(vtable), _) => find_object::<MAX>(vtable, lane, stride, len)
                        .unwrap_or_else(|failure| {
                            error = Some(failure);
                            0
                        }),
                    (Method::Strings(cmp), _) => find_string::<MAX>(cmp, lane, stride, len)?,
                };
                *out = index as isize;
                out = out.add(1);
            }
        }
        Ok(())
    })?;
    error.map_or(Ok(()), Err)
}

/// A reference that is given up at the end of a scope.
struct Held(ObjPtr, &'static ObjectVTable);

impl Held {
    /// # Safety
    /// The object must be alive.
    unsafe fn new(object: ObjPtr, vtable: &'static ObjectVTable) -> Held {
        // SAFETY: guaranteed by the caller.
        unsafe { (vtable.incref)(object) };
        Held(object, vtable)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: gives up the reference that `new` took.
        unsafe { (self.1.decref)(self.0) };
    }
}

/// `OBJECT_argmax` and `OBJECT_argmin`. Skips null pointers.
///
/// Comparisons may replace objects in the array, so those that are being compared are
/// kept alive.
unsafe fn find_object<const MAX: bool>(
    vtable: &'static ObjectVTable,
    data: *const u8,
    stride: isize,
    len: usize,
) -> Result<usize> {
    let op = if MAX { Compare::Gt } else { Compare::Lt };
    let mut best: Option<(usize, Held)> = None;
    for i in 0..len {
        // SAFETY: the elements are readable, and hold references.
        unsafe {
            let object = data
                .offset(i as isize * stride)
                .cast::<ObjPtr>()
                .read_unaligned();
            if object.is_null() {
                continue;
            }
            let object = Held::new(object, vtable);
            let better = match &best {
                None => true,
                Some((_, best)) => (vtable.compare_bool)(op, object.0, best.0)?,
            };
            if better {
                best = Some((i, object));
            }
        }
    }
    Ok(best.map_or(0, |(i, _)| i))
}

/// The versions for strings of all kinds.
unsafe fn find_string<const MAX: bool>(
    cmp: &Comparator,
    data: *const u8,
    stride: isize,
    len: usize,
) -> Result<usize> {
    let mut best = 0;
    for i in 1..len {
        // SAFETY: the elements are readable.
        let order = unsafe {
            cmp.compare(
                data.offset(i as isize * stride),
                data.offset(best as isize * stride),
            )?
        };
        if if MAX { order.is_gt() } else { order.is_lt() } {
            best = i;
        }
    }
    Ok(best)
}
