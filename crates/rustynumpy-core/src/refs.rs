//! Elements that own something: object references and variable-width strings.
//!
//! Such elements cannot simply be overwritten or freed. A zeroed element owns
//! nothing, so memory that will hold them is always allocated zeroed
//! (`dtype_traversal.c`, `refcount.c`).

use crate::dtype::{DType, Detail, TypeNum};
use crate::error::Result;
use crate::object::{self, ObjPtr};
use crate::raw::{RawArray, StridedLoop};
use crate::vstring;

/// Calls `f` with every part of one element that owns something: the byte
/// offset and whether it is an object or a string.
fn for_each_owner(dtype: &DType, offset: usize, f: &mut dyn FnMut(usize, TypeNum)) {
    if !dtype.has_refs() {
        return;
    }
    match dtype.detail() {
        Detail::Struct { fields } => {
            for field in fields {
                for_each_owner(&field.dtype, offset + field.offset, f);
            }
        }
        Detail::Subarray { base, shape } => {
            // An explicit byte count on a zero-size subarray adds only
            // padding. It cannot introduce new owning elements.
            if base.itemsize() == 0 || shape.contains(&0) {
                return;
            }
            let base = base.block_element();
            for i in 0..dtype.itemsize() / base.itemsize() {
                for_each_owner(base, offset + i * base.itemsize(), f);
            }
        }
        // A plain `void` may claim to have references, but there is no telling where.
        _ if matches!(dtype.num(), TypeNum::Object | TypeNum::VString) => f(offset, dtype.num()),
        _ => {}
    }
}

/// Byte offsets of the owning parts of an element, with their type numbers.
/// Empty for plain data.
pub fn owners(dtype: &DType) -> Vec<(usize, TypeNum)> {
    let mut out = Vec::new();
    for_each_owner(dtype, 0, &mut |offset, num| out.push((offset, num)));
    out
}

/// Releases what `n` strided elements own and zeroes those parts
/// (`PyArray_ClearBuffer`).
///
/// # Safety
/// The elements must be valid or zeroed and writable. Clearing objects requires
/// the host's interpreter lock.
pub unsafe fn clear_strided(dtype: &DType, data: *mut u8, stride: isize, n: usize) {
    for_each_owner(dtype, 0, &mut |offset, num| {
        let mut p = data.wrapping_add(offset);
        for _ in 0..n {
            // SAFETY: `p` addresses an owning part of a valid element.
            unsafe {
                if num == TypeNum::Object {
                    let object = p.cast::<ObjPtr>().replace_unaligned(std::ptr::null_mut());
                    if !object.is_null()
                        && let Ok(vtable) = object::vtable()
                    {
                        (vtable.decref)(object);
                    }
                } else {
                    vstring::clear(p);
                }
            }
            p = p.wrapping_offset(stride);
        }
    });
}

trait ReplaceUnaligned<T> {
    unsafe fn replace_unaligned(self, value: T) -> T;
}

impl<T: Copy> ReplaceUnaligned<T> for *mut T {
    #[inline]
    unsafe fn replace_unaligned(self, value: T) -> T {
        // SAFETY: same contract as `ptr::replace`, minus alignment.
        unsafe {
            let old = self.read_unaligned();
            self.write_unaligned(value);
            old
        }
    }
}

/// Releases everything the elements of an array own (`PyArray_ClearArray`).
///
/// # Safety
/// As for [`clear_strided`].
pub unsafe fn clear(array: &RawArray) {
    if !array.dtype.has_refs() {
        return;
    }
    let _ =
        StridedLoop::new(&array.shape, [(array.data, &array.strides)]).for_each(|[p], [s], n| {
            // SAFETY: the loop stays within the array.
            unsafe { clear_strided(&array.dtype, p, s, n) };
            Ok(())
        });
}

/// Run native zero initializers on user-defined elements, including the
/// fields of a record. Only a user class can require a nonzero bit pattern
/// here. Object fields are handled separately below.
///
/// # Safety
/// `data` supplies `n` writable, zeroed elements spaced by `stride` bytes.
unsafe fn fill_user(dtype: &DType, data: *mut u8, stride: isize, n: usize) -> Result<()> {
    if let Some(own) = dtype.user() {
        let align = dtype.alignment().max(1);
        let aligned = data.addr().is_multiple_of(align)
            && (n <= 1 || stride.unsigned_abs().is_multiple_of(align));
        // SAFETY: the caller supplied fresh elements of this exact class.
        return unsafe { own.class().fill_zero(dtype, data, stride, n, aligned) };
    }
    match dtype.detail() {
        Detail::Struct { fields } => {
            for field in fields {
                let p = data.wrapping_add(field.offset);
                // SAFETY: the field is contained in each record.
                unsafe { fill_user(&field.dtype, p, stride, n)? };
            }
        }
        Detail::Subarray { base, shape } if base.itemsize() != 0 && !shape.contains(&0) => {
            let base = base.block_element();
            let count = dtype.itemsize() / base.itemsize();
            let step = base.itemsize() as isize;
            if stride == dtype.itemsize() as isize {
                // SAFETY: the contiguous blocks form one contiguous run.
                unsafe { fill_user(base, data, step, count * n)? };
            } else {
                for i in 0..n {
                    let p = data.wrapping_offset(stride.wrapping_mul(i as isize));
                    // SAFETY: each block holds count consecutive elements.
                    unsafe { fill_user(base, p, step, count)? };
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Initializes user-defined data, then puts the integer 0 into the object parts of zeroed elements, which is what
/// `np.zeros(n, dtype=object)` contains.
///
/// # Safety
/// The array must be writable and hold nothing yet.
pub unsafe fn zero_fill(array: &RawArray) -> Result<()> {
    let dtype = &array.dtype;
    if dtype.num().is_user() || dtype.num() == TypeNum::Void {
        if array.is_c_contiguous() || array.is_f_contiguous() {
            // SAFETY: each element is fresh. The array occupies one run.
            unsafe { fill_user(dtype, array.data, array.itemsize() as isize, array.size())? };
        } else {
            StridedLoop::new(&array.shape, [(array.data, &array.strides)]).for_each(
                |[p], [stride], n| {
                    // SAFETY: the loop stays within the caller's fresh array.
                    unsafe { fill_user(dtype, p, stride, n) }
                },
            )?;
        }
    }
    if !array.dtype.has_refs() || array.size() == 0 {
        return Ok(());
    }
    // SAFETY: boxing a valid intp.
    unsafe {
        fill_objects(array, |vtable| {
            (vtable.getitem)(
                DType::builtin_ref(TypeNum::INTP),
                (&0isize as *const isize).cast(),
            )
        })
    }
}

/// Replaces nulls in the object parts of zeroed elements by `None`
/// (`PyArray_SetObjectsToNone`), which is what `np.empty` shows.
///
/// # Safety
/// The array must be writable and hold nothing yet.
pub unsafe fn none_fill(array: &RawArray) -> Result<()> {
    if !array.dtype.has_refs() || array.size() == 0 {
        return Ok(());
    }
    // SAFETY: as documented.
    unsafe { fill_objects(array, |vtable| Ok((vtable.none)())) }
}

unsafe fn fill_objects(
    array: &RawArray,
    make: impl FnOnce(&object::ObjectVTable) -> Result<ObjPtr>,
) -> Result<()> {
    let offsets: Vec<usize> = owners(&array.dtype)
        .into_iter()
        .filter(|o| o.1 == TypeNum::Object)
        .map(|o| o.0)
        .collect();
    if offsets.is_empty() {
        return Ok(());
    }
    let vtable = object::vtable()?;
    let object = make(vtable)?;
    let result =
        StridedLoop::new(&array.shape, [(array.data, &array.strides)]).for_each(|[p], [s], n| {
            for &offset in &offsets {
                let mut p = p.wrapping_add(offset);
                for _ in 0..n {
                    // SAFETY: within the array; the element holds nothing yet.
                    unsafe {
                        (vtable.incref)(object);
                        p.cast::<ObjPtr>().write_unaligned(object);
                    }
                    p = p.wrapping_offset(s);
                }
            }
            Ok(())
        });
    // SAFETY: drops the reference `make` returned.
    unsafe { (vtable.decref)(object) };
    result
}

/// Duplicates what one element owns after its bytes were copied verbatim from
/// another element: takes new references and clones strings
/// (`PyArray_Item_INCREF`).
///
/// # Safety
/// `item` must be a bitwise copy of a valid element whose original stays valid.
/// Packed offsets require a binding to the source string arena. Use
/// [`crate::transfer::copy_element`] when copying between string arrays.
pub unsafe fn adopt_copy(dtype: &DType, item: *mut u8) {
    for_each_owner(dtype, 0, &mut |offset, num| {
        let p = item.wrapping_add(offset);
        // SAFETY: `p` addresses an owning part of the element.
        unsafe {
            if num == TypeNum::Object {
                let object = p.cast::<ObjPtr>().read_unaligned();
                if !object.is_null()
                    && let Ok(vtable) = object::vtable()
                {
                    (vtable.incref)(object);
                }
            } else {
                vstring::adopt_copy(p);
            }
        }
    });
}
