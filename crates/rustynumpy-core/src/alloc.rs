//! Memory for array data.
//!
//! By default the data comes from the C allocator. Hosts can provide their own
//! policy for arrays. Temporary buffers continue to use the C allocator.

use crate::dims::Dims;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Order};
use crate::raw::{RawArray, is_aligned_for, strides_for};
use crate::refs;
use crate::shape::Resize;
use smallvec::SmallVec;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::OnceLock;

/// Host policy for allocating the element storage of an array. The buffer
/// retains it, even when the host changes the policy for new arrays.
///
/// # Safety
/// Implementations must follow the malloc/calloc/realloc/free contracts,
/// with alignment sufficient for any element. A failed reallocation must
/// leave the original block alive. They may be used on different threads.
pub unsafe trait DataAllocator: std::any::Any + std::fmt::Debug + Send + Sync {
    fn allocate(&self, size: usize, zeroed: bool) -> *mut u8;

    /// # Safety
    /// The block is exclusively owned and was allocated by this policy.
    unsafe fn resize(&self, ptr: *mut u8, size: usize) -> *mut u8;

    /// # Safety
    /// The block of this size is owned, unused and was allocated by this policy.
    unsafe fn free(&self, ptr: *mut u8, size: usize);
}

pub type Policy = Box<dyn DataAllocator>;
type CurrentPolicy = fn() -> Option<Policy>;
static POLICY: OnceLock<CurrentPolicy> = OnceLock::new();

/// Installs the host's context-local policy lookup. This is optional and
/// separate from the default policy, so ordinary Rust callers pay no callback.
pub fn install_allocator(lookup: CurrentPolicy) {
    POLICY.get_or_init(|| lookup);
}

/// An owned block of memory for array elements. It frees the bytes but knows
/// nothing of references inside them; whoever owns `object` data must release
/// those first.
#[derive(Debug)]
pub struct Buffer {
    ptr: NonNull<u8>,
    size: usize,
    policy: Option<Policy>,
    strings: Option<crate::vstring::Binding>,
}

// SAFETY: a Buffer is a uniquely owned allocation, like Box<[u8]>.
unsafe impl Send for Buffer {}
// SAFETY: shared access only exposes the address and size.
unsafe impl Sync for Buffer {}

#[cold]
fn out_of_memory(size: usize) -> Error {
    Error::memory(format!("Unable to allocate {}", human_size(size)))
}

/// Formats a byte count the way `_ArrayMemoryError` does.
pub fn human_size(bytes: usize) -> String {
    const UNITS: [&str; 7] = ["bytes", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let mut unit = ((bytes.max(1).ilog2()) / 10) as usize;
    let mut value = bytes as f64 / (1u64 << (10 * unit)) as f64;
    // Rounding to three digits can reach 1024 of the smaller unit.
    if unit < UNITS.len() - 1 && format!("{value:.0}") == "1024" {
        unit += 1;
        value /= 1024.0;
    }
    if unit == 0 {
        return format!("{bytes} bytes");
    }
    // Three significant digits, counted after rounding, but never dropping any
    // before the point (`%#.3g`).
    let mut text = format!("{value:.2}");
    if text.len() > 4 {
        text = format!("{value:.1}");
    }
    if text.len() > 4 {
        text = format!("{value:.0}.");
    }
    format!("{text} {}", UNITS[unit])
}

/// Even arrays without elements have a block of at least one byte.
fn request_size(size: usize) -> Result<usize> {
    // Even with five-level paging a single mapping cannot span the
    // x86-64 canonical-address gap. Some emulators abort in malloc
    // when given these sizes instead of returning a null pointer.
    #[cfg(target_arch = "x86_64")]
    if size >= 1usize << 56 {
        return Err(out_of_memory(size));
    }
    Ok(size.max(1))
}

/// Request at least 16 bytes from the C allocator for alignment. Host
/// allocators must align even smaller blocks and receive their exact size.
fn rounded(size: usize) -> Result<usize> {
    Ok(request_size(size)?.max(16))
}

impl Buffer {
    /// Allocates uninitialised memory.
    pub fn uninit(size: usize) -> Result<Buffer> {
        // SAFETY: malloc has no preconditions.
        let ptr = unsafe { libc::malloc(rounded(size)?) } as *mut u8;
        Ok(Buffer {
            ptr: NonNull::new(ptr).ok_or_else(|| out_of_memory(size))?,
            size,
            policy: None,
            strings: None,
        })
    }

    /// Allocates zeroed memory, lazily for large sizes.
    pub fn zeroed(size: usize) -> Result<Buffer> {
        // SAFETY: calloc has no preconditions.
        let ptr = unsafe { libc::calloc(rounded(size)?, 1) } as *mut u8;
        Ok(Buffer {
            ptr: NonNull::new(ptr).ok_or_else(|| out_of_memory(size))?,
            size,
            policy: None,
            strings: None,
        })
    }

    fn for_array(size: usize, zeroed: bool) -> Result<Buffer> {
        let Some(policy) = POLICY.get().and_then(|current| current()) else {
            return if zeroed {
                Self::zeroed(size)
            } else {
                Self::uninit(size)
            };
        };
        let ptr = NonNull::new(policy.allocate(request_size(size)?, zeroed))
            .ok_or_else(|| out_of_memory(size))?;
        Ok(Buffer {
            ptr,
            size,
            policy: Some(policy),
            strings: None,
        })
    }

    /// Transfer the array's string arena binding to a host together with
    /// the data block. The host keeps it until just before freeing the data.
    pub fn take_strings(&mut self) -> Option<crate::vstring::Binding> {
        self.strings.take()
    }

    /// Grows or shrinks the block, keeping its contents.
    pub fn resize(&mut self, size: usize) -> Result<()> {
        let needed = if self.policy.is_some() {
            request_size(size)?
        } else {
            rounded(size)?
        };
        let rebind = self.strings.as_mut().map(crate::vstring::Binding::resizing);
        // SAFETY: the matching policy is kept with the block.
        let ptr = unsafe {
            match &self.policy {
                Some(policy) => policy.resize(self.ptr.as_ptr(), needed),
                None => libc::realloc(self.ptr.as_ptr().cast(), needed).cast(),
            }
        };
        if let Some(rebind) = rebind {
            rebind(ptr, size);
        }
        self.ptr = NonNull::new(ptr).ok_or_else(|| out_of_memory(size))?;
        self.size = size;
        Ok(())
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Transfers ownership of a plain C allocation.
    ///
    /// # Panics
    /// When a custom host policy owns the allocation. Use `into_raw_parts`
    /// in a host which supports custom allocation.
    pub fn into_raw(self) -> *mut u8 {
        assert!(self.policy.is_none());
        self.into_raw_parts().0
    }

    /// Transfers ownership together with the matching deallocator.
    pub fn into_raw_parts(mut self) -> (*mut u8, Option<Policy>) {
        let ptr = self.ptr.as_ptr();
        let policy = self.policy.take();
        drop(self.strings.take());
        std::mem::forget(self);
        (ptr, policy)
    }

    /// Takes ownership of a block.
    ///
    /// # Safety
    /// `ptr` must come from the C allocator (`malloc`, `calloc`, `realloc`), be
    /// at least `size` bytes, and not be owned by anyone else.
    pub unsafe fn from_raw(ptr: NonNull<u8>, size: usize) -> Buffer {
        Buffer {
            ptr,
            size,
            policy: None,
            strings: None,
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        drop(self.strings.take());
        // SAFETY: the matching policy is kept with the block.
        unsafe {
            match &self.policy {
                Some(policy) => policy.free(self.ptr.as_ptr(), self.size.max(1)),
                None => libc::free(self.ptr.as_ptr().cast()),
            }
        }
    }
}

/// A freshly allocated array: its description together with the memory behind it.
///
/// Dropping one releases any object references its elements hold. The Python
/// extension takes it apart with [`Allocated::into_parts`] to build an `ndarray`;
/// `Array` in the crate `rustynumpy` wraps it for Rust callers.
#[derive(Debug)]
pub struct Allocated {
    raw: RawArray,
    buffer: ManuallyDrop<Buffer>,
}

// SAFETY: uniquely owned memory. Object elements follow the host's rules for
// moving references between threads, which require its interpreter lock.
unsafe impl Send for Allocated {}
// SAFETY: shared access only exposes the description of the array.
unsafe impl Sync for Allocated {}

impl Allocated {
    /// Allocates without initialising. Elements that hold references start out
    /// zeroed, which every operation understands as "nothing here yet".
    pub fn uninit(shape: &[isize], dtype: DType, order: Order) -> Result<Allocated> {
        Allocated::in_order(shape, dtype, order, false)
    }

    /// Allocates an array of zeros: `0`, `0.0`, `False`, `""`, and the integer 0
    /// for objects.
    pub fn zeros(shape: &[isize], dtype: DType, order: Order) -> Result<Allocated> {
        let out = Allocated::in_order(shape, dtype, order, true)?;
        // SAFETY: the array is freshly allocated and exclusively ours.
        unsafe { refs::zero_fill(&out.raw)? };
        Ok(out)
    }

    fn in_order(shape: &[isize], dtype: DType, order: Order, zeroed: bool) -> Result<Allocated> {
        let (buffer, dtype) = memory_for(shape, dtype, zeroed)?;
        let (itemsize, alignment) = (dtype.itemsize(), dtype.alignment());
        let strides = match buffer.size() {
            // Without elements NumPy reports zero strides.
            0 => Dims::from_elem(0, shape.len()),
            _ => strides_for(shape, itemsize, order),
        };
        let mut raw = RawArray {
            data: buffer.as_ptr(),
            shape: Dims::from_slice(shape),
            strides,
            dtype,
            flags: ArrayFlags::WRITEABLE,
        };
        raw.set_order(order);
        // The block starts at an address for elements of any dtype.
        let is_aligned = itemsize & alignment.saturating_sub(1) == 0
            || is_aligned_for(raw.data, shape, &raw.strides, alignment);
        raw.flags.set(ArrayFlags::ALIGNED, is_aligned);
        Ok(Allocated {
            raw,
            buffer: ManuallyDrop::new(buffer),
        })
    }

    /// Allocates an array with the memory layout of `prototype`
    /// (`PyArray_NewLikeArrayWithShape`). `shape` and `dtype` default to the
    /// prototype's.
    pub fn like(
        prototype: &RawArray,
        order: Order,
        dtype: Option<DType>,
        shape: Option<&[isize]>,
    ) -> Result<Allocated> {
        let dtype = dtype.unwrap_or_else(|| prototype.dtype.clone());
        let shape = shape.unwrap_or(&prototype.shape);
        match order_like(prototype, order, shape.len()) {
            Order::Keep => {
                let strides = strides_like(prototype, order, dtype.itemsize(), shape);
                Allocated::with_strides(shape, &strides, dtype, false)
            }
            order => Allocated::uninit(shape, dtype, order),
        }
    }

    /// Allocates exactly the bytes a contiguous array of this shape needs. The strides are a
    /// permutation of contiguous ones, or put some elements in the same place.
    ///
    /// # Panics
    /// If an element were outside of this memory, or two that own memory in the same place.
    pub fn with_strides(
        shape: &[isize],
        strides: &[isize],
        dtype: DType,
        zeroed: bool,
    ) -> Result<Allocated> {
        let (buffer, dtype) = memory_for(shape, dtype, zeroed)?;
        let no_strides: Dims;
        let strides = if buffer.size() == 0 {
            // See above.
            no_strides = Dims::from_elem(0, shape.len());
            &no_strides
        } else {
            assert_inside(shape, strides, &dtype);
            strides
        };
        let raw = RawArray::new(buffer.as_ptr(), shape, strides, dtype, true);
        Ok(Allocated {
            raw,
            buffer: ManuallyDrop::new(buffer),
        })
    }

    #[inline]
    pub fn raw(&self) -> &RawArray {
        &self.raw
    }

    /// Changes how the memory is described without touching it, for results
    /// that are computed in one shape and returned in another.
    ///
    /// # Panics
    /// If there are more elements than before, or the strides do not fit, see
    /// [`Allocated::with_strides`].
    pub fn set_layout(&mut self, shape: &[isize], strides: &[isize]) {
        let raw = &self.raw;
        let itemsize = raw.dtype.itemsize();
        let is_inside = |nbytes| nbytes <= raw.size() * itemsize;
        assert!(allocation_size(shape, itemsize).is_ok_and(is_inside));
        assert_eq!(shape.len(), strides.len());
        if !shape.contains(&0) && itemsize != 0 {
            assert_inside(shape, strides, &raw.dtype);
        }
        self.raw = RawArray::new(raw.data, shape, strides, raw.dtype.clone(), true);
    }

    /// `arr.resize(shape)`: changes the number of elements in place. They keep their order in
    /// memory. Surplus ones are dropped, and new ones are zero.
    pub fn resize(&mut self, shape: &[isize]) -> Result<()> {
        let Allocated { raw, buffer } = self;
        raw.flags |= ArrayFlags::OWNDATA;
        // SAFETY: the memory is ours alone.
        let result = Resize::new(raw, shape).and_then(|resize| unsafe {
            resize.run(raw, |_, size| match buffer.resize(size) {
                Ok(()) => buffer.as_ptr(),
                Err(_) => std::ptr::null_mut(),
            })
        });
        raw.flags = raw.flags.without(ArrayFlags::OWNDATA);
        result
    }

    /// Hands over the memory and, with it, any references in the elements.
    pub fn into_parts(self) -> (RawArray, Buffer) {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped or used again.
        unsafe {
            (
                std::ptr::read(&this.raw),
                ManuallyDrop::take(&mut this.buffer),
            )
        }
    }
}

impl std::ops::Deref for Allocated {
    type Target = RawArray;
    fn deref(&self) -> &RawArray {
        &self.raw
    }
}

impl std::borrow::Borrow<RawArray> for Allocated {
    fn borrow(&self) -> &RawArray {
        &self.raw
    }
}

impl Drop for Allocated {
    fn drop(&mut self) {
        if self.raw.dtype.has_refs() {
            // SAFETY: the elements are ours, and every element is either valid
            // or zeroed.
            unsafe { refs::clear(&self.raw) };
        }
        // SAFETY: not used after this.
        unsafe { ManuallyDrop::drop(&mut self.buffer) }
    }
}

/// The memory for an array, and the dtype that belongs to it from now on.
fn memory_for(shape: &[isize], dtype: DType, zeroed: bool) -> Result<(Buffer, DType)> {
    dtype.check_storage()?;
    let nbytes = allocation_size(shape, dtype.itemsize())?;
    let dtype = crate::vstring::claim(dtype)?;
    let mut buffer = Buffer::for_array(nbytes, zeroed || dtype.needs_init())
        .map_err(|_| array_memory_error(shape, &dtype, nbytes))?;
    if let Some(info) = dtype.vstring_info() {
        buffer.strings = Some(crate::vstring::Binding::new(
            buffer.as_ptr(),
            nbytes,
            info.arena.clone(),
        ));
    }
    Ok((buffer, dtype))
}

/// Panics unless all elements are inside the memory that a contiguous array of this shape has.
/// Those that own memory must also be in different places, because each of them is dropped.
#[inline]
fn assert_inside(shape: &[isize], strides: &[isize], dtype: &DType) {
    assert_eq!(shape.len(), strides.len());
    let mut expected = dtype.itemsize() as isize;
    for (&dim, &stride) in shape.iter().zip(strides).rev() {
        if dim != 1 && stride != expected {
            return assert_inside_in_any_order(shape, strides, dtype);
        }
        expected *= dim;
    }
}

fn assert_inside_in_any_order(shape: &[isize], strides: &[isize], dtype: &DType) {
    let itemsize = dtype.itemsize() as isize;
    let axes = shape.iter().copied().zip(strides.iter().copied());
    let mut axes: SmallVec<[(isize, isize); 8]> = axes.filter(|(dim, _)| *dim != 1).collect();
    axes.sort_unstable_by_key(|(_, stride)| *stride);
    let mut contiguous = itemsize;
    let mut end = Some(itemsize);
    for (dim, stride) in axes {
        assert!(
            stride == contiguous || stride >= 0 && !dtype.has_refs(),
            "{strides:?} does not fit {shape:?}"
        );
        contiguous *= dim;
        end = stride
            .checked_mul(dim - 1)
            .and_then(|last| end?.checked_add(last));
    }
    let is_inside = end.is_some_and(|end| end <= contiguous);
    assert!(is_inside, "{strides:?} does not fit {shape:?}");
}

/// Bytes needed for an array, checking for overflow as if zero-length axes had
/// length 1 so that the error does not depend on which axis is empty.
pub fn allocation_size(shape: &[isize], itemsize: usize) -> Result<usize> {
    if shape.len() > crate::MAXDIMS {
        return Err(Error::value(format!(
            "number of dimensions must be within [0, {}]",
            crate::MAXDIMS
        )));
    }
    let mut nbytes = itemsize as isize;
    let mut is_empty = false;
    for &dim in shape {
        if dim == 0 {
            is_empty = true;
            continue;
        }
        if dim < 0 {
            return Err(Error::value("negative dimensions are not allowed"));
        }
        nbytes = nbytes.checked_mul(dim).ok_or_else(|| {
            Error::value(
                "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.",
            )
        })?;
    }
    Ok(if is_empty { 0 } else { nbytes as usize })
}

#[cold]
fn array_memory_error(shape: &[isize], dtype: &DType, nbytes: usize) -> Error {
    Error::array_memory(nbytes, shape, dtype)
}

/// The order in which `np.empty_like(prototype, order=order)` lays out an array with
/// `ndim` dimensions: `C`, `F`, or `Keep` if the axes are to stay in another one.
pub fn order_like(prototype: &RawArray, order: Order, ndim: usize) -> Order {
    let (is_c, is_f) = (prototype.is_c_contiguous(), prototype.is_f_contiguous());
    match order {
        Order::Keep if ndim != prototype.ndim() || ndim <= 1 || is_c => Order::C,
        Order::Keep if is_f => Order::F,
        Order::Any if is_f && !is_c => Order::F,
        Order::Any => Order::C,
        order => order,
    }
}

/// The strides `np.empty_like(prototype, order=order, shape=shape)` uses. With
/// `Keep`, axes stay in the prototype's memory order without gaps.
pub fn strides_like(prototype: &RawArray, order: Order, itemsize: usize, shape: &[isize]) -> Dims {
    let order = order_like(prototype, order, shape.len());
    if order != Order::Keep {
        return strides_for(shape, itemsize, order);
    }
    let mut strides = Dims::from_elem(0, shape.len());
    let mut stride = itemsize as isize;
    for &axis in sorted_stride_perm(&prototype.strides).iter().rev() {
        strides[axis] = stride;
        stride = stride.wrapping_mul(shape[axis]);
    }
    strides
}

/// Axes from largest to smallest absolute stride; ties keep C order
/// (`PyArray_CreateSortedStridePerm`).
pub fn sorted_stride_perm(strides: &[isize]) -> smallvec::SmallVec<[usize; 4]> {
    let mut perm: smallvec::SmallVec<[usize; 4]> = (0..strides.len()).collect();
    // Meaningless strides may be the smallest integer, which stays negative in C, too.
    perm.sort_by_key(|&axis| std::cmp::Reverse(strides[axis].wrapping_abs()));
    perm
}

#[cfg(test)]
mod tests {
    use super::{Allocated, allocation_size, human_size};
    use crate::DType;
    use crate::flags::Order;
    use crate::raw::{RawArray, strides_for};
    use std::panic::catch_unwind;

    /// Safe code cannot describe memory that is not there, nor the same element twice.
    #[test]
    fn layouts_of_allocations() {
        // Strings, whose memory is released through this description.
        let strings = || "T".parse::<DType>().unwrap();
        let new = |shape: &[isize], strides: &[isize]| {
            catch_unwind(|| drop(Allocated::with_strides(shape, strides, strings(), true))).is_ok()
        };
        assert!(new(&[2, 3], &[48, 16]));
        assert!(new(&[2, 3], &[16, 32]));
        assert!(new(&[3, 1, 2], &[32, 0, 16]));
        assert!(new(&[2, 3, 4], &[64, 128, 16]));
        assert!(new(&[0, 3], &[5, 7]));
        assert!(new(&[], &[]));
        assert!(!new(&[2], &[4096]));
        assert!(!new(&[2], &[-16]));
        assert!(!new(&[2, 3], &[16, 16]));
        assert!(!new(&[2, 3], &[0, 16]));
        assert!(!new(&[2, 3], &[48]));

        // Numbers can be in the same place, but not outside.
        let new = |shape: &[isize], strides: &[isize]| {
            let array = || Allocated::with_strides(shape, strides, DType::of::<f64>(), true);
            catch_unwind(|| drop(array())).is_ok()
        };
        assert!(new(&[2, 3], &[24, 8]));
        assert!(new(&[2, 3], &[0, 0]));
        assert!(new(&[2, 3], &[8, 0]));
        assert!(new(&[2, 3], &[8, 16]));
        assert!(!new(&[2, 3], &[8, 24]));
        assert!(!new(&[2, 3], &[-8, 16]));
        assert!(!new(&[2, 3], &[isize::MAX, 8]));
        assert!(!new(&[2, 3], &[24]));

        let change = |shape: &[isize], strides: &[isize]| {
            catch_unwind(|| {
                let mut array = Allocated::zeros(&[2, 3], strings(), Order::C).unwrap();
                array.set_layout(shape, strides);
            })
            .is_ok()
        };
        assert!(change(&[3, 2], &[16, 48]));
        assert!(change(&[6], &[16]));
        assert!(change(&[4], &[16]));
        assert!(change(&[0], &[16]));
        assert!(!change(&[7], &[16]));
        assert!(!change(&[1000], &[16]));
        assert!(!change(&[3], &[32]));
        assert!(!change(&[-1, -6], &[16, 16]));
        assert!(!change(&[isize::MAX, 2], &[16, 16]));
    }

    /// New arrays are described as [`RawArray::new`] would do it.
    #[test]
    fn descriptions_of_allocations() {
        let packed = vec![("a", DType::of::<u8>()), ("b", DType::of::<f64>())];
        let dtypes = [
            DType::of::<f64>(),
            DType::of::<u8>(),
            "S3".parse().unwrap(),
            "S0".parse().unwrap(),
            DType::structured(packed.clone(), false).unwrap(),
            DType::structured(packed, true).unwrap(),
        ];
        let shapes: [&[isize]; 9] = [
            &[],
            &[0],
            &[5],
            &[2, 3],
            &[1, 3, 1],
            &[2, 0, 3],
            &[4, 1, 2, 3],
            &[1],
            &[0, 1],
        ];
        for (dtype, shape) in dtypes
            .iter()
            .flat_map(|d| shapes.iter().map(move |s| (d, s)))
        {
            for order in [Order::C, Order::F, Order::Any, Order::Keep] {
                let array = Allocated::uninit(shape, dtype.clone(), order).unwrap();
                let strides = &array.strides;
                let mut expected = RawArray::new(array.data, shape, strides, dtype.clone(), true);
                expected.set_order(order);
                assert_eq!(array.flags, expected.flags, "{dtype:?} {shape:?} {order:?}");
                if array.nbytes() != 0 {
                    let expected = strides_for(shape, dtype.itemsize(), order);
                    assert_eq!(*strides, expected);
                }
                let zeros = Allocated::zeros(shape, dtype.clone(), order).unwrap();
                assert_eq!((&zeros.strides, zeros.flags), (strides, array.flags));
            }
        }
        // np.zeros((2, 0, 3)).strides
        assert_eq!(
            Allocated::uninit(&[2, 0, 3], DType::of::<f64>(), Order::C)
                .unwrap()
                .strides[..],
            [0; 3]
        );
    }

    #[test]
    fn sizes_read_like_numpys() {
        assert_eq!(human_size(1), "1 bytes");
        assert_eq!(human_size(1023), "1023 bytes");
        assert_eq!(human_size(1024), "1.00 KiB");
        assert_eq!(human_size(1024 * 1024 - 1), "1.00 MiB");
        assert_eq!(human_size((1024.0 * 1024.0 * 123.4) as usize), "123. MiB");
        assert_eq!(human_size(1 << 60), "1.00 EiB");
        assert_eq!(human_size(1152), "1.12 KiB");
        assert_eq!(human_size(10_234), "9.99 KiB");
        assert_eq!(human_size(10_239), "10.0 KiB");
        assert_eq!(human_size(102_348), "99.9 KiB");
        assert_eq!(human_size(102_399), "100. KiB");
        assert_eq!(human_size(1023 * 1024), "1023. KiB");
    }

    #[test]
    fn sizes_that_do_not_fit() {
        const N: isize = 1 << 40;
        let message = |shape: &[isize], itemsize| match allocation_size(shape, itemsize) {
            Ok(size) => size.to_string(),
            Err(error) => error.message().split(';').next().unwrap().to_owned(),
        };
        assert_eq!(message(&[3, 4], 8), "96");
        assert_eq!(message(&[3, 0, 4], 8), "0");
        assert_eq!(message(&[N, N, 0], 8), "array is too big");
        // Items without bytes never need too much memory.
        assert_eq!(message(&[N, N], 0), "0");
        // The first problem counts.
        assert_eq!(message(&[N, N, -1], 8), "array is too big");
        assert_eq!(message(&[0, -1], 8), "negative dimensions are not allowed");
    }
}
