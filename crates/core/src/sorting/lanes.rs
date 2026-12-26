//! Sorting all lanes of an array along one axis (`_new_sortlike` and `_new_argsortlike` of
//! `multiarray/item_selection.c`).

use super::kernel::{Kernel, Task, stops_at_errors};
use crate::args::{Dims, Order, Strides};
use crate::array::NdArray;
use crate::cast::{CastLoop, CastOpts, get_cast};
use crate::dtype::{DType, TypeNum};
use crate::err;
use crate::error::{ErrorKind, Result};
use crate::storage::Storage;
use crate::strided::{LoopNest, NestOrder};

/// Do copies of elements need references of their own while they are compared? Comparing
/// objects can run any code, which may change the array. Comparing strings cannot, so their
/// bits may be moved to a buffer and back.
fn needs_references(dtype: &DType) -> bool {
    dtype.is_refcounted() && dtype.num() != TypeNum::VString
}

/// Aligned memory for the elements of one lane.
pub(super) struct LaneBuffer(Storage);

impl LaneBuffer {
    /// Room for `n` elements. If they need references of their own, they are zero and belong
    /// to the buffer. Others are uninitialised and must be written before they are read.
    pub(super) unsafe fn new(dtype: &DType, n: usize) -> Result<LaneBuffer> {
        let refs = needs_references(dtype);
        let storage = n.checked_mul(dtype.itemsize()).and_then(|nbytes| {
            if refs { Storage::zeroed(nbytes) } else { unsafe { Storage::uninit(nbytes) } }
        });
        let mut storage = storage.ok_or_else(|| err!(Memory, ""))?;
        if refs {
            storage.set_items(dtype, n);
        }
        Ok(LaneBuffer(storage))
    }

    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }
}

/// Call `f` with the pointers to the first elements of every lane, in C order.
///
/// # Safety
/// `f` gets pointers into the arrays, which have the same shape. It has to respect who else
/// uses the memory.
pub(super) unsafe fn for_each_lane<const N: usize>(
    arrays: [&NdArray; N],
    axis: usize,
    mut f: impl FnMut([*mut u8; N]) -> Result<()>,
) -> Result<()> {
    let shape = arrays[0].shape();
    if shape.len() == 1 {
        return f(arrays.map(NdArray::data_ptr));
    }
    let mut outer = Dims::from_slice(shape);
    outer.remove(axis);
    let strides = arrays.map(|a| {
        let mut strides = Strides::from_slice(a.strides());
        strides.remove(axis);
        strides
    });
    let ops: [_; N] = std::array::from_fn(|i| (arrays[i].data_ptr(), &strides[i][..]));
    let nest = LoopNest::new(&outer, &ops, NestOrder::C);
    // SAFETY: these are the layouts of the arrays without one axis.
    unsafe {
        nest.run(|ptrs, steps, n| {
            for i in 0..n as isize {
                f(std::array::from_fn(|k| ptrs[k].wrapping_offset(i * steps[k])))?;
            }
            Ok(())
        })
    }
}

/// How the elements of a lane get into native byte order and next to each other.
struct Lanes {
    /// Dtype of the elements as the kernels need them.
    dtype: DType,
    n: usize,
    step: isize,
    /// Whether NumPy sorts copies of the lanes.
    copies: bool,
}

impl Lanes {
    fn new(a: &NdArray, axis: usize) -> Lanes {
        let dtype = a.dtype();
        let step = a.strides()[axis];
        let swapped = dtype.is_swapped();
        Lanes {
            dtype: if swapped { dtype.to_native() } else { dtype.clone() },
            n: a.shape()[axis],
            step,
            copies: swapped || !a.is_aligned() || step != dtype.itemsize() as isize,
        }
    }

    /// Nothing to sort?
    fn is_trivial(&self, a: &NdArray) -> bool {
        self.n <= 1 || a.size() == 0
    }
}

/// The dtype to use for copies of elements: dates are integers if their unit stays the same.
fn moved_as(dtype: &DType) -> DType {
    match dtype.num() {
        num if num.is_datetime() => DType::I64.with_byteorder(dtype.byteorder()),
        _ => dtype.clone(),
    }
}

/// A way to copy elements between a lane and a buffer.
pub(super) enum Transfer {
    Cast(CastLoop),
    /// Elements of this size, bit by bit.
    Bits(usize),
}

impl Transfer {
    /// Both dtypes are the same except for their byte order.
    pub(super) fn new(from: &DType, to: &DType) -> Result<Transfer> {
        Ok(match from.num() {
            TypeNum::VString => Transfer::Bits(from.itemsize()),
            _ => Transfer::Cast(get_cast(&moved_as(from), &moved_as(to), CastOpts::default())?),
        })
    }

    /// # Safety
    /// As for a [`CastFn`](crate::cast::CastFn). The copies of strings must not be used
    /// longer than the strings themselves, nor released as well.
    pub(super) unsafe fn copy(
        &self,
        from: *const u8,
        from_step: isize,
        to: *mut u8,
        to_step: isize,
        n: usize,
    ) -> Result<()> {
        match self {
            Transfer::Cast(cast) => unsafe { cast.call(from, from_step, to, to_step, n) },
            &Transfer::Bits(size) => {
                for i in 0..n as isize {
                    let (from, to) =
                        (from.wrapping_offset(i * from_step), to.wrapping_offset(i * to_step));
                    unsafe { from.copy_to_nonoverlapping(to, size) };
                }
                Ok(())
            }
        }
    }
}

/// A buffer for the elements of a lane with the loops to fill it and to store it.
struct Exchange<'a> {
    lanes: &'a Lanes,
    buffer: LaneBuffer,
    load: Transfer,
    store: Option<Transfer>,
}

impl<'a> Exchange<'a> {
    fn new(lanes: &'a Lanes, dtype: &DType, stores: bool) -> Result<Exchange<'a>> {
        let native = &lanes.dtype;
        Ok(Exchange {
            // SAFETY: `load` is called first.
            buffer: unsafe { LaneBuffer::new(native, lanes.n)? },
            load: Transfer::new(dtype, native)?,
            store: stores.then(|| Transfer::new(native, dtype)).transpose()?,
            lanes,
        })
    }

    /// # Safety
    /// `lane` must point to a lane that can be read.
    unsafe fn load(&self, lane: *const u8) -> Result<*mut u8> {
        let (data, size) = (self.buffer.as_ptr(), self.lanes.dtype.itemsize() as isize);
        unsafe { self.load.copy(lane, self.lanes.step, data, size, self.lanes.n) }?;
        Ok(data)
    }

    /// # Safety
    /// `lane` must point to a lane that can be written.
    unsafe fn store(&self, lane: *mut u8) -> Result<()> {
        let (data, size) = (self.buffer.as_ptr(), self.lanes.dtype.itemsize() as isize);
        let store = self.store.as_ref().expect("created for sorting");
        unsafe { store.copy(data, size, lane, self.lanes.step, self.lanes.n) }
    }
}

/// Sort or partition every lane of `a` along `axis` in place. Elements are compared as
/// `order`, which is the dtype of `a` except for the order of its fields.
pub(super) fn sort_lanes(a: &NdArray, axis: usize, order: &DType, task: Task) -> Result<()> {
    let lanes = Lanes::new(a, axis);
    if lanes.is_trivial(a) {
        return Ok(());
    }
    let native = if order.is_swapped() { &lanes.dtype } else { order };
    let kernel = Kernel::new(native);
    let exchange = (lanes.copies || needs_references(&lanes.dtype))
        .then(|| Exchange::new(&lanes, a.dtype(), true))
        .transpose()?;
    let stops = stops_at_errors(order);
    let mut error = None;
    // SAFETY: the lanes belong to a writeable array. What is sorted where it is holds no
    // references that a comparison could release. What is in the buffer is our own, or strings
    // that stay in the array until they are stored in another order.
    unsafe {
        for_each_lane([a], axis, |[lane]| {
            let data = match &exchange {
                Some(exchange) => exchange.load(lane)?,
                None => lane,
            };
            let sorted = kernel.sort(data, lanes.n, task);
            // After an error the array looks as in NumPy, which sorts contiguous lanes in
            // place, but writes others only when they are done.
            if let Some(exchange) = &exchange
                && (sorted.is_ok() || !stops || !lanes.copies)
            {
                exchange.store(lane)?;
            }
            match sorted {
                Err(e) if !stops && e.kind() != ErrorKind::Memory => {
                    error.get_or_insert(e);
                    Ok(())
                }
                sorted => sorted,
            }
        })?;
    }
    error.map_or(Ok(()), Err)
}

/// Indices that sort or partition every lane of `a`, as a new `int64` array.
pub(super) fn argsort_lanes(
    a: &NdArray,
    axis: usize,
    order: &DType,
    task: Task,
) -> Result<NdArray> {
    let lanes = Lanes::new(a, axis);
    if lanes.is_trivial(a) {
        return NdArray::zeros(a.shape(), DType::I64);
    }
    // SAFETY: every lane of the result is written below.
    let out = unsafe { NdArray::uninit_numbers(a.shape(), &DType::I64, Order::C)? };
    let native = if order.is_swapped() { &lanes.dtype } else { order };
    let kernel = Kernel::new(native);
    let exchange = lanes.copies.then(|| Exchange::new(&lanes, a.dtype(), false)).transpose()?;
    let indices = Indices::new(&out, axis)?;
    // SAFETY: the kernels only read the elements, and nobody else knows the result.
    unsafe {
        for_each_lane([a, &out], axis, |[lane, out]| {
            let data = match &exchange {
                Some(exchange) => exchange.load(lane)?,
                None => lane,
            };
            let idx = indices.start(out);
            kernel.argsort(data, idx, lanes.n, task)?;
            indices.finish(out);
            Ok(())
        })?;
    }
    Ok(out)
}

/// The lanes of a result with indices. They are sorted in a buffer unless they are
/// contiguous.
pub(super) struct Indices {
    n: usize,
    step: isize,
    buffer: Option<LaneBuffer>,
}

impl Indices {
    pub(super) fn new(out: &NdArray, axis: usize) -> Result<Indices> {
        let (n, step) = (out.shape()[axis], out.strides()[axis]);
        let contiguous = step == size_of::<i64>() as isize;
        // SAFETY: `start` fills the buffer.
        let buffer = (!contiguous).then(|| unsafe { LaneBuffer::new(&DType::I64, n) });
        Ok(Indices { n, step, buffer: buffer.transpose()? })
    }

    /// Indices counting up from 0 for the lane at `out`.
    ///
    /// # Safety
    /// `out` must point to a lane of the array.
    pub(super) unsafe fn start(&self, out: *mut u8) -> *mut i64 {
        let idx = self.buffer.as_ref().map_or(out, LaneBuffer::as_ptr).cast::<i64>();
        for i in 0..self.n {
            unsafe { idx.add(i).write(i as i64) };
        }
        idx
    }

    /// Store the indices in the lane at `out`.
    ///
    /// # Safety
    /// `out` must point to the lane for which they were made.
    pub(super) unsafe fn finish(&self, out: *mut u8) {
        let Some(buffer) = &self.buffer else { return };
        let idx = buffer.as_ptr().cast::<i64>();
        for i in 0..self.n {
            let to = out.wrapping_offset(i as isize * self.step).cast::<i64>();
            unsafe { to.write(idx.add(i).read()) };
        }
    }
}
