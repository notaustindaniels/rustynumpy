//! C's opaque NpyIter. The actual iterator is shared with the Python
//! implementation. C consumers cache pointers returned by the getters,
//! including across next(), resets and buffer changes. Keep these addresses
//! fixed for the lifetime of each handle.

use super::*;
use crate::array::coercion::discover_for_iterator;
use crate::array::ctors::{Memory, view_memory};
use crate::array::object::{discard_writeback, resolve_writeback, writing_to};
use crate::iter::nditer::finish_operands;
use rustynumpy_core::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use std::ffi::CString;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,
        223=>transfer_flags,224=>single,225=>multi,226=>advanced,227=>copy,228=>deallocate,
        229=>delayed,230=>external,231=>enable_external,232=>inner_strides,233=>inner_size,
        234=>reset,235=>reset_base,236=>reset_range,237=>ndim,238=>nop,239=>get_next,
        240=>size,241=>index_range,242=>iter_index,243=>goto_iter,244=>has_multi,
        245=>get_shape,246=>get_multi,247=>goto_multi,248=>remove_multi,249=>has_index,
        250=>buffered,251=>grow_inner,252=>buffer_size,253=>index_ptr,254=>goto_index,
        255=>data,256=>descriptors,257=>operands,258=>view,259=>access::<false>,
        260=>access::<true>,261=>debug,262=>needs_api,263=>fixed_strides,264=>remove_axis,
        265=>axis_strides,266=>requires_buffering,267=>initial,268=>compatible,281=>first_visit,
    );
}

type Iter = *mut Handle;
type Message = *mut *const c_char;

struct Handle {
    engine: NdIter,
    arrays: Vec<Pinned>,
    // The C arrays borrow from arrays and owners. Do not cast the Rust
    // containers themselves to PyObject **.
    _owners: Vec<Py<PyDescr>>,
    operands: Box<[Object]>,
    descriptors: Box<[Object]>,
    data: Box<[*mut u8]>,
    initial: Box<[*mut u8]>,
    strides: Box<[isize]>,
    inner_size: isize,
    index: isize,
    message: Option<CString>,
}

impl Handle {
    fn new(py: Python<'_>, engine: NdIter, arrays: Vec<Pinned>) -> Iter {
        let owners = engine
            .dtypes()
            .iter()
            .map(|d| PyDescr::from_dtype(py, d).unbind())
            .collect::<Vec<_>>();
        let descriptors = owners.iter().map(Py::as_ptr).collect();
        let operands = arrays.iter().map(|a| a.bind(py).as_ptr()).collect();
        let n = engine.nop();
        let mut handle = Box::new(Self {
            engine,
            arrays,
            _owners: owners,
            operands,
            descriptors,
            data: vec![null_mut(); n].into_boxed_slice(),
            initial: vec![null_mut(); n].into_boxed_slice(),
            strides: vec![0; n].into_boxed_slice(),
            inner_size: 0,
            index: 0,
            message: None,
        });
        handle.refresh();
        Box::into_raw(handle)
    }

    fn refresh_position(&mut self) {
        self.data.copy_from_slice(self.engine.data_ptrs());
        self.inner_size = self.engine.inner_size();
        self.index = self.engine.index().unwrap_or(0);
    }

    fn refresh(&mut self) {
        self.initial
            .copy_from_slice(self.engine.initial_data_ptrs());
        self.strides.copy_from_slice(self.engine.inner_strides());
        self.refresh_position();
    }
}

unsafe extern "C" fn single(a: Object, flags: u32, layout: c_int, rule: c_int, dt: Object) -> Iter {
    let op = flags & 0xffff0000;
    // SAFETY: one operand and one optional requested dtype.
    unsafe { multi(1, &a, flags & 0xffff, layout, rule, &op, &dt) }
}

unsafe extern "C" fn multi(
    n: c_int,
    arrays: *const Object,
    flags: u32,
    layout: c_int,
    rule: c_int,
    ops: *const u32,
    dt: *const Object,
) -> Iter {
    // SAFETY: no explicit operand axes, iteration shape or buffer length.
    unsafe {
        advanced(
            n,
            arrays,
            flags,
            layout,
            rule,
            ops,
            dt,
            -1,
            null_mut(),
            null_mut(),
            0,
        )
    }
}

unsafe extern "C" fn advanced(
    n: c_int,
    arrays: *const Object,
    flags: u32,
    layout: c_int,
    rule: c_int,
    ops: *const u32,
    dt: *const Object,
    nd: c_int,
    axes: *const *const c_int,
    dims: *const isize,
    buffer: isize,
) -> Iter {
    boundary(null_mut(), |py| {
        if !(1..=64).contains(&n) || arrays.is_null() {
            return Err(PyValueError::new_err("invalid number of iterator operands"));
        }
        if !(-1..=64).contains(&nd) {
            return Err(PyValueError::new_err(
                "invalid number of iterator dimensions",
            ));
        }
        let n = n as usize;
        let ndim = usize::try_from(nd).ok();
        let mut operands = Vec::with_capacity(n);
        let mut inputs = Vec::with_capacity(n);
        let mut op_flags = Vec::with_capacity(n);
        // SAFETY: the caller supplies n entries in each non-null vector.
        let items = unsafe { slice(arrays, n) };
        for (i, &item) in items.iter().enumerate() {
            let value = (!item.is_null()).then(|| array(py, item)).transpose()?;
            let flags = if ops.is_null() {
                OpFlags::READONLY
            } else {
                OpFlags(unsafe { *ops.add(i) })
            };
            let requested = if dt.is_null() {
                null_mut()
            } else {
                unsafe { *dt.add(i) }
            };
            let dtype = if requested.is_null() {
                None
            } else {
                Some(descr(py, requested)?.dtype().clone())
            };
            let raw = value.as_ref().map(|a| a.raw().detached());
            op_flags.push(flags);
            inputs.push(IterOperand {
                array: raw,
                flags,
                dtype,
            });
            operands.push(value);
        }
        let axes = if axes.is_null() {
            None
        } else {
            // SAFETY: each explicit list has oa_ndim entries.
            Some(
                unsafe { slice(axes, n) }
                    .iter()
                    .map(|&p| {
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { slice(p, ndim.unwrap_or(0)) })
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let itershape = if dims.is_null() {
            None
        } else {
            Some(unsafe { shape(dims, nd)? })
        };
        let addresses = items.iter().map(|p| p.addr()).collect::<Vec<_>>();
        let options = IterOptions {
            op_axes: axes.as_deref(),
            itershape,
            oa_ndim: ndim,
            buffer_size: usize::try_from(buffer).unwrap_or(0),
            discover_dtype: Some(&discover_for_iterator(py)),
            objects: Some(&addresses),
            zero_buffers: false,
        };
        let outputs = operands
            .iter()
            .zip(&op_flags)
            .filter_map(|(a, f)| {
                a.as_ref()
                    .filter(|_| f.intersects(OpFlags::WRITEONLY | OpFlags::READWRITE))
            })
            .collect::<Vec<_>>();
        let (order, cast) = (order(layout)?, casting(rule)?);
        // SAFETY: the returned Handle pins every operand and owns the
        // allocated output arrays for the lifetime of the iterator.
        let mut iter = writing_to(&outputs, || unsafe {
            NdIter::new(&inputs, IterFlags(flags), order, cast, options)
        })
        .or_raise()?;
        let arrays = finish_operands(py, &mut iter, &operands, &op_flags)?;
        Ok(Handle::new(py, iter, arrays))
    })
}

unsafe extern "C" fn copy(p: Iter) -> Iter {
    boundary(null_mut(), |py| {
        // SAFETY: the caller keeps p alive; the copy gets independent buffers.
        let it = unsafe { &*p };
        let arrays = it.arrays.iter().map(|a| a.clone_ref(py)).collect();
        Ok(Handle::new(py, it.engine.try_clone().or_raise()?, arrays))
    })
}

unsafe extern "C" fn deallocate(p: Iter) -> c_int {
    boundary(0, |py| {
        let pending = PyErr::take(py);
        let mut result = Ok(());
        if !p.is_null() {
            // SAFETY: consumes exactly one owned iterator handle.
            let mut it = unsafe { Box::from_raw(p) };
            if pending.is_none() {
                result = it.engine.finish().or_raise();
            }
            for (i, a) in it.arrays.iter().enumerate() {
                if it.engine.has_write_back(i) {
                    if result.is_ok() && pending.is_none() {
                        result = resolve_writeback(a.bind(py)).map(drop);
                    } else {
                        discard_writeback(a.bind(py));
                    }
                }
            }
        }
        if let Some(err) = pending {
            err.restore(py);
            return Ok(0);
        }
        result?;
        Ok(1)
    })
}

// Iteration over numeric memory may be performed with the interpreter
// lock released. Attach only to report an exception. Calls with an errmsg
// output instead receive an iterator-owned string.
fn run<T>(
    p: Iter,
    msg: Message,
    failure: T,
    action: impl FnOnce(&mut Handle) -> rustynumpy_core::Result<T>,
) -> T {
    // SAFETY: a live opaque handle, accessed by one C caller at a time.
    let it = unsafe { &mut *p };
    let result = catch_unwind(AssertUnwindSafe(|| action(it)))
        .unwrap_or_else(|_| Err(Error::value("iterator operation panicked")));
    match result {
        Ok(value) => value,
        Err(error) => {
            if msg.is_null() {
                Python::attach(|py| crate::support::to_pyerr(error).restore(py));
            } else {
                let message = CString::new(error.to_string()).unwrap_or_default();
                // SAFETY: the pointer remains valid until the next error or deallocation.
                unsafe {
                    msg.write(message.as_ptr());
                }
                it.message = Some(message);
            }
            failure
        }
    }
}

fn change(
    p: Iter,
    msg: Message,
    action: impl FnOnce(&mut NdIter) -> rustynumpy_core::Result<()>,
) -> c_int {
    run(p, msg, 0, |it| {
        action(&mut it.engine)?;
        it.refresh();
        Ok(1)
    })
}

unsafe extern "C" fn reset(p: Iter, msg: Message) -> c_int {
    change(p, msg, NdIter::reset)
}
unsafe extern "C" fn reset_base(p: Iter, ptrs: *const *mut u8, msg: Message) -> c_int {
    // SAFETY: C guarantees the new addresses remain valid for the handle's lifetime.
    change(p, msg, |i| unsafe {
        i.reset_base_pointers(slice(ptrs, i.nop()))
    })
}
unsafe extern "C" fn reset_range(p: Iter, start: isize, end: isize, msg: Message) -> c_int {
    change(p, msg, |i| i.reset_to_iter_index_range(start, end))
}
unsafe extern "C" fn enable_external(p: Iter) -> c_int {
    change(p, null_mut(), NdIter::enable_external_loop)
}
unsafe extern "C" fn remove_multi(p: Iter) -> c_int {
    change(p, null_mut(), NdIter::remove_multi_index)
}
unsafe extern "C" fn remove_axis(p: Iter, axis: c_int) -> c_int {
    change(p, null_mut(), |i| i.remove_axis(axis as usize))
}
unsafe extern "C" fn goto_index(p: Iter, index: isize) -> c_int {
    change(p, null_mut(), |i| i.goto_index(index))
}
unsafe extern "C" fn goto_iter(p: Iter, index: isize) -> c_int {
    change(p, null_mut(), |i| i.goto_iter_index(index))
}
unsafe extern "C" fn goto_multi(p: Iter, index: *const isize) -> c_int {
    // SAFETY: one index for each original axis.
    change(p, null_mut(), |i| {
        i.goto_multi_index(unsafe { slice(index, i.ndim()) })
    })
}

type Next = unsafe extern "C" fn(Iter) -> c_int;
type MultiIndex = unsafe extern "C" fn(Iter, *mut isize);

unsafe extern "C" fn get_next(p: Iter, msg: Message) -> Option<Next> {
    run(p, msg, None, |it| {
        it.engine.check_iterable()?;
        Ok(Some(advance as Next))
    })
}
unsafe extern "C" fn advance(p: Iter) -> c_int {
    run(p, null_mut(), 0, |it| {
        let more = it.engine.iternext()?;
        if more {
            it.refresh_position();
        } else {
            // Buffered consumers can drive full blocks by observing the
            // length pointer alone. Publish the engine's final zero even
            // when there are no more data pointers to advance.
            it.inner_size = it.engine.inner_size();
        }
        Ok(more.into())
    })
}
unsafe extern "C" fn get_multi(p: Iter, msg: Message) -> Option<MultiIndex> {
    run(p, msg, None, |it| {
        if !it.engine.has_multi_index() {
            return Err(Error::value("Iterator is not tracking a multi-index"));
        }
        Ok(Some(multi_index as MultiIndex))
    })
}
unsafe extern "C" fn multi_index(p: Iter, out: *mut isize) {
    run(p, null_mut(), (), |it| {
        let coords = it.engine.multi_index()?;
        // SAFETY: the caller has room for ndim indices.
        unsafe {
            out.copy_from_nonoverlapping(coords.as_ptr(), coords.len());
        }
        Ok(())
    })
}

unsafe extern "C" fn get_shape(p: Iter, out: *mut isize) -> c_int {
    run(p, null_mut(), 0, |it| {
        let dims = it.engine.shape();
        // SAFETY: the caller has room for ndim lengths.
        if !dims.is_empty() {
            unsafe {
                out.copy_from_nonoverlapping(dims.as_ptr(), dims.len());
            }
        }
        Ok(1)
    })
}
unsafe extern "C" fn compatible(p: Iter, item: isize, out: *mut isize) -> c_int {
    run(p, null_mut(), 0, |it| {
        let values = it.engine.create_compatible_strides(item)?;
        // SAFETY: the caller has room for ndim strides.
        if !values.is_empty() {
            unsafe {
                out.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
        }
        Ok(1)
    })
}
unsafe extern "C" fn view(p: Iter, i: isize) -> Object {
    boundary(null_mut(), |py| {
        // SAFETY: the handle and all its arrays are alive.
        let handle = unsafe { &*p };
        let raw = handle.engine.iter_view(i as usize).or_raise()?;
        let base = handle.arrays[i as usize].bind(py);
        let mem = Memory {
            data: raw.data,
            strides: Some(&raw.strides),
            flags: raw.flags,
            base: Some(base.clone().into_any()),
            subtype: None,
            finalize: None,
        };
        // SAFETY: the engine verified that buffering is off. The base
        // reference keeps the operand storage alive after deallocation.
        Ok(
            unsafe { view_memory(&PyDescr::from_dtype(py, &raw.dtype), &raw.shape, mem)? }
                .into_ptr(),
        )
    })
}

unsafe extern "C" fn axis_strides(p: Iter, axis: c_int) -> *mut isize {
    run(p, null_mut(), null_mut(), |it| {
        Ok(it.engine.axis_strides(axis as usize)?.as_ptr().cast_mut())
    })
}
unsafe extern "C" fn fixed_strides(p: Iter, out: *mut isize) {
    // SAFETY: one output stride per operand.
    unsafe {
        let it = &*p;
        out.copy_from_nonoverlapping(it.strides.as_ptr(), it.engine.nop());
    }
}
unsafe extern "C" fn access<const WRITE: bool>(p: Iter, out: *mut u8) {
    // SAFETY: one output byte per operand.
    unsafe {
        let it = &(*p).engine;
        for i in 0..it.nop() {
            out.add(i).write(
                if WRITE {
                    it.is_written(i)
                } else {
                    it.is_read(i)
                }
                .into(),
            );
        }
    }
}
unsafe extern "C" fn index_range(p: Iter, start: *mut isize, end: *mut isize) {
    // SAFETY: the two range endpoints are optional writable pointers.
    unsafe {
        let (a, b) = (*p).engine.iter_index_range();
        if !start.is_null() {
            start.write(a);
        }
        if !end.is_null() {
            end.write(b);
        }
    }
}
unsafe extern "C" fn first_visit(p: Iter, i: c_int) -> u8 {
    // SAFETY: the operand belongs to this iterator.
    unsafe { (*p).engine.is_first_visit(i as usize).into() }
}
unsafe extern "C" fn debug(p: Iter) {
    use std::io::Write;
    // SAFETY: a valid iterator.
    let _ = std::io::stdout().write_all(unsafe { (*p).engine.debug_string() }.as_bytes());
}

// All of these getters have the same lifetime contract: p must be a live
// iterator and borrowed pointers may not outlive it.
macro_rules! getter {
    ($($name:ident -> $ret:ty, |$it:ident| $expr:expr;)+) => {
        $(unsafe extern "C" fn $name(p:Iter)->$ret {
            // SAFETY: the caller owns this handle.
            let $it=unsafe {&*p};
            $expr
        })+
    }
}

getter! {
    transfer_flags -> u32, |i| i.engine.transfer_flags().0;
    delayed -> u8, |i| i.engine.has_delayed_buffers().into();
    external -> u8, |i| i.engine.has_external_loop().into();
    ndim -> c_int, |i| i.engine.ndim() as c_int;
    nop -> c_int, |i| i.engine.nop() as c_int;
    size -> isize, |i| i.engine.iter_size();
    iter_index -> isize, |i| i.engine.iter_index();
    has_multi -> u8, |i| i.engine.has_multi_index().into();
    has_index -> u8, |i| i.engine.has_index().into();
    buffered -> u8, |i| i.engine.is_buffered().into();
    grow_inner -> u8, |i| i.engine.is_grow_inner().into();
    buffer_size -> isize, |i| i.engine.buffer_size();
    needs_api -> u8, |i| i.engine.iteration_needs_api().into();
    requires_buffering -> u8, |i| i.engine.requires_buffering().into();
    inner_strides -> *mut isize, |i| i.strides.as_ptr().cast_mut();
    initial -> *mut *mut u8, |i| i.initial.as_ptr().cast_mut();
    data -> *mut *mut u8, |i| i.data.as_ptr().cast_mut();
    operands -> *mut Object, |i| i.operands.as_ptr().cast_mut();
    descriptors -> *mut Object, |i| i.descriptors.as_ptr().cast_mut();
}

unsafe extern "C" fn inner_size(p: Iter) -> *mut isize {
    // SAFETY: address of a field in this stable allocation.
    unsafe { &raw mut (*p).inner_size }
}
unsafe extern "C" fn index_ptr(p: Iter) -> *mut isize {
    // SAFETY: ditto.
    unsafe { &raw mut (*p).index }
}
