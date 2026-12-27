//! `np.nditer` and `np.nested_iters` (`nditer_pywrap.c`).

use crate::array::assign;
use crate::array::coercion::discover_for_iterator;
use crate::array::ctors::{
    Memory, Requirements, Wanted, changed_by_finalize, from_any, view_memory,
};
use crate::array::object::{self, writing_to};
use crate::descr::construct::optional_descr;
use crate::docs;
use crate::prelude::*;
use crate::support::binop::class_among;
use crate::support::convert::{
    c_int_arg, casting_arg, int_arg, is_sequence, optional_shape_arg, order_arg, parsed_int,
    parsed_ssize,
};
use crate::support::docs::document;
use crate::support::{Instance, StaticType, leak_table, runtime_warning};
use pyo3::exceptions::{PyAttributeError, PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::types::{PyInt, PySlice};
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::nditer::{
    IterFlags, IterOperand, IterOptions, NdIter, NestedAxes, OpFlags, OperandKind,
    nested_iters as nested_iterators,
};
use std::cell::{RefCell, RefMut};
use std::io::Write;

pub static TYPE: StaticType = StaticType::new();

/// `None` until `__init__` has run, which is possible once. Arrays that refer to the buffers of an
/// iterator, and the iterators around it, keep it alive and rely on it to stay the same.
type State = RefCell<Option<Iterator>>;

struct Iterator {
    iter: NdIter,
    /// The arrays behind all operands. They own all memory that `iter` uses, except
    /// for its buffers.
    operands: Vec<Pinned>,
    started: bool,
    finished: bool,
    /// A closed iterator cannot be used any more. It is kept because arrays may still
    /// refer to its buffers.
    closed: bool,
    /// Whether `multi_index` can be read. NumPy does not notice when an iterator around this
    /// one has allocated the buffers that were delayed.
    has_position: bool,
    /// The next iterator from `np.nested_iters`, which moves along with this one.
    child: Option<Py<PyAny>>,
}

pub fn type_object(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(TYPE.bind(py))
}

fn new<'py>(cls: &Bound<'py, PyType>, _: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    // SAFETY: the layout of the type.
    unsafe { Instance::create(cls, State::default()) }
}

fn borrow<'a>(slf: &'a Obj<'_>) -> PyResult<RefMut<'a, Option<Iterator>>> {
    // SAFETY: only called for instances of the type.
    let state = unsafe { Instance::<State>::value(slf) };
    // Casts of objects can run any Python code while the iterator moves. Arguments are
    // converted before the iterator is borrowed, as this can run any code, too.
    state
        .try_borrow_mut()
        .map_err(|_| PyRuntimeError::new_err("the iterator is in use"))
}

/// Calls `f` with the iterator unless it is closed.
fn with_open<R>(slf: &Obj<'_>, f: impl FnOnce(&mut Iterator) -> PyResult<R>) -> PyResult<R> {
    match &mut *borrow(slf)? {
        Some(this) if !this.closed => f(this),
        _ => Err(PyValueError::new_err("Iterator is invalid")),
    }
}

/// Calls `f` with the iterator if there is a current element.
fn with_current<R>(slf: &Obj<'_>, f: impl FnOnce(&mut Iterator) -> PyResult<R>) -> PyResult<R> {
    match &mut *borrow(slf)? {
        Some(this) if !this.closed && !this.finished => f(this),
        _ => Err(PyValueError::new_err("Iterator is past the end")),
    }
}

impl Iterator {
    /// Before the first element, or behind the last one if there is none.
    fn rewind(&mut self) {
        let is_empty = self.iter.iter_size() == 0;
        (self.started, self.finished) = (is_empty, is_empty);
    }

    /// Notes whether `multi_index` can be read (`npyiter_cache_values`).
    fn check_multi_index(&mut self) {
        self.has_position = self.iter.has_multi_index() && !self.iter.has_delayed_buffers();
    }

    /// Moves the iterators inside this one to its current position
    /// (`npyiter_resetbasepointers`).
    fn move_children(&self, py: Python<'_>) -> PyResult<()> {
        let Some(child) = &self.child else {
            return Ok(());
        };
        let child = child.bind(py);
        if let Some(inner) = &mut *borrow(child)?
            && !inner.closed
        {
            // SAFETY: the pointers are to elements of the same operands.
            unsafe {
                inner
                    .iter
                    .reset_base_pointers(self.iter.data_ptrs())
                    .or_raise()?
            };
            inner.rewind();
            inner.move_children(py)?;
        }
        Ok(())
    }

    fn check_buffers(&self) -> PyResult<()> {
        if self.iter.has_delayed_buffers() {
            return Err(PyValueError::new_err(
                "Iterator construction used delayed buffer allocation, and no reset has been done yet",
            ));
        }
        Ok(())
    }

    fn operand_index(&self, i: isize) -> PyResult<usize> {
        let nop = self.iter.nop();
        let index = if i < 0 { i + nop as isize } else { i };
        usize::try_from(index)
            .ok()
            .filter(|&index| index < nop)
            .ok_or_else(|| {
                PyIndexError::new_err(format!("Iterator operand index {i} is out of bounds"))
            })
    }

    /// The current element or inner loop of an operand. The array keeps the
    /// iterator `slf` alive.
    fn view<'py>(&self, slf: &Obj<'py>, i: usize) -> PyResult<Arr<'py>> {
        self.view_with(slf, i, usize::from(self.iter.has_external_loop()))
    }

    /// The same as an array that has one dimension, or none if there is no external loop.
    fn view_with<'py>(&self, slf: &Obj<'py>, i: usize, ndim: usize) -> PyResult<Arr<'py>> {
        self.check_buffers()?;
        let (shape, strides) = match self.iter.has_external_loop() {
            true => (self.iter.inner_size(), self.iter.inner_strides()[i]),
            false => (1, 0),
        };
        let memory = Memory {
            data: self.iter.data_ptrs()[i],
            strides: Some(&[strides][..ndim]),
            flags: if self.iter.is_written(i) {
                ArrayFlags::WRITEABLE
            } else {
                ArrayFlags::NONE
            },
            base: Some(slf.clone()),
            subtype: None,
            finalize: None,
        };
        // SAFETY: the memory belongs to the operands or to a buffer of the iterator.
        unsafe {
            view_memory(
                &PyDescr::from_dtype(slf.py(), &self.iter.dtypes()[i]),
                &[shape][..ndim],
                memory,
            )
        }
    }

    /// One array, or a tuple of them if there are several operands.
    fn value<'py>(&self, slf: &Obj<'py>) -> PyResult<Obj<'py>> {
        match self.iter.nop() {
            1 => Ok(self.view(slf, 0)?.into_any()),
            nop => self.views(slf, 0..nop),
        }
    }

    fn views<'py>(&self, slf: &Obj<'py>, range: std::ops::Range<usize>) -> PyResult<Obj<'py>> {
        let views = range
            .map(|i| self.view(slf, i))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(slf.py(), views)?.into_any())
    }

    /// The current element or inner loop of an operand, to assign to it. As in NumPy, lists
    /// with one item are possible for an element. `given` is the index that the caller has used.
    fn output<'py>(&self, slf: &Obj<'py>, i: usize, given: isize) -> PyResult<Arr<'py>> {
        if !self.iter.is_written(i) {
            return Err(PyRuntimeError::new_err(format!(
                "Iterator operand {given} is not writeable"
            )));
        }
        self.view_with(slf, i, 1)
    }

    /// False after `enable_external_loop` has failed because NumPy has no function that advances
    /// such an iterator.
    fn can_advance(&self) -> bool {
        self.iter.check_iterable().is_ok()
    }

    fn has_write_back(&self) -> bool {
        (0..self.iter.nop()).any(|i| self.iter.has_write_back(i))
    }

    /// Writes everything back (`NpyIter_Deallocate`). After an error the remaining copies are
    /// given up.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.child = None;
        let mut result = self.iter.finish().or_raise();
        for (i, operand) in self.operands.iter().enumerate() {
            let operand = operand.bind(py);
            if !self.iter.has_write_back(i) {
                // It may be the copy that another iterator is going to write back.
                continue;
            }
            if result.is_ok() {
                result = object::resolve_writeback(operand).map(drop);
            } else {
                object::discard_writeback(operand);
            }
        }
        result
    }
}

/// Makes an array of the result of a function for which NumPy leaves this to an iterator: it gets
/// the class of the most important input.
pub fn output_for<'a, 'py: 'a>(
    py: Python<'py>,
    memory: Allocated,
    inputs: impl IntoIterator<Item = &'a Arr<'py>>,
) -> PyResult<Arr<'py>> {
    output(py, memory, class_among(inputs).as_ref())
}

/// Makes an array of what an iterator has allocated for an output.
fn output<'py>(
    py: Python<'py>,
    memory: Allocated,
    class: Option<&Bound<'py, PyType>>,
) -> PyResult<Arr<'py>> {
    if class.is_none() {
        return PyArray::from_allocated_as(py, memory, None, None);
    }
    let layout = memory.raw().clone();
    let array = PyArray::from_allocated_as(py, memory, class, None)?;
    if array.dims() != &layout.shape[..] {
        return Err(PyRuntimeError::new_err(
            "Iterator automatic output has an array subtype which changed the dimensions of the output",
        ));
    }
    if array.data() != layout.data || array.dtype() != &layout.dtype {
        // The iterator goes on with the memory that it has allocated.
        return Err(changed_by_finalize(&array));
    }
    Ok(array)
}

/// Makes Python arrays of what the iterator has allocated.
pub(crate) fn finish_operands<'py>(
    py: Python<'py>,
    iter: &mut NdIter,
    arrays: &[Option<Arr<'py>>],
    flags: &[OpFlags],
) -> PyResult<Vec<Pinned>> {
    // New arrays get the class of the most important input.
    let inputs = arrays.iter().enumerate();
    let class =
        class_among(inputs.filter_map(|(i, array)| array.as_ref().filter(|_| iter.is_read(i))));
    let mut operands = Vec::with_capacity(arrays.len());
    for (i, array) in arrays.iter().enumerate() {
        let kind = iter.operand_kind(i);
        let operand = match (array, kind) {
            (Some(array), OperandKind::Original) => array.clone(),
            _ => {
                let Some(memory) = iter.take_allocated(i) else {
                    return Err(PyRuntimeError::new_err(
                        "the iterator has no array for an operand",
                    ));
                };
                let is_new = kind == OperandKind::Allocated;
                let use_class = is_new
                    && !flags[i].contains(OpFlags::NO_SUBTYPE)
                    && !flags[i].contains(OpFlags::VIRTUAL);
                let operand = output(py, memory, class.as_ref().filter(|_| use_class))?;
                if let (Some(array), OperandKind::Copied { write_back: true }) = (array, kind) {
                    object::set_writeback_base(&operand, array)?;
                }
                operand
            }
        };
        operands.push(Pinned::new(&operand));
    }
    Ok(operands)
}

/// The names in a list of flags. `error` is raised for lists that are none.
fn flag_names<'py>(obj: &Obj<'py>, error: &'static str) -> PyResult<Vec<Obj<'py>>> {
    if !obj.is_instance_of::<PyTuple>() && !obj.is_instance_of::<PyList>() {
        return Err(PyValueError::new_err(error));
    }
    obj.try_iter()?.collect()
}

/// The bytes of a flag (`PyUnicode_AsASCIIString`, `PyBytes_AsStringAndSize`) up to the first
/// NUL, where a text ends in C.
fn flag_name(obj: &Obj<'_>) -> PyResult<String> {
    let encoded = match obj.cast::<PyString>() {
        // SAFETY: returns a new bytes object or fails.
        Ok(text) => unsafe {
            Bound::from_owned_ptr_or_err(obj.py(), ffi::PyUnicode_AsASCIIString(text.as_ptr()))?
        },
        Err(_) => obj.clone(),
    };
    let bytes = encoded.cast::<PyBytes>().map_err(|_| {
        let found = crate::support::type_name_of(obj);
        PyTypeError::new_err(format!("expected bytes, {found} found"))
    })?;
    let name = bytes.as_bytes().split(|&byte| byte == 0).next();
    Ok(String::from_utf8_lossy(name.unwrap_or_default()).into_owned())
}

/// `NpyIter_GlobalFlagsConverter`
fn global_flags(obj: Option<&Obj<'_>>) -> PyResult<IterFlags> {
    let mut flags = IterFlags::NONE;
    if let Some(obj) = obj.filter(|obj| !obj.is_none()) {
        for name in flag_names(
            obj,
            "Iterator global flags must be a list or tuple of strings",
        )? {
            flags |= IterFlags::from_name(&flag_name(&name)?).or_raise()?;
        }
    }
    Ok(flags)
}

const OP_FLAGS_ERROR: &str = "op_flags must be a tuple or array of per-op flag-tuples";

/// `NpyIter_OpFlagsConverter`
fn operand_flags(obj: &Obj<'_>) -> PyResult<OpFlags> {
    let mut flags = OpFlags::NONE;
    for name in flag_names(obj, OP_FLAGS_ERROR)? {
        if !name.is_instance_of::<PyString>() && !name.is_instance_of::<PyBytes>() {
            return Err(PyValueError::new_err(OP_FLAGS_ERROR));
        }
        flags |= OpFlags::from_name(&flag_name(&name)?).or_raise()?;
    }
    Ok(flags)
}

/// The flags of all operands, which may be given once for all of them
/// (`npyiter_convert_op_flags_array`).
fn all_operand_flags(obj: &Obj<'_>, nop: usize) -> PyResult<Vec<OpFlags>> {
    let lists = flag_names(obj, OP_FLAGS_ERROR)?;
    let is_text =
        |obj: &Obj<'_>| obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyString>();
    if lists.len() == nop && !lists.first().is_some_and(is_text) {
        return lists.iter().map(operand_flags).collect();
    }
    Ok(vec![operand_flags(obj)?; nop])
}

/// Whether the iterator may write to the operand.
fn is_output(flags: OpFlags) -> bool {
    flags.intersects(OpFlags::READWRITE | OpFlags::WRITEONLY)
}

/// The arguments that both functions share.
struct Operands<'py> {
    arrays: Vec<Option<Arr<'py>>>,
    ops: Vec<IterOperand>,
}

impl<'py> Operands<'py> {
    /// `npyiter_prepare_ops`, `npyiter_convert_ops`
    fn convert(op: &Obj<'py>, op_flags: Option<&Obj<'py>>) -> PyResult<Operands<'py>> {
        let objects: Vec<Obj<'py>> =
            if op.is_instance_of::<PyTuple>() || op.is_instance_of::<PyList>() {
                op.try_iter()?.collect::<PyResult<_>>()?
            } else {
                vec![op.clone()]
            };
        if objects.is_empty() {
            return Err(PyValueError::new_err("Must provide at least one operand"));
        }
        let flags = match op_flags.filter(|flags| !flags.is_none()) {
            Some(flags) => all_operand_flags(flags, objects.len())?,
            None => {
                let default = |obj: &Obj<'_>| match obj.is_none() {
                    true => OpFlags::WRITEONLY | OpFlags::ALLOCATE,
                    false => OpFlags::READONLY,
                };
                objects.iter().map(default).collect()
            }
        };
        let py = op.py();
        let mut operands = Operands {
            arrays: Vec::new(),
            ops: Vec::new(),
        };
        for (obj, flags) in objects.iter().zip(flags) {
            let array = match obj.is_none() {
                true => None,
                false => {
                    let requirements = match is_output(flags) {
                        true => ArrayFlags::WRITEBACKIFCOPY.into(),
                        false => Requirements::NONE,
                    };
                    let array = from_any(obj, &Wanted::ANYTHING, 0, 0, requirements).map_err(|err| {
                        if !err.is_instance_of::<PyTypeError>(py) {
                            return err;
                        }
                        PyTypeError::new_err(
                            "Iterator operand is flagged as writeable, but is an object which cannot be written back \
                             to via WRITEBACKIFCOPY",
                        )
                    });
                    Some(array?.0)
                }
            };
            let raw = array.as_ref().map(|array| {
                let mut raw = array.raw().detached();
                if is_output(flags) && operands.outputs().iter().any(|output| output.is(array)) {
                    // There is a warning about writing to it already.
                    raw.flags.set(ArrayFlags::WARN_ON_WRITE, false);
                }
                raw
            });
            operands.ops.push(IterOperand {
                array: raw,
                flags,
                dtype: None,
            });
            operands.arrays.push(array);
        }
        Ok(operands)
    }

    /// The requested dtypes, which may be given once for all operands
    /// (`npyiter_convert_dtypes`).
    fn set_dtypes(&mut self, obj: Option<&Obj<'py>>) -> PyResult<()> {
        let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
            return Ok(());
        };
        let nop = self.ops.len();
        let is_list = obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>();
        if is_list && obj.len()? == nop {
            let items = obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            // If one of them is no dtype, all together may be one.
            let descrs: PyResult<Vec<_>> = items
                .iter()
                .map(|item| optional_descr(Some(item)))
                .collect();
            if let Ok(descrs) = descrs {
                for (op, descr) in self.ops.iter_mut().zip(descrs) {
                    op.dtype = descr.map(|descr| descr.dtype().clone());
                }
                return Ok(());
            }
        }
        let descr = optional_descr(Some(obj))?;
        for op in &mut self.ops {
            op.dtype = descr.as_ref().map(|descr| descr.dtype().clone());
        }
        Ok(())
    }

    /// What identifies the array objects.
    fn addresses(&self) -> Vec<usize> {
        self.arrays
            .iter()
            .map(|array| array.as_ref().map_or(0, |array| array.as_ptr() as usize))
            .collect()
    }

    fn flags(&self) -> Vec<OpFlags> {
        self.ops.iter().map(|op| op.flags).collect()
    }

    /// The arrays that are to be written to.
    fn outputs(&self) -> Vec<&Arr<'py>> {
        let arrays = self.arrays.iter().zip(&self.ops);
        arrays
            .filter(|(_, op)| is_output(op.flags))
            .filter_map(|(array, _)| array.as_ref())
            .collect()
    }
}

/// `npyiter_convert_op_axes`: the number of iterator axes, and the axes of each
/// operand.
type OpAxes = (usize, Vec<Option<Vec<i32>>>);

fn op_axes_arg(obj: Option<&Obj<'_>>, nop: usize) -> PyResult<Option<OpAxes>> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(None);
    };
    let is_list = |obj: &Obj<'_>| obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>();
    if !is_list(obj) || obj.len()? != nop {
        return Err(PyValueError::new_err(
            "op_axes must be a tuple/list matching the number of ops",
        ));
    }
    let mut ndim = None;
    let mut all_axes = Vec::with_capacity(nop);
    for axes in obj.try_iter()? {
        let axes = axes?;
        if axes.is_none() {
            all_axes.push(None);
            continue;
        }
        if !is_list(&axes) {
            return Err(PyValueError::new_err(
                "Each entry of op_axes must be None or a tuple/list",
            ));
        }
        let len = axes.len()?;
        if ndim.is_none() && len > MAXDIMS {
            return Err(PyValueError::new_err("Too many dimensions in op_axes"));
        }
        if *ndim.get_or_insert(len) != len {
            return Err(PyValueError::new_err(
                "Each entry of op_axes must have the same size",
            ));
        }
        let axes = axes.try_iter()?.map(|axis| {
            let axis = axis?;
            if axis.is_none() {
                Ok(-1)
            } else {
                c_int_arg(&axis)
            }
        });
        all_axes.push(Some(axes.collect::<PyResult<Vec<i32>>>()?));
    }
    match ndim {
        Some(ndim) => Ok(Some((ndim, all_axes))),
        None => Err(PyValueError::new_err(
            "If op_axes is provided, at least one list of axes must be contained within it",
        )),
    }
}

/// `np.nditer(op, flags=None, op_flags=None, op_dtypes=None, order="K",
/// casting="safe", op_axes=None, itershape=None, buffersize=0)`
fn set_up(slf: &Obj<'_>, args: &Args<'_, '_>) -> PyResult<()> {
    let py = slf.py();
    if borrow(slf)?.is_some() {
        return Err(set_up_twice());
    }
    let (op, flags, op_flags, op_dtypes, order, casting, op_axes, itershape, buffer_size) = args
        .parse_c_with(
            "nditer",
            ["op"],
            [
                "flags",
                "op_flags",
                "op_dtypes",
                "order",
                "casting",
                "op_axes",
                "itershape",
                "buffersize",
            ],
            |[op], optional| {
                let [
                    flags,
                    op_flags,
                    op_dtypes,
                    order,
                    casting,
                    op_axes,
                    itershape,
                    buffersize,
                ] = optional;
                Ok((
                    op?,
                    global_flags(flags)?,
                    op_flags,
                    op_dtypes,
                    order_arg(order, Order::Keep)?,
                    casting_arg(casting, Casting::Safe)?,
                    op_axes,
                    optional_shape_arg(itershape)?,
                    buffersize.map_or(Ok(0), parsed_int)?,
                ))
            },
        )?;
    let mut operands = Operands::convert(op, op_flags)?;
    operands.set_dtypes(op_dtypes)?;
    let mut op_axes = op_axes_arg(op_axes, operands.ops.len())?;
    if let Some(shape) = &itershape {
        match &op_axes {
            None => op_axes = Some((shape.len(), vec![None; operands.ops.len()])),
            Some((ndim, _)) if *ndim != shape.len() => {
                return Err(PyValueError::new_err(
                    "'op_axes' and 'itershape' must have the same number of entries equal to the iterator ndim",
                ));
            }
            Some(_) => {}
        }
    }
    let axes: Option<Vec<Option<&[i32]>>> = op_axes
        .as_ref()
        .map(|(_, axes)| axes.iter().map(|axes| axes.as_deref()).collect());
    let options = IterOptions {
        op_axes: axes.as_deref(),
        itershape: itershape.as_deref(),
        buffer_size: buffer_size.try_into().unwrap_or(0),
        zero_buffers: false,
        oa_ndim: op_axes.as_ref().map(|(ndim, _)| *ndim),
        discover_dtype: Some(&discover_for_iterator(py)),
        objects: Some(&operands.addresses()),
    };
    // SAFETY: the iterator object holds references to the arrays.
    let mut iter = writing_to(&operands.outputs(), || unsafe {
        NdIter::new(&operands.ops, flags, order, casting, options)
    })
    .or_raise()?;
    let arrays = finish_operands(py, &mut iter, &operands.arrays, &operands.flags())?;
    install(slf, iter, arrays)
}

fn set_up_twice() -> PyErr {
    PyValueError::new_err("Iterator was already initialized")
}

/// Fills in a new iterator object. If it is an error, copies are written back when the object
/// goes away, as from any other iterator.
fn install(slf: &Obj<'_>, iter: NdIter, operands: Vec<Pinned>) -> PyResult<()> {
    let mut this = Iterator {
        iter,
        operands,
        started: false,
        finished: false,
        closed: false,
        has_position: false,
        child: None,
    };
    this.rewind();
    this.check_multi_index();
    if borrow(slf)?.is_some() {
        // Something that ran while the arguments were converted was faster.
        return Err(set_up_twice());
    }
    borrow(slf)?.replace(this);
    // With a multi-index, one that is too large would be fine until it is used.
    with_open(slf, |this| this.iter.check_iterable().or_raise())
}

/// `np.nested_iters(op, axes, flags=None, op_flags=None, op_dtypes=None, order="K",
/// casting="safe", buffersize=0)`
pub fn nested_iters<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (op, axes, flags, op_flags, op_dtypes, order, casting, buffer_size) = args.parse_c_with(
        "",
        ["op", "axes"],
        [
            "flags",
            "op_flags",
            "op_dtypes",
            "order",
            "casting",
            "buffersize",
        ],
        |[op, axes], [flags, op_flags, op_dtypes, order, casting, buffersize]| {
            Ok((
                op?,
                axes?,
                global_flags(flags)?,
                op_flags,
                op_dtypes,
                order_arg(order, Order::Keep)?,
                casting_arg(casting, Casting::Safe)?,
                buffersize.map_or(Ok(0), parsed_int)?,
            ))
        },
    )?;
    let is_list = |obj: &Obj<'_>| obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>();
    if !is_list(axes) {
        return Err(PyValueError::new_err("axes must be a tuple of axis arrays"));
    }
    let mut nested = NestedAxes::new(axes.len()?).or_raise()?;
    for level in axes.try_iter()? {
        let level = level?;
        if !is_list(&level) {
            return Err(PyValueError::new_err(
                "Each item in axes must be an integer tuple",
            ));
        }
        // Whatever is not an integer is reported as an axis out of bounds.
        let axes = level
            .try_iter()?
            .map(|axis| Ok(axis?.extract::<isize>().unwrap_or(-1)));
        nested
            .push_level(&axes.collect::<PyResult<Vec<_>>>()?)
            .or_raise()?;
    }
    let mut operands = Operands::convert(op, op_flags)?;
    operands.set_dtypes(op_dtypes)?;
    let options = IterOptions {
        buffer_size: buffer_size.try_into().unwrap_or(0),
        discover_dtype: Some(&discover_for_iterator(py)),
        objects: Some(&operands.addresses()),
        ..IterOptions::default()
    };
    // SAFETY: all iterator objects hold references to the arrays.
    let (iters, result) = writing_to(&operands.outputs(), || unsafe {
        nested_iterators(&operands.ops, &nested, flags, order, casting, options)
    });
    let mut arrays = Vec::new();
    let mut objects = Vec::with_capacity(iters.len());
    for (level, mut iter) in iters.into_iter().enumerate() {
        if level == 0 {
            arrays = finish_operands(py, &mut iter, &operands.arrays, &operands.flags())?;
        }
        // SAFETY: the layout of the type.
        let object = unsafe { Instance::create(&TYPE.bind(py), State::default())? };
        install(
            &object,
            iter,
            arrays.iter().map(|array| array.clone_ref(py)).collect(),
        )?;
        objects.push(object);
    }
    result.or_raise()?;
    for (outer, inner) in objects.iter().zip(&objects[1..]) {
        with_open(outer, |outer| {
            outer.child = Some(inner.clone().unbind());
            Ok(())
        })?;
    }
    if let Some(innermost) = objects.last()
        && flags.contains(IterFlags::BUFFERED | IterFlags::DELAY_BUFALLOC)
    {
        with_open(innermost, |innermost| {
            innermost.has_position = false;
            Ok(())
        })?;
    }
    Ok(PyTuple::new(py, objects)?.into_any())
}

/// # Safety
/// For `tp_dealloc` only.
unsafe fn dealloc(py: Python<'_>, slf: *mut ffi::PyObject) {
    // SAFETY: nobody else can see the object any more.
    let state = unsafe { &mut *slf.cast::<Instance<State>>() };
    if let Some(this) = state.value_mut().get_mut()
        && !this.closed
    {
        let pending = PyErr::take(py);
        if this.has_write_back()
            && let Err(err) = runtime_warning(
                py,
                "Temporary data has not been written back to one of the operands. Typically nditer is used as a \
                 context manager otherwise 'close' must be called before reading iteration results.",
            )
        {
            err.write_unraisable(py, Some(PyString::new(py, "npyiter_dealloc").as_any()));
        }
        if let Err(err) = this.close(py) {
            err.write_unraisable(py, None);
        }
        if let Some(pending) = pending {
            pending.restore(py);
        }
    }
    // SAFETY: as above.
    unsafe { Instance::<State>::dealloc(py, slf) }
}

fn reset<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_open(slf, |this| {
        this.iter.reset().or_raise()?;
        this.rewind();
        this.check_multi_index();
        this.move_children(slf.py())
    })?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn copy<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let copied = with_open(slf, |this| {
        Ok(Iterator {
            iter: this.iter.try_clone().or_raise()?,
            operands: this
                .operands
                .iter()
                .map(|array| array.clone_ref(py))
                .collect(),
            started: this.started,
            finished: this.finished,
            closed: false,
            has_position: false,
            child: None,
        })
    })?;
    // SAFETY: the layout of the type.
    let object = unsafe { Instance::create(&TYPE.bind(py), State::new(Some(copied)))? };
    with_open(&object, |copied| {
        copied.iter.check_iterable().or_raise()?;
        copied.check_multi_index();
        Ok(())
    })?;
    Ok(object)
}

fn iternext<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let more = match &mut *borrow(slf)? {
        Some(this) if !this.closed && !this.finished => {
            let more = this.can_advance() && this.iter.iternext().or_raise()?;
            this.finished = !more;
            if more {
                this.move_children(py)?;
            }
            more
        }
        _ => false,
    };
    Ok(PyBool::new(py, more).to_owned().into_any())
}

/// Changes the iterator, which starts from the beginning then.
fn change<'py>(
    slf: &Obj<'py>,
    f: impl FnOnce(&mut NdIter) -> rustynumpy_core::Result<()>,
) -> PyResult<Obj<'py>> {
    with_open(slf, |this| {
        f(&mut this.iter).or_raise()?;
        this.iter.check_iterable().or_raise()?;
        this.rewind();
        this.check_multi_index();
        Ok(())
    })?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn remove_axis<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    with_open(slf, |_| Ok(()))?;
    let [axis] = args.exactly("remove_axis")?;
    let axis = parsed_int(axis)?;
    change(slf, |iter| {
        iter.remove_axis(usize::try_from(axis).unwrap_or(usize::MAX))
    })
}

fn remove_multi_index<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    change(slf, |iter| {
        // Whether this is possible does not matter.
        let _ = iter.remove_multi_index();
        Ok(())
    })
}

fn enable_external_loop<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    change(slf, NdIter::enable_external_loop)
}

fn debug_print<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let text = match &*borrow(slf)? {
        Some(this) if !this.closed => this.iter.debug_string(),
        _ => String::from("Iterator: (nil)\n"),
    };
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(text.as_bytes())?;
    stdout.flush()?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn enter<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    match &*borrow(slf)? {
        Some(this) if !this.closed => Ok(slf.clone()),
        _ => Err(PyRuntimeError::new_err(
            "operation on non-initialized iterator",
        )),
    }
}

fn close<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    if let Some(this) = &mut *borrow(slf)? {
        this.close(slf.py())?;
    }
    Ok(slf.py().None().into_bound(slf.py()))
}

fn exit<'py>(slf: &Obj<'py>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    close(slf)
}

fn next<'py>(slf: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    match &mut *borrow(slf)? {
        Some(this) if !this.closed && !this.finished && this.can_advance() => {
            if this.started {
                // Unlike `iternext()`, this ends the iteration after an error.
                let more = this.iter.iternext().or_raise();
                this.finished = !matches!(more, Ok(true));
                if !more? {
                    return Ok(None);
                }
                this.move_children(slf.py())?;
            }
            this.started = true;
            this.value(slf).map(Some)
        }
        _ => Ok(None),
    }
}

fn value<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_current(slf, |this| this.value(slf))
}

fn operands<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_open(slf, |this| {
        let operands = this.operands.iter().map(|array| array.bind(slf.py()));
        Ok(PyTuple::new(slf.py(), operands)?.into_any())
    })
}

fn itviews<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_open(slf, |this| {
        let views = this.operands.iter().enumerate().map(|(i, operand)| {
            let raw = this.iter.iter_view(i).or_raise()?;
            let owner = match this.iter.is_stand_in(i) {
                true => slf,
                false => operand.bind(slf.py()).as_any(),
            };
            // SAFETY: a view of the owner's memory.
            unsafe { PyArray::from_raw(&raw, owner, None, None) }
        });
        Ok(PyTuple::new(slf.py(), views.collect::<PyResult<Vec<_>>>()?)?.into_any())
    })
}

fn shape<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_current(slf, |this| {
        Ok(PyTuple::new(slf.py(), this.iter.shape())?.into_any())
    })
}

fn no_multi_index() -> PyErr {
    PyValueError::new_err("Iterator is not tracking a multi-index")
}

fn multi_index<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_current(slf, |this| {
        if !this.iter.has_multi_index() {
            return Err(no_multi_index());
        }
        this.check_buffers()?;
        if !this.has_position {
            return Err(PyValueError::new_err("Iterator is in an invalid state"));
        }
        Ok(PyTuple::new(slf.py(), this.iter.multi_index().or_raise()?)?.into_any())
    })
}

/// The new value of an attribute, which cannot be deleted.
fn to_set<'a, 'py>(value: Option<&'a Obj<'py>>, name: &str) -> PyResult<&'a Obj<'py>> {
    value.ok_or_else(|| PyAttributeError::new_err(format!("Cannot delete nditer {name}")))
}

/// Goes to another element, from where iterating starts again.
fn go_to(
    slf: &Obj<'_>,
    f: impl FnOnce(&mut NdIter) -> rustynumpy_core::Result<()>,
) -> PyResult<()> {
    with_open(slf, |this| {
        f(&mut this.iter).or_raise()?;
        (this.started, this.finished) = (false, false);
        this.move_children(slf.py())
    })
}

fn set_multi_index(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    let value = to_set(value, "multi_index")?;
    let ndim = with_open(slf, |this| match this.iter.has_multi_index() {
        true => Ok(this.iter.ndim()),
        false => Err(no_multi_index()),
    })?;
    if !is_sequence(value) {
        return Err(PyValueError::new_err(
            "multi_index must be set with a sequence",
        ));
    }
    // This also replaces the error if it has no length.
    if value.len().ok() != Some(ndim) {
        return Err(PyValueError::new_err("Wrong number of indices"));
    }
    let index = (0..ndim).map(|i| value.get_item(i)?.extract::<isize>());
    let index = index.collect::<PyResult<Dims>>()?;
    go_to(slf, |iter| iter.goto_multi_index(&index))
}

fn no_index() -> PyErr {
    PyValueError::new_err("Iterator does not have an index")
}

fn index<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_current(slf, |this| {
        let index = this.iter.index().ok_or_else(no_index)?;
        Ok(index.into_pyobject(slf.py())?.into_any())
    })
}

fn set_index(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    let value = to_set(value, "index")?;
    if !with_open(slf, |this| Ok(this.iter.has_index()))? {
        return Err(no_index());
    }
    let index = value.extract()?;
    go_to(slf, |iter| iter.goto_index(index))
}

fn iterindex<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_current(slf, |this| {
        Ok(this.iter.iter_index().into_pyobject(slf.py())?.into_any())
    })
}

fn set_iterindex(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    let value = to_set(value, "iterindex")?;
    with_open(slf, |_| Ok(()))?;
    let index = value.extract()?;
    go_to(slf, |iter| iter.goto_iter_index(index))
}

fn iterrange<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_open(slf, |this| {
        Ok(this
            .iter
            .iter_index_range()
            .into_pyobject(slf.py())?
            .into_any())
    })
}

fn set_iterrange(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    let value = to_set(value, "iterrange")?;
    with_open(slf, |_| Ok(()))?;
    let Ok(range) = value.cast::<PyTuple>() else {
        return Err(PyTypeError::new_err("iterrange must be set with a tuple"));
    };
    let range: Vec<_> = range.iter().collect();
    let [start, end] = Args::from_slice(slf.py(), &range).exactly("")?;
    let (start, end) = (parsed_ssize(start)?, parsed_ssize(end)?);
    with_open(slf, |this| {
        this.iter.reset_to_iter_index_range(start, end).or_raise()?;
        let is_empty = start >= end;
        (this.started, this.finished) = (is_empty, is_empty);
        this.check_multi_index();
        this.move_children(slf.py())
    })
}

/// Getters for properties that every open iterator has.
macro_rules! properties {
    ($($name:ident => |$this:ident| $value:expr;)*) => { $(
        fn $name<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
            with_open(slf, |$this| Ok($value.into_pyobject(slf.py())?.to_owned().into_any()))
        }
    )* };
}
properties! {
    has_delayed_bufalloc => |this| this.iter.has_delayed_buffers();
    iterationneedsapi => |this| this.iter.iteration_needs_api();
    has_multi_index => |this| this.iter.has_multi_index();
    has_index => |this| this.iter.has_index();
    ndim => |this| this.iter.ndim();
    nop => |this| this.iter.nop();
    itersize => |this| this.iter.iter_size();
}

fn dtypes<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    with_open(slf, |this| {
        crate::descr::to_tuple(slf.py(), this.iter.dtypes()).map(Bound::into_any)
    })
}

fn finished<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let finished = borrow(slf)?
        .as_ref()
        .is_some_and(|this| !this.closed && this.finished);
    Ok(PyBool::new(slf.py(), finished).to_owned().into_any())
}

fn len(slf: &Obj<'_>) -> PyResult<usize> {
    Ok(borrow(slf)?
        .as_ref()
        .filter(|this| !this.closed)
        .map_or(0, |this| this.iter.nop()))
}

fn item<'py>(slf: &Obj<'py>, i: isize) -> PyResult<Obj<'py>> {
    with_current(slf, |this| {
        this.check_buffers()?;
        Ok(this.view(slf, this.operand_index(i)?)?.into_any())
    })
}

/// What is inside the brackets of `it[...]`.
enum Key {
    Item(isize),
    /// The first operand and the one behind the last.
    Slice(std::ops::Range<usize>),
}

fn key(key: &Obj<'_>, nop: usize, bad_step: &'static str) -> PyResult<Key> {
    // SAFETY: a check of a live object.
    let is_index = unsafe { ffi::PyIndex_Check(key.as_ptr()) != 0 };
    if key.is_instance_of::<PyInt>() || (is_index && !is_sequence(key)) {
        return int_arg(key).map(Key::Item);
    }
    let Ok(slice) = key.cast::<PySlice>() else {
        return Err(PyTypeError::new_err(
            "invalid index type for iterator indexing",
        ));
    };
    let indices = slice.indices(nop as isize)?;
    if indices.step != 1 {
        return Err(PyValueError::new_err(bad_step));
    }
    // As in NumPy, an empty slice at the end starts with the last operand.
    let start = (indices.start as usize).min(nop - 1);
    Ok(Key::Slice(start..(indices.stop as usize).max(start)))
}

/// Calls `f` if there is a current element that can be used.
fn with_values<R>(slf: &Obj<'_>, f: impl FnOnce(&mut Iterator) -> PyResult<R>) -> PyResult<R> {
    with_current(slf, |this| {
        this.check_buffers()?;
        f(this)
    })
}

fn subscript<'py>(slf: &Obj<'py>, index: &Obj<'py>) -> PyResult<Obj<'py>> {
    let nop = with_values(slf, |this| Ok(this.iter.nop()))?;
    let key = key(index, nop, "Iterator slicing only supports a step of 1")?;
    with_values(slf, |this| match key {
        Key::Item(i) => Ok(this.view(slf, this.operand_index(i)?)?.into_any()),
        Key::Slice(range) => this.views(slf, range),
    })
}

fn assign_subscript(slf: &Obj<'_>, index: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    let value = value.ok_or_else(|| PyTypeError::new_err("Cannot delete iterator elements"))?;
    let nop = with_values(slf, |this| Ok(this.iter.nop()))?;
    let bad_step = "Iterator slice assignment only supports a step of 1";
    match key(index, nop, bad_step)? {
        Key::Item(i) => {
            let output = with_values(slf, |this| this.output(slf, this.operand_index(i)?, i))?;
            assign::copy_object(&output, value)
        }
        Key::Slice(range) => {
            if !is_sequence(value) || value.len().ok() != Some(range.len()) {
                return Err(PyValueError::new_err(
                    "Wrong size to assign to iterator slice",
                ));
            }
            for (i, operand) in range.enumerate() {
                let value = value.get_item(i)?;
                let output = with_values(slf, |this| this.output(slf, operand, operand as isize))?;
                assign::copy_object(&output, &value)?;
            }
            Ok(())
        }
    }
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!(".nditer"),
            size_of::<Instance<State>>(),
            |t| {
                t.tp_new = Some(slot!(new new));
                t.tp_init = Some(slot!(init PyAny, set_up));
                t.tp_dealloc = Some(slot!(dealloc dealloc));
                t.tp_iter = Some(ffi::PyObject_SelfIter);
                t.tp_iternext = Some(slot!(next PyAny, next));
                t.tp_as_sequence = leak_table([ffi::PySequenceMethods {
                    sq_length: Some(slot!(len PyAny, len)),
                    sq_item: Some(slot!(item PyAny, item)),
                    ..std::mem::zeroed()
                }]);
                t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                    mp_length: Some(slot!(len PyAny, len)),
                    mp_subscript: Some(slot!(subscript PyAny, subscript)),
                    mp_ass_subscript: Some(slot!(assign PyAny, assign_subscript)),
                }]);
                let methods = methods!(PyAny {} positional {
                    "remove_axis" => remove_axis,
                    "__exit__" => exit,
                } none {
                    "reset" => reset,
                    "copy" => copy,
                    "__copy__" => copy,
                    "iternext" => iternext,
                    "remove_multi_index" => remove_multi_index,
                    "enable_external_loop" => enable_external_loop,
                    "debug_print" => debug_print,
                    "__enter__" => enter,
                    "close" => close,
                });
                t.tp_methods = document(methods, docs::NDITER);
                t.tp_getset = getset!(PyAny {
                    "value" => value;
                    "shape" => shape;
                    "multi_index" => multi_index, set set_multi_index;
                    "index" => index, set set_index;
                    "iterindex" => iterindex, set set_iterindex;
                    "iterrange" => iterrange, set set_iterrange;
                    "operands" => operands;
                    "itviews" => itviews;
                    "has_delayed_bufalloc" => has_delayed_bufalloc;
                    "iterationneedsapi" => iterationneedsapi;
                    "has_multi_index" => has_multi_index;
                    "has_index" => has_index;
                    "dtypes" => dtypes;
                    "ndim" => ndim;
                    "nop" => nop;
                    "itersize" => itersize;
                    "finished" => finished;
                });
            },
        )
    }
}
