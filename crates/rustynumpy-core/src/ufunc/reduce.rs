//! `ufunc.reduce` (`reduction.c`, `PyUFunc_Reduce` and `reduce_loop` in
//! `ufunc_object.c`), and the values that reductions start from.

use super::exec::{call_masked, may_raise_fp_errors};
use super::reduction::{ReduceAxes, Reduction, check_out, find_loop};
use super::{ArrayMethod, Identity, Literal, Loop, LoopFlags, Ufunc};
use crate::alloc::Allocated;
use crate::dims::Dims;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::{Casting, Order};
use crate::nditer::{
    DEFAULT_BUFFER_SIZE, IterFlags, IterOperand, IterOptions, NdIter, OpFlags, reduction_axis,
};
use crate::object::{self, ObjPtr};
use crate::overlap::{trivial_pair_stride, trivially_iterable};
use crate::raw::RawArray;
use crate::transfer::{self, cast_element};
use smallvec::{SmallVec, smallvec};

/// What a reduction starts from: its `initial` argument.
#[derive(Clone, Copy)]
pub enum Initial<'a> {
    /// Not given: the identity of the operation, or the first element if there is
    /// none.
    Default,
    /// `initial=None`: the first element.
    FirstElement,
    Literal(&'a Literal),
    /// Any object. Needs the host. A borrowed reference.
    Object(ObjPtr),
}

/// The arguments of [`prepare_reduce`]. [`ReduceArgs::new`] has NumPy's defaults
/// for all but the array.
#[derive(Clone, Copy)]
pub struct ReduceArgs<'a> {
    pub array: &'a RawArray,
    pub axes: ReduceAxes<'a>,
    /// The class of `dtype=`.
    pub dtype: Option<DTypeClass>,
    pub out: Option<&'a RawArray>,
    pub keepdims: bool,
    pub initial: Initial<'a>,
    /// `where=`: a boolean array.
    pub where_: Option<&'a RawArray>,
    /// `np.getbufsize()`
    pub buffer_size: usize,
}

impl<'a> ReduceArgs<'a> {
    pub fn new(array: &'a RawArray) -> ReduceArgs<'a> {
        ReduceArgs {
            array,
            axes: ReduceAxes::First,
            dtype: None,
            out: None,
            keepdims: false,
            initial: Initial::Default,
            where_: None,
            buffer_size: DEFAULT_BUFFER_SIZE,
        }
    }
}

/// A reduction for which everything but the memory layout is settled.
pub struct PreparedReduce<'a> {
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    dtypes: [DType; 3],
    args: ReduceArgs<'a>,
    /// Which axes to reduce.
    reduced: SmallVec<[bool; 4]>,
}

// SAFETY: whoever sends it to another thread for `run` has to make sure that the
// arrays can be used there, which is part of the contract of `run`.
unsafe impl Send for PreparedReduce<'_> {}

/// Finds the loop and the dtypes for a reduction.
pub fn prepare_reduce<'a>(ufunc: &'a Ufunc, args: &ReduceArgs<'a>) -> Result<PreparedReduce<'a>> {
    Reduction::Reduce.check(ufunc)?;
    check_out(args.out)?;
    if args
        .where_
        .is_some_and(|mask| mask.dtype.num() != TypeNum::Bool)
    {
        return Err(Error::type_("the where mask must be a boolean array"));
    }
    let ndim = args.array.ndim();
    let axes = args.axes.normalize(ndim)?;
    let mut reduced: SmallVec<[bool; 4]> = smallvec![false; ndim];
    for axis in axes {
        if std::mem::replace(&mut reduced[axis], true) {
            return Err(Error::value("duplicate value in 'axis'"));
        }
    }
    let (method, dtypes) = find_loop(
        ufunc,
        &args.array.dtype,
        args.out.map(|out| &out.dtype),
        [args.dtype, None],
        false,
        Casting::Unsafe,
        Reduction::Reduce.name(),
    )?;
    Ok(PreparedReduce {
        ufunc,
        method,
        dtypes,
        args: *args,
        reduced,
    })
}

impl PreparedReduce<'_> {
    /// Whether [`run`](Self::run) needs the host.
    pub fn needs_host(&self) -> bool {
        self.method.flags.contains(LoopFlags::NEEDS_HOST)
            || matches!(self.args.initial, Initial::Object(_))
            || matches!(self.ufunc.identity, Identity::Object(_))
            || self.dtypes.iter().any(DType::needs_api)
            || self.args.array.dtype.needs_api()
            || self.args.out.is_some_and(|out| out.dtype.needs_api())
    }

    /// The dtypes of the result so far, the elements, and the result.
    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    /// The number of elements to look at. NumPy gives up the interpreter lock for
    /// more than 500.
    pub fn size_hint(&self) -> usize {
        self.args.array.size()
    }

    /// Computes the result. Returns it unless there is an `out` array.
    ///
    /// # Safety
    /// The array and the mask must be readable and `out` writable, also from the
    /// current thread. Nobody else may access `out`, or write to the others, until
    /// this returns. The host must be available if
    /// [`needs_host`](Self::needs_host) says so.
    pub unsafe fn run(self) -> Result<Option<Allocated>> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if let Some(result) = self.run_contiguous()? {
                return Ok(Some(result));
            }
            self.run_iterator()
        }
    }

    /// Chooses the inner loop. `steps` are those of the result, of the elements, and
    /// maybe of the mask.
    fn bind(&self, dtypes: &[DType], steps: &[isize]) -> Result<Loop<'_>> {
        let steps = [Some(steps[0]), Some(steps[1]), Some(steps[0])];
        Loop::new(self.ufunc, self.method, dtypes, &steps)
    }

    /// Reduces a whole array with a single call of the loop, if it needs no cast
    /// and its elements are in one row (`try_reduce_contiguous`).
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn run_contiguous(&self) -> Result<Option<Allocated>> {
        let ReduceArgs {
            array,
            out: None,
            keepdims: false,
            initial: Initial::Default,
            where_: None,
            ..
        } = self.args
        else {
            return Ok(None);
        };
        let [dtype, second, _] = &self.dtypes;
        let mut count = array.size() as isize;
        if self.reduced.contains(&false)
            || !trivially_iterable(array)
            || !array.is_aligned()
            || !array.dtype.ptr_eq(second)
            || !dtype.ptr_eq(second)
            || dtype.has_refs()
            || (array.ndim() > 1 && !self.method.flags.contains(LoopFlags::REORDERABLE))
            || count == 0
        {
            return Ok(None);
        }
        let result = Allocated::with_strides(&[], &[], dtype.clone(), true)?;
        let accumulator = result.raw().data;
        let step = trivial_pair_stride(array);
        let mut input = array.data;
        // SAFETY: the result is a zeroed element.
        let has_initial = unsafe {
            (self.method.initial)(self.method, self.ufunc, &self.dtypes, false, accumulator)?
        };
        if !has_initial {
            // SAFETY: both are elements of this dtype, which has no references.
            unsafe { input.copy_to_nonoverlapping(accumulator, dtype.itemsize()) };
            input = input.wrapping_offset(step);
            count -= 1;
        }
        if count > 0 {
            let steps = [0, step, 0];
            let inner = self.bind(&self.dtypes, &steps)?;
            let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
            errstate::checked("reduce", check, || {
                let args = [accumulator, input, accumulator];
                // SAFETY: `count` elements are left, and all are aligned.
                unsafe { inner.call(&self.dtypes, &args, &[count], &steps) }
            })?;
        }
        Ok(Some(result))
    }

    /// Reduces with the help of an iterator (`PyUFunc_ReduceWrapper`).
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn run_iterator(&self) -> Result<Option<Allocated>> {
        let name = &self.ufunc.name;
        let ReduceArgs {
            array,
            out,
            keepdims,
            where_: mask,
            ..
        } = self.args;
        if !self.method.flags.contains(LoopFlags::REORDERABLE)
            && self.reduced.iter().filter(|&&reduced| reduced).count() > 1
        {
            return Err(Error::value(format!(
                "reduction operation '{name}' is not reorderable, so at most one axis may be \
                 specified"
            )));
        }
        let mut ops: SmallVec<[IterOperand; 3]> = smallvec![
            IterOperand {
                array: out.cloned(),
                flags: OpFlags::READWRITE
                    | OpFlags::ALIGNED
                    | OpFlags::ALLOCATE
                    | OpFlags::NO_SUBTYPE,
                dtype: Some(self.dtypes[0].clone()),
            },
            IterOperand {
                array: Some(array.clone()),
                flags: OpFlags::READONLY | OpFlags::ALIGNED | OpFlags::NO_BROADCAST,
                dtype: Some(self.dtypes[1].clone()),
            },
        ];
        ops.extend(mask.map(|mask| IterOperand {
            array: Some(mask.clone()),
            flags: OpFlags::READONLY,
            dtype: Some(mask.dtype.clone()),
        }));

        let mut result_ndim = 0;
        let result_axes: SmallVec<[i32; 8]> = self
            .reduced
            .iter()
            .map(|&reduced| {
                let axis = if reduced && !keepdims {
                    -1
                } else {
                    result_ndim += 1;
                    result_ndim - 1
                };
                if reduced { reduction_axis(axis) } else { axis }
            })
            .collect();
        if let Some(out) = out
            && out.ndim() != result_ndim as usize
        {
            // The iterator's message is not as clear.
            let hint = match keepdims {
                true => " (must match the operand's when keepdims=True)",
                false => "",
            };
            return Err(Error::value(format!(
                "output parameter for reduction operation {name} has the wrong number of \
                 dimensions: Found {} but expected {result_ndim}{hint}",
                out.ndim()
            )));
        }
        let flags = IterFlags::BUFFERED
            | IterFlags::EXTERNAL_LOOP
            | IterFlags::GROWINNER
            | IterFlags::ZEROSIZE_OK
            | IterFlags::REFS_OK
            | IterFlags::DELAY_BUFALLOC
            // The first element has to be visited first.
            | IterFlags::DONT_NEGATE_STRIDES
            | IterFlags::COPY_IF_OVERLAP;
        let op_axes = [Some(&result_axes[..]), None, None];
        let options = IterOptions {
            op_axes: Some(&op_axes[..ops.len()]),
            oa_ndim: Some(array.ndim()),
            buffer_size: self.args.buffer_size,
            ..IterOptions::default()
        };
        // SAFETY: the caller vouches for the arrays; the result is not dropped
        // before the iterator.
        let mut iter = unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options)? };

        let [dtype, second] = [0, 1].map(|i| iter.dtypes()[i].clone());
        let dtypes = [dtype.clone(), second, dtype];
        let is_empty = iter.iter_size() == 0;
        // SAFETY: the caller provides the host if it is needed.
        let initial = unsafe { self.initial_value(&dtypes, is_empty)? };
        let inner = self.bind(&dtypes, iter.inner_strides())?;
        // The cast of the first elements reports its errors, and they are found once more
        // at the end.
        let casts_first_elements = initial.is_none() && array.dtype != dtypes[0];
        let check =
            casts_first_elements || may_raise_fp_errors(inner.flags(), iter.transfer_flags());
        errstate::checked("reduce", check, || {
            let Some(result) = iter.operand(0) else {
                return Err(Error::runtime("the result of a reduction is missing"));
            };
            let mut skip = 0;
            if let Some(initial) = &initial {
                let initial = initial.raw();
                // SAFETY: the iterator's result array is writable.
                unsafe {
                    transfer::repeat_scalar(
                        result,
                        &initial.dtype,
                        initial.data,
                        None,
                        Casting::Unsafe,
                    )?
                };
            } else if mask.is_some() {
                return Err(Error::value(format!(
                    "reduction operation '{name}' does not have an identity, so to use a where \
                     mask one has to specify 'initial'"
                )));
            } else {
                // SAFETY: as above.
                skip = unsafe { self.copy_first_elements(result)? };
            }
            iter.reset()?;
            if is_empty {
                return Ok(());
            }
            // SAFETY: the iterator was reset, and is not empty.
            unsafe { self.reduce_loop(&mut iter, &inner, &dtypes, skip) }
        })?;
        let result = match out {
            None => iter.take_allocated(0),
            Some(_) => None,
        };
        iter.close()?;
        Ok(result)
    }

    /// The value to start from, if there is one: a 0-d array of the first dtype.
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn initial_value(
        &self,
        dtypes: &[DType; 3],
        is_empty: bool,
    ) -> Result<Option<Allocated>> {
        let zeroed = || Allocated::with_strides(&[], &[], dtypes[0].clone(), true);
        let value = match self.args.initial {
            Initial::FirstElement => return Ok(None),
            Initial::Literal(literal) => {
                let value = zeroed()?;
                // SAFETY: the value is a zeroed element of the dtype.
                unsafe { literal.store(&value.raw().dtype, value.raw().data)? };
                value
            }
            Initial::Object(object) => {
                let value = zeroed()?;
                // SAFETY: as above, and the caller has made sure of the host.
                unsafe {
                    (object::vtable()?.setitem)(&value.raw().dtype, object, value.raw().data)?
                };
                value
            }
            Initial::Default => {
                let value = zeroed()?;
                // Without any iteration the result is empty, too, unless elements
                // are missing along the reduced axes.
                // SAFETY: as above.
                let has_initial = unsafe {
                    (self.method.initial)(
                        self.method,
                        self.ufunc,
                        dtypes,
                        is_empty,
                        value.raw().data,
                    )?
                };
                if !has_initial {
                    return Ok(None);
                }
                value
            }
        };
        Ok(Some(value))
    }

    /// Fills the result with the first element along every reduced axis, and
    /// returns the number of elements copied (`PyArray_CopyInitialReduceValues`).
    ///
    /// # Safety
    /// See [`run`](Self::run); `result` must be writable.
    unsafe fn copy_first_elements(&self, result: &RawArray) -> Result<isize> {
        let array = self.args.array;
        let (mut shape, mut strides) = (Dims::new(), Dims::new());
        let mut count = 1;
        for (axis, &reduced) in self.reduced.iter().enumerate() {
            if !reduced {
                count *= array.shape[axis];
                shape.push(array.shape[axis]);
                strides.push(array.strides[axis]);
            } else if array.shape[axis] == 0 {
                return Err(Error::value(format!(
                    "zero-size array to reduction operation {} which has no identity",
                    self.ufunc.name
                )));
            } else if self.args.keepdims {
                shape.push(1);
                strides.push(0);
            }
        }
        let first = RawArray::new(array.data, &shape, &strides, array.dtype.clone(), false);
        // SAFETY: a part of the array, and the result has the same shape.
        unsafe { transfer::assign_array(result, &first, None, Casting::Unsafe)? };
        Ok(count)
    }

    /// Calls the loop until the iterator is done (`reduce_loop`). The first element
    /// of `skip` elements of the result was copied already, and is left out.
    ///
    /// # Safety
    /// See [`run`](Self::run); the iterator must be at its start and not empty.
    unsafe fn reduce_loop(
        &self,
        iter: &mut NdIter,
        inner: &Loop<'_>,
        dtypes: &[DType],
        mut skip: isize,
    ) -> Result<()> {
        loop {
            let mut count = iter.inner_size();
            let (args, steps) = (iter.data_ptrs(), iter.inner_strides());
            let (result, result_step) = (args[0], steps[0]);
            let (mut input, input_step) = (args[1], steps[1]);
            if skip > 0 && iter.is_first_visit(0) {
                if result_step == 0 {
                    count -= 1;
                    skip -= 1;
                    input = input.wrapping_offset(input_step);
                } else {
                    skip -= count;
                    count = 0;
                }
            }
            if count > 0 {
                // SAFETY: the iterator hands out valid, aligned elements.
                unsafe {
                    if let ([.., mask], [.., mask_step]) = (args, steps)
                        && self.args.where_.is_some()
                    {
                        let args = [result, input, result, *mask];
                        let steps = [result_step, input_step, result_step, *mask_step];
                        call_masked(inner, dtypes, &args, count, &steps)?;
                    } else {
                        let args = [result, input, result];
                        let steps = [result_step, input_step, result_step];
                        inner.call_part(dtypes, &args, &[count], &steps)?;
                    }
                }
            }
            if !iter.iternext()? {
                return inner.finish();
            }
        }
    }
}

/// For methods whose reductions start with the first element.
///
/// # Safety
/// None; the signature is that of [`super::InitialFn`].
pub unsafe fn no_initial(
    _: &ArrayMethod,
    _: &Ufunc,
    _: &[DType],
    _: bool,
    _: *mut u8,
) -> Result<bool> {
    Ok(false)
}

/// Starts reductions from the ufunc's identity, converted to the dtype of the
/// result (`get_initial_from_ufunc`).
///
/// # Safety
/// `out` must be a writable, zeroed element of the first dtype. The host is
/// needed if that is `object`.
pub unsafe fn default_initial(
    _method: &ArrayMethod,
    ufunc: &Ufunc,
    dtypes: &[DType],
    empty: bool,
    out: *mut u8,
) -> Result<bool> {
    let dtype = &dtypes[0];
    let num = dtype.num();
    if matches!(ufunc.identity, Identity::None | Identity::ReorderableNone) {
        return Ok(false);
    }
    if num.is_object() {
        // `sum([object()])` works because the identity is left out, unless there
        // is nothing to add.
        if empty {
            // SAFETY: guaranteed by the caller.
            unsafe {
                out.cast::<ObjPtr>()
                    .write(identity_object(&ufunc.identity)?)
            };
        }
        return Ok(empty);
    }
    if num.is_user() {
        // SAFETY: guaranteed by the caller.
        unsafe { store_identity(&ufunc.identity, dtype, out)? };
        return Ok(true);
    }
    let literal = match &ufunc.identity {
        // It is there already.
        Identity::Zero | Identity::False if num.is_numeric() => return Ok(true),
        Identity::MinusInfinity => Literal::float(f64::NEG_INFINITY),
        Identity::Object(object) => {
            // SAFETY: the ufunc owns a reference to the object.
            unsafe { (object::vtable()?.setitem)(dtype, object.as_ptr(), out)? };
            return Ok(true);
        }
        identity => match identity_integer(identity) {
            // -1 stands for "all bits set".
            value if num.is_unsigned() => {
                Literal::int(value & (u64::MAX >> (64 - 8 * num.itemsize())) as i128)
            }
            value if num == TypeNum::Bool => {
                // SAFETY: guaranteed by the caller.
                unsafe { out.write((value != 0) as u8) };
                return Ok(true);
            }
            value => Literal::int(value),
        },
    };
    // SAFETY: guaranteed by the caller.
    unsafe { literal.store(dtype, out)? };
    Ok(true)
}

fn identity_integer(identity: &Identity) -> i128 {
    match identity {
        Identity::One | Identity::True => 1,
        Identity::MinusOne => -1,
        _ => 0,
    }
}

/// Makes an element of a user-defined dtype from the identity, like the host would from an
/// object. Without a host this is a cast from an integer.
///
/// # Safety
/// `out` must be a zeroed element of the dtype.
unsafe fn store_identity(identity: &Identity, dtype: &DType, out: *mut u8) -> Result<()> {
    // SAFETY: guaranteed by the caller; the object is alive until it is released.
    unsafe {
        let Ok(vtable) = object::vtable() else {
            let integer = identity_integer(identity) as i64;
            return cast_element(&DType::of::<i64>(), (&raw const integer).cast(), dtype, out);
        };
        let object = identity_object(identity)?;
        let result = (vtable.setitem)(dtype, object, out);
        (vtable.decref)(object);
        result
    }
}

/// A new reference to an identity as a Python object.
///
/// # Safety
/// Requires the host.
unsafe fn identity_object(identity: &Identity) -> Result<ObjPtr> {
    let vtable = object::vtable()?;
    let (integer, float) = (identity_integer(identity) as i64, f64::NEG_INFINITY);
    let boolean = (integer != 0) as u8;
    let (dtype, element) = match identity {
        Identity::Object(object) => {
            // SAFETY: the ufunc owns a reference to the object.
            unsafe { (vtable.incref)(object.as_ptr()) };
            return Ok(object.as_ptr());
        }
        Identity::MinusInfinity => (DType::of::<f64>(), (&raw const float).cast()),
        Identity::True | Identity::False => (DType::boolean(), &raw const boolean),
        _ => (DType::of::<i64>(), (&raw const integer).cast()),
    };
    // SAFETY: the element is of this dtype.
    unsafe { (vtable.getitem)(&dtype, element) }
}
