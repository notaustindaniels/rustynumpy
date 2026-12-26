//! Calling ufuncs (`ufunc_generic_fastcall` and what it leads to in
//! `ufunc_object.c`).
//!
//! A call has two steps. [`prepare`] finds the loop and the dtypes, and converts
//! Python scalars. [`Prepared::run`] computes, and returns the arrays it allocated.
//! In between, a host can look at [`Prepared::needs_host`] and give up its
//! interpreter lock for the second step.

use super::bind::is_stored_by_python;
use super::dispatch::{self, Classes};
use super::literal::{Cell, Literal};
use super::operands::{self, LoopDtypes, Operand, Operands, Selection};
use super::reduction::check_out;
use super::{ArrayMethod, Loop, LoopFn, MAXARGS, Ufunc, gufunc};
use crate::alloc::Allocated;
use crate::dims::product;
use crate::dtype::{DType, DTypeClass, TypeNum, cast_info, requested_class};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::{ArrayFlags, Casting, Order};
use crate::nditer::{
    DEFAULT_BUFFER_SIZE, IterFlags, IterOperand, IterOptions, NdIter, OpFlags, OperandKind,
};
use crate::overlap::equivalently_iterable_overlap_ok;
use crate::raw::{RawArray, View};
use crate::transfer::{self, LoopFlags};
use smallvec::{SmallVec, smallvec};

pub use super::gufunc::{AxesList, CoreAxes};

/// An input of a call.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Array(&'a RawArray),
    /// An object whose type is exactly `int`, `float` or `complex`, which adapts to
    /// the other operands. (Not a 0-d array, nor a NumPy scalar.)
    Literal(&'a Literal),
}

impl<'a> From<&'a RawArray> for Input<'a> {
    fn from(array: &'a RawArray) -> Input<'a> {
        Input::Array(array)
    }
}

impl<'a> From<&'a Allocated> for Input<'a> {
    fn from(array: &'a Allocated) -> Input<'a> {
        Input::Array(array.raw())
    }
}

impl<'a> From<&'a Literal> for Input<'a> {
    fn from(literal: &'a Literal) -> Input<'a> {
        Input::Literal(literal)
    }
}

/// The arguments of a call. [`CallArgs::new`] has NumPy's defaults for all but the
/// inputs.
#[derive(Clone, Copy)]
pub struct CallArgs<'a> {
    pub inputs: &'a [Input<'a>],
    /// `out=`, with one entry per output; may be empty. The arrays must be
    /// writeable. The same reference stands for the same array object, for which
    /// the iterator may refuse to make two temporary copies.
    pub outputs: &'a [Option<&'a RawArray>],
    /// `where=`: a boolean array. Generalised ufuncs do not take it.
    pub where_: Option<&'a RawArray>,
    /// `signature=` or `dtype=`: the class of every operand for which it is given;
    /// may be empty. `dtype=` stands for the classes of all outputs.
    pub signature: &'a [Option<DTypeClass>],
    pub casting: Casting,
    pub order: Order,
    /// `np.getbufsize()`
    pub buffer_size: usize,
    /// `axis=` or `axes=` of generalised ufuncs.
    pub axes: CoreAxes<'a>,
    /// `keepdims=` of generalised ufuncs, if it was given.
    pub keepdims: Option<bool>,
    /// Called before a small input is cast or copied as a whole, with its position and the
    /// dtype of the copy. For NumPy the copy is an instance of the same class, which can refuse.
    pub on_copy: Option<&'a CopyHook<'a>>,
}

/// See [`CallArgs::on_copy`].
pub type CopyHook<'a> = dyn Fn(usize, &DType) -> Result<()> + 'a;

impl<'a> CallArgs<'a> {
    pub fn new(inputs: &'a [Input<'a>]) -> CallArgs<'a> {
        CallArgs {
            inputs,
            outputs: &[],
            where_: None,
            signature: &[],
            casting: Casting::SameKind,
            order: Order::Keep,
            buffer_size: DEFAULT_BUFFER_SIZE,
            axes: CoreAxes::Default,
            keepdims: None,
            on_copy: None,
        }
    }
}

/// The outputs of a call: `None` where the caller provided an array.
pub type Outputs = SmallVec<[Option<Allocated>; 1]>;

/// A call for which everything but the memory layout is settled.
pub struct Prepared<'a> {
    pub(super) ufunc: &'a Ufunc,
    pub(super) method: &'a ArrayMethod,
    pub(super) dtypes: LoopDtypes<'a>,
    /// Replaces the method's own loop.
    func: Option<LoopFn>,
    pub(super) operands: Operands<'a>,
    pub(super) args: CallArgs<'a>,
    /// For generalised ufuncs.
    core: Option<Box<gufunc::Core<'a>>>,
}

// SAFETY: whoever sends it to another thread for `run` has to make sure that the
// arrays can be used there, which is part of the contract of `run`.
unsafe impl Send for Prepared<'_> {}

/// Finds the loop and the dtypes for a call, and converts Python scalars. Matches
/// the operands of generalised ufuncs with the signature.
///
/// Needs the host if there are Python scalars, or an `axis` or `axes` argument.
pub fn prepare<'a>(ufunc: &'a Ufunc, args: &CallArgs<'a>) -> Result<Prepared<'a>> {
    check_arguments(ufunc, args)?;
    let mut operands: Operands<'a> = SmallVec::with_capacity(ufunc.nargs());
    for input in args.inputs {
        operands.push(match input {
            Input::Array(array) => Operand::Array(array),
            // Nothing to adapt to: this is like np.sin(np.asarray(1)).
            Input::Literal(literal) if ufunc.nin == 1 => {
                let dtype = literal.array_dtype();
                let class = DTypeClass::Num(dtype.num());
                Operand::Cell(Cell::new(literal, dtype)?, class)
            }
            Input::Literal(literal) => Operand::Literal(literal),
        });
    }
    for i in 0..ufunc.nout {
        let output = args.outputs.get(i).copied().flatten();
        operands.push(output.map_or(Operand::Open, Operand::Array));
    }

    let method = match known_method(ufunc, &operands, args.signature) {
        Some(method) => method,
        None => {
            let mut signature: Classes = match args.signature {
                [] => smallvec![None; operands.len()],
                signature => signature.into(),
            };
            let types: SmallVec<[_; 4]> = operands.iter().map(Operand::op_type).collect();
            dispatch::find_method(ufunc, &types, &mut signature, false)?
        }
    };
    let Selection {
        method,
        dtypes,
        func,
    } = operands::resolve(ufunc, method, &mut operands, args.signature, args.casting)?;
    let mut prepared = Prepared {
        ufunc,
        method,
        dtypes,
        func,
        operands,
        args: *args,
        core: None,
    };
    if let Some(signature) = &ufunc.signature {
        prepared.validate_casting()?;
        prepared.core = Some(Box::new(gufunc::Core::new(&prepared, signature)?));
    }
    Ok(prepared)
}

/// The method for the operands, if nothing is fixed and an earlier call has found it.
fn known_method<'u>(
    ufunc: &'u Ufunc,
    operands: &[Operand<'_>],
    signature: &[Option<DTypeClass>],
) -> Option<&'u ArrayMethod> {
    if !signature.is_empty() {
        return None;
    }
    let inputs = operands[..ufunc.nin]
        .iter()
        .map(|operand| Some(operand.op_type()?.class));
    dispatch::known_method(ufunc, inputs.chain(std::iter::repeat_n(None, ufunc.nout)))
}

/// Calls a unary ufunc for one number without looking at anything else
/// (`try_trivial_scalar_call`). This takes a loop whose result has the dtype of the
/// number, and which an earlier call has found. Otherwise nothing happens and the
/// answer is false: use [`prepare`] then.
///
/// # Safety
/// `input` must point to a number of type `num`, and `output` to memory for another
/// one, both aligned.
pub unsafe fn call_number(
    ufunc: &Ufunc,
    num: TypeNum,
    input: *const u8,
    output: *mut u8,
) -> Result<bool> {
    let class = DTypeClass::Num(num);
    if ufunc.nin != 1
        || ufunc.nout != 1
        || ufunc.signature.is_some()
        || !ufunc.op_flags.is_empty()
        || !num.is_numeric()
    {
        return Ok(false);
    }
    let method = match dispatch::known_method(ufunc, [Some(class), None].into_iter()) {
        // Others work with the class it was promoted to.
        Some(method) if method.classes[..] == [class; 2] => method,
        _ => return Ok(false),
    };
    let dtype = DType::builtin_ref(num);
    let dtypes = [dtype.clone(), dtype.clone()];
    let inner = Loop::new(ufunc, method, &dtypes, &[Some(0); 2])?;
    let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
    errstate::checked(&ufunc.name, check, || {
        // SAFETY: guaranteed by the caller.
        unsafe { inner.call(&dtypes, &[input.cast_mut(), output], &[1], &[0; 2]) }
    })?;
    Ok(true)
}

/// Everything else relies on having the right number of operands.
fn check_arguments(ufunc: &Ufunc, args: &CallArgs<'_>) -> Result<()> {
    let (nin, nargs) = (ufunc.nin, ufunc.nargs());
    if args.inputs.len() != nin {
        let count = match ufunc.nout {
            0 => format!("{nin}"),
            _ => format!("from {nin} to {nargs}"),
        };
        return Err(Error::type_(format!(
            "{}() takes {count} positional argument{} but {} {} given",
            ufunc.name,
            if nin == 1 && ufunc.nout == 0 { "" } else { "s" },
            args.inputs.len(),
            if args.inputs.len() == 1 {
                "was"
            } else {
                "were"
            },
        )));
    }
    if !args.outputs.is_empty() && args.outputs.len() != ufunc.nout {
        return Err(Error::value(
            "The 'out' tuple must have exactly one entry per ufunc output",
        ));
    }
    if !args.signature.is_empty() && args.signature.len() != nargs {
        return Err(Error::value(format!(
            "a type-tuple must be specified of length {nargs} for ufunc '{}'",
            ufunc.name
        )));
    }
    if nargs == 0 {
        return Err(Error::value(format!(
            "ufunc '{}' has no operands",
            ufunc.name
        )));
    }
    for output in args.outputs {
        check_out(*output)?;
    }
    if args
        .where_
        .is_some_and(|mask| mask.dtype.num() != TypeNum::Bool)
    {
        return Err(Error::type_("the where mask must be a boolean array"));
    }
    let unexpected = match ufunc.signature {
        Some(_) if args.where_.is_some() => "where",
        None if matches!(args.axes, CoreAxes::Axis(_)) => "axis",
        None if matches!(args.axes, CoreAxes::Axes(_)) => "axes",
        None if args.keepdims.is_some() => "keepdims",
        _ => return Ok(()),
    };
    Err(Error::type_(format!(
        "{}() got an unexpected keyword argument '{unexpected}'",
        ufunc.name
    )))
}

impl<'a> Prepared<'a> {
    /// Whether [`run`](Self::run) needs the host, because the loop or a cast works
    /// with objects.
    pub fn needs_host(&self) -> bool {
        self.method.flags.contains(LoopFlags::NEEDS_HOST)
            || self.args.on_copy.is_some()
            || self.dtypes.iter().any(DType::needs_api)
            || self
                .operands
                .iter()
                .filter_map(Operand::op_type)
                .any(|operand| operand.dtype.needs_api())
    }

    /// The dtypes the loop works with.
    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    pub fn method(&self) -> &ArrayMethod {
        self.method
    }

    /// The size of the largest operand. NumPy gives up the interpreter lock for
    /// more than 500 elements.
    pub fn size_hint(&self) -> usize {
        let views = self.operands.iter().filter_map(Operand::view);
        views
            .map(|view| product(view.shape) as usize)
            .max()
            .unwrap_or(1)
    }

    /// Computes the result. Where the mask is false, nothing is written: these elements of a new
    /// output are not initialised, unless its dtype [needs that](DType::needs_init).
    ///
    /// # Safety
    /// Inputs and the mask must be readable and outputs writable, also from the
    /// current thread. Nobody else may access outputs, or write to inputs, until
    /// this returns. The host must be available if
    /// [`needs_host`](Self::needs_host) says so.
    ///
    /// What is said about outputs also holds for inputs that the ufunc writes to
    /// ([`Ufunc::op_flags`]). They have to be flagged as writeable for the call to
    /// work.
    pub unsafe fn run(mut self) -> Result<Outputs> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if let Some(core) = &self.core {
                return gufunc::run(&self, core);
            }
            if let Some(mask) = self.args.where_ {
                if self.operands.len() == MAXARGS {
                    return Err(Error::value(
                        "Too many operands when including where= parameter",
                    ));
                }
                return self.run_iterator(Some(mask));
            }
            // Only the iterator knows what special flags of operands mean.
            if self.make_trivial()?
                && self.ufunc.nout == 1
                && self.ufunc.op_flags.is_empty()
                && let Some(output) = self.run_trivial()?
            {
                return Ok(SmallVec::from_buf([output]));
            }
            self.run_iterator(None)
        }
    }

    /// Chooses the inner loop.
    pub(super) fn bind(&self, dtypes: &[DType], steps: &[isize]) -> Result<Loop<'a>> {
        if let Some(func) = self.func {
            return Ok(Loop::with_func(self.method, func));
        }
        let bind = |steps: &[Option<isize>]| Loop::new(self.ufunc, self.method, dtypes, steps);
        match *steps {
            [a, b] => bind(&[Some(a), Some(b)]),
            [a, b, c] => bind(&[Some(a), Some(b), Some(c)]),
            _ => {
                let steps: SmallVec<[_; 8]> = steps.iter().copied().map(Some).collect();
                bind(&steps)
            }
        }
    }

    fn validate_casting(&self) -> Result<()> {
        let is_ready = |(operand, dtype): (&Operand<'_>, &DType)| {
            operand.dtype().is_none_or(|own| own.ptr_eq(dtype))
        };
        if self.operands.iter().zip(&*self.dtypes).all(is_ready) {
            return Ok(());
        }
        let types: SmallVec<[_; 4]> = self.operands.iter().map(Operand::op_type).collect();
        operands::validate_casting(
            self.ufunc,
            self.method,
            &types,
            &self.dtypes,
            self.args.casting,
        )
    }

    /// Checks whether the loop can work on the operands directly. Scalars and small
    /// one-dimensional inputs are cast or copied if that is what it takes
    /// (`check_for_trivial_loop`).
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn make_trivial(&mut self) -> Result<bool> {
        let nin = self.ufunc.nin;
        let force_cast = self.method.flags.contains(LoopFlags::FORCE_CAST_INPUTS);
        for (i, (operand, dtype)) in self.operands.iter_mut().zip(&*self.dtypes).enumerate() {
            let Some(view) = operand.view() else {
                continue;
            };
            let View {
                data,
                shape,
                dtype: own,
                flags,
                ..
            } = view;
            let mut must_copy = !flags.contains(ArrayFlags::ALIGNED);
            if !own.ptr_eq(dtype) {
                let info = cast_info(own, dtype);
                must_copy |= info.is_none_or(|info| info.view_offset != Some(0));
                let is_safe = info.is_some_and(|info| info.permitted_by(self.args.casting));
                if !is_safe && !(force_cast && i < nin) {
                    return Ok(false);
                }
            }
            if !must_copy {
                continue;
            }
            let is_small = match *shape {
                [] => true,
                [len] => len <= self.args.buffer_size as isize,
                _ => false,
            };
            if i >= nin || !is_small {
                return Ok(false);
            }
            if force_cast {
                // Not everything can be cast.
                let check = match shape.is_empty() {
                    true => transfer::check_scalar_cast,
                    false => transfer::check_cast,
                };
                check(own, dtype, Casting::Unsafe)?;
            }
            // `PyArray_CastToType` takes generic units for a request to keep the dtype of
            // the array. The loop then misreads times whose bytes are swapped.
            let dtype = match requested_class(dtype) {
                Some(class) if class == own.num() => own,
                _ => dtype,
            };
            if let Some(on_copy) = self.args.on_copy {
                on_copy(i, dtype)?;
            }
            // SAFETY: inputs are readable.
            let ready = unsafe {
                if shape.is_empty() && Cell::can_hold(dtype) {
                    let class = DTypeClass::Num(dtype.num());
                    Operand::Cell(Cell::cast(own, data, dtype.clone())?, class)
                } else {
                    Operand::Copy(Box::new(cast_row(&view, dtype)?))
                }
            };
            *operand = ready;
        }
        Ok(true)
    }

    /// Computes everything with a single call of the loop, if the operands are 0-d
    /// or have the same shape and are all one-dimensional or contiguous in the same
    /// order (`try_trivial_single_output_loop`). `None` if that is not the case.
    ///
    /// # Safety
    /// See [`run`](Self::run). [`make_trivial`](Self::make_trivial) must have
    /// returned true, and there must be one output.
    unsafe fn run_trivial(&self) -> Result<Option<Option<Allocated>>> {
        const CONTIGUOUS: ArrayFlags = ArrayFlags::C_CONTIGUOUS.with(ArrayFlags::F_CONTIGUOUS);
        let nin = self.ufunc.nin;
        // The order of all contiguous operands.
        let mut layout = match self.args.order {
            Order::C => ArrayFlags::C_CONTIGUOUS,
            Order::F => ArrayFlags::F_CONTIGUOUS,
            _ => ArrayFlags::NONE,
        };
        let mut shape: &[isize] = &[];
        let mut args: SmallVec<[*mut u8; 4]> = SmallVec::new();
        let mut steps: SmallVec<[isize; 4]> = SmallVec::new();
        for (i, operand) in self.operands.iter().enumerate() {
            let Some(view) = operand.view() else {
                continue;
            };
            args.push(view.data);
            if view.shape.is_empty() && i < nin {
                // A step of 0 repeats the element.
                steps.push(0);
                continue;
            }
            if shape.is_empty() {
                shape = view.shape;
            } else if shape != view.shape {
                return Ok(None);
            }
            if let [stride] = *view.strides {
                steps.push(stride);
                continue;
            }
            steps.push(view.dtype.itemsize() as isize);
            let own_layout = view.flags & CONTIGUOUS;
            if own_layout == ArrayFlags::NONE {
                return Ok(None);
            }
            if layout == ArrayFlags::NONE {
                layout = own_layout;
            } else if layout != own_layout {
                return Ok(None);
            }
        }

        let mut dtypes = &*self.dtypes;
        let claimed: SmallVec<[DType; 4]>;
        let output = match &self.operands[nin] {
            Operand::Array(output) => {
                for operand in &self.operands[..nin] {
                    // The other operands have memory of their own.
                    if let Operand::Array(input) = operand
                        && !equivalently_iterable_overlap_ok(input, output, true, false)
                    {
                        return Ok(None);
                    }
                }
                // Contiguous outputs do not overlap with themselves.
                if let [stride] = output.strides[..]
                    && stride < output.itemsize() as isize
                    && stride != 0
                {
                    return Ok(None);
                }
                None
            }
            _ => {
                let order = match layout {
                    ArrayFlags::F_CONTIGUOUS => Order::F,
                    _ => Order::C,
                };
                let dtype = dtypes[nin].of_new_array();
                let output = if dtype.itemsize() == dtypes[nin].itemsize() {
                    Allocated::uninit(shape, dtype, order)?
                } else {
                    // The loop does not write the characters that there is room for.
                    Allocated::zeros(shape, dtype, order)?
                };
                if dtypes[nin].num() == TypeNum::VString {
                    // The output's dtype owns the memory for its strings.
                    let mut with_output: SmallVec<[DType; 4]> = dtypes.into();
                    with_output[nin] = output.raw().dtype.clone();
                    claimed = with_output;
                    dtypes = &claimed;
                }
                args.push(output.raw().data);
                steps.push(dtypes[nin].itemsize() as isize);
                Some(output)
            }
        };
        let count = product(shape);
        if count == 0 {
            return Ok(Some(output));
        }
        let inner = self.bind(dtypes, &steps)?;
        let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
        errstate::checked(&self.ufunc.name, check, || {
            // SAFETY: the operands have `count` elements at these distances, of the
            // loop's dtypes, aligned. Outputs are not read later by the loop.
            unsafe { inner.call(dtypes, &args, &[count], &steps) }
        })?;
        Ok(Some(output))
    }

    /// Computes with the help of an iterator, which casts through buffers
    /// (`execute_ufunc_loop`). With a mask, only elements where it is true are
    /// computed.
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn run_iterator(&self, mask: Option<&RawArray>) -> Result<Outputs> {
        self.validate_casting()?;
        let (nin, nargs) = (self.ufunc.nin, self.operands.len());
        let output = match mask {
            Some(_) => OpFlags::WRITEMASKED | OUTPUT,
            None => OpFlags::WRITEONLY | OUTPUT,
        };
        let mut ops: SmallVec<[IterOperand; 4]> = SmallVec::with_capacity(nargs + 1);
        for (i, operand) in self.operands.iter().enumerate() {
            let array = operand.to_raw();
            let mut flags = self
                .ufunc
                .operand_flags(i, if i < nin { INPUT } else { output });
            if i >= nin && mask.is_some() {
                flags |= match array {
                    // Elements that are not computed must survive a round trip through a
                    // buffer or a copy.
                    Some(_) => OpFlags::READWRITE,
                    None => OpFlags::WRITEONLY,
                };
            }
            ops.push(IterOperand {
                array,
                flags,
                dtype: Some(self.dtypes[i].clone()),
            });
        }
        if let Some(mask) = mask {
            ops.push(IterOperand {
                array: Some(mask.clone()),
                flags: OpFlags::READONLY | OpFlags::ARRAYMASK,
                dtype: None,
            });
        }
        let flags = self.ufunc.iter_flags
            | IterFlags::EXTERNAL_LOOP
            | IterFlags::REFS_OK
            | IterFlags::ZEROSIZE_OK
            | IterFlags::BUFFERED
            | IterFlags::GROWINNER
            | IterFlags::DELAY_BUFALLOC
            | IterFlags::COPY_IF_OVERLAP;
        let objects: SmallVec<[usize; 4]> = self
            .operands
            .iter()
            .map(Operand::identity)
            .chain(mask.map(|_| 0))
            .collect();
        let options = IterOptions {
            buffer_size: self.args.buffer_size,
            // What a loop has not written because of an error is written back, too.
            zero_buffers: self.method.flags.contains(LoopFlags::DEFERS_ERRORS)
                && matches!(self.method.func, Some(LoopFn::Strided(_))),
            objects: Some(&objects),
            ..IterOptions::default()
        };
        // Casts were checked already.
        // SAFETY: the caller vouches for the arrays; the outputs that are taken out
        // below are not dropped before the iterator.
        let mut iter =
            unsafe { NdIter::new(&ops, flags, self.args.order, Casting::Unsafe, options)? };
        if iter.iter_size() != 0 {
            let dtypes: SmallVec<[DType; 4]> = iter.dtypes()[..nargs].into();
            let inner = self.bind(&dtypes, &iter.inner_strides()[..nargs])?;
            let check = may_raise_fp_errors(inner.flags(), iter.transfer_flags());
            let by_python =
                dtypes[nin..]
                    .iter()
                    .zip(&self.operands[nin..])
                    .any(|(from, output)| {
                        output
                            .dtype()
                            .is_some_and(|to| is_stored_by_python(from, to))
                    });
            errstate::checked(&self.ufunc.name, check, || {
                // This can already cast elements into the buffers.
                iter.reset()?;
                loop {
                    let (args, n) = (iter.data_ptrs(), iter.inner_size());
                    let steps = iter.inner_strides();
                    // SAFETY: the iterator hands out valid, aligned elements.
                    unsafe {
                        if mask.is_none() {
                            inner.call_part(&dtypes, args, &[n], steps)?;
                        } else {
                            call_masked(&inner, &dtypes, args, n, steps)?;
                        }
                    }
                    if by_python && inner.has_error() || !iter.iternext()? {
                        return inner.finish();
                    }
                }
            })?;
        }
        finish(iter, nin..nargs)
    }
}

/// A new array with the elements of a small input, which has one axis at most
/// (`PyArray_CastToType`).
///
/// # Safety
/// The input must be readable.
unsafe fn cast_row(array: &View<'_>, dtype: &DType) -> Result<Allocated> {
    let result = Allocated::uninit(array.shape, dtype.clone(), Order::C)?;
    let to = result.raw();
    let (len, from_step, to_step) = match (array.shape, array.strides, &to.strides[..]) {
        (&[len], &[from_step], &[to_step]) if len > 0 => (len as usize, from_step, to_step),
        ([], ..) => (1, 0, 0),
        // Conversions can warn even if there is nothing to convert.
        _ => {
            let array = RawArray::new(
                array.data,
                array.shape,
                array.strides,
                array.dtype.clone(),
                false,
            );
            // SAFETY: guaranteed by the caller.
            unsafe { transfer::assign_array(to, &array, None, Casting::Unsafe)? };
            return Ok(result);
        }
    };
    // SAFETY: as many elements as both arrays have.
    unsafe {
        transfer::cast_raw_arrays(
            len,
            array.data,
            to.data,
            from_step,
            to_step,
            array.dtype,
            &to.dtype,
        )?
    };
    Ok(result)
}

/// `NPY_UFUNC_DEFAULT_INPUT_FLAGS`
pub(super) const INPUT: OpFlags = OpFlags::READONLY
    .with(OpFlags::ALIGNED)
    .with(OpFlags::OVERLAP_ASSUME_ELEMENTWISE);

/// `NPY_UFUNC_DEFAULT_OUTPUT_FLAGS`
pub(super) const OUTPUT: OpFlags = OpFlags::ALIGNED
    .with(OpFlags::ALLOCATE)
    .with(OpFlags::NO_BROADCAST)
    .with(OpFlags::NO_SUBTYPE)
    .with(OpFlags::OVERLAP_ASSUME_ELEMENTWISE);

/// Whether floating point errors have to be checked for after a loop with casts
/// through buffers (`PyArrayMethod_COMBINED_FLAGS`).
pub(super) fn may_raise_fp_errors(of_loop: LoopFlags, of_casts: LoopFlags) -> bool {
    !(of_loop & of_casts).contains(LoopFlags::NO_FP_ERRORS)
}

/// Takes the new arrays from an iterator, and lets it write copies back.
pub(super) fn finish(mut iter: NdIter, outputs: std::ops::Range<usize>) -> Result<Outputs> {
    let outputs = outputs
        .map(|i| match iter.operand_kind(i) {
            OperandKind::Allocated => iter.take_allocated(i),
            _ => None,
        })
        .collect();
    iter.close()?;
    Ok(outputs)
}

/// Calls a loop for every run of true values in the mask, which is the operand
/// after the loop's own (`generic_masked_strided_loop`). [`Loop::finish`] has to follow
/// in the end.
///
/// # Safety
/// As for [`Loop::call`], for `n` elements.
pub(super) unsafe fn call_masked(
    inner: &Loop<'_>,
    dtypes: &[DType],
    args: &[*mut u8],
    n: isize,
    steps: &[isize],
) -> Result<()> {
    let nargs = dtypes.len();
    let mut run: SmallVec<[*mut u8; 4]> = args[..nargs].into();
    // SAFETY: the mask is readable, and runs stay within the operands.
    unsafe {
        transfer::for_true_runs(args[nargs], steps[nargs], n as usize, |start, len| {
            for (run, (arg, step)) in run.iter_mut().zip(args.iter().zip(steps)) {
                *run = arg.wrapping_offset(start as isize * step);
            }
            inner.call_part(dtypes, &run, &[len as isize], steps)
        })
    }
}
