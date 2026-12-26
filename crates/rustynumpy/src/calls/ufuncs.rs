//! Dtypes of results, and calls of ufuncs.

use super::*;

/// What `np.result_type` looks at.
pub fn op_type(operand: &Operand<'_>) -> engine::dtype::OpType {
    match operand {
        Operand::Number(Number::Int(_)) => OpType::PyInt,
        Operand::Number(Number::Float(_)) => OpType::PyFloat,
        Operand::Number(Number::Complex(_)) => OpType::PyComplex,
        Operand::Borrowed(array) => OpType::Concrete(array.raw().dtype.clone()),
        Operand::Owned(array) | Operand::View(array) => OpType::Concrete(array.raw().dtype.clone()),
    }
}

/// `np.result_type(*operands)`
pub fn result_type(operands: &[Operand<'_>]) -> Result<DType> {
    let types: Vec<_> = operands.iter().map(op_type).collect();
    DType::new(engine::dtype::result_type(&types)?)
}

/// `np.min_scalar_type(array)`
pub fn min_scalar_type(array: &ArrayView<'_>) -> Result<DType> {
    // SAFETY: the array can be read.
    DType::new(unsafe { engine::dtype::min_scalar_type(array.raw()) })
}

pub(super) fn to_array<'a>(operand: &'a Operand<'_>) -> Cow<'a, ArrayView<'a>> {
    match operand {
        Operand::Borrowed(array) => Cow::Borrowed(array),
        Operand::Owned(array) | Operand::View(array) => Cow::Borrowed(array),
        Operand::Number(number) => Cow::Owned(number.array().0),
    }
}

/// The option `dtype` of a ufunc, as the engine wants it.
fn class_of(dtype: &DType) -> Result<DTypeClass> {
    let num = dtype.engine().num();
    if !engine::DType::builtin_ref(num).equiv(dtype.engine()) {
        return Err(Error::type_(
            "The `dtype` and `signature` arguments to ufuncs only select the general DType and \
             not details such as the byte order or time unit. You can avoid this error by using \
             the scalar types `np.float64` or the dtype string notation.",
        ));
    }
    Ok(DTypeClass::Num(num))
}

/// The numbers among the operands, in a form that the engine can borrow.
type Literals = SmallVec<[Option<Literal>; 2]>;

fn literals(operands: &[Operand<'_>]) -> Literals {
    let literal = |operand: &Operand<'_>| match operand {
        Operand::Number(number) => Some(number.literal()),
        _ => None,
    };
    operands.iter().map(literal).collect()
}

fn inputs<'a>(operands: &'a [Operand<'_>], literals: &'a Literals) -> SmallVec<[Input<'a>; 2]> {
    operands
        .iter()
        .zip(literals)
        .map(|(operand, literal)| input(operand, literal))
        .collect()
}

fn input<'a>(operand: &'a Operand<'_>, literal: &'a Option<Literal>) -> Input<'a> {
    match operand {
        Operand::Borrowed(array) => Input::Array(array.raw()),
        Operand::Owned(array) | Operand::View(array) => Input::Array(array.raw()),
        Operand::Number(_) => Input::Literal(literal.as_ref().expect("made for this number")),
    }
}

/// Calls a ufunc with its default options.
pub fn ufunc(ufunc: &Ufunc, operands: &[Operand<'_>]) -> Result<Results> {
    let literals = literals(operands);
    let inputs = inputs(operands, &literals);
    let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the inputs can be read.
    unsafe { finish(prepared) }
}

/// The same for operands that are borrowed.
pub(super) fn ufunc_ref(ufunc: &Ufunc, operands: &[&Operand<'_>; 2]) -> Result<Results> {
    let literal = |operand: &Operand<'_>| match operand {
        Operand::Number(number) => Some(number.literal()),
        _ => None,
    };
    let literals = operands.map(literal);
    let inputs = [
        input(operands[0], &literals[0]),
        input(operands[1], &literals[1]),
    ];
    let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the inputs can be read.
    unsafe { finish(prepared) }
}

/// The results of a ufunc.
pub type Results = SmallVec<[Array; 1]>;

/// # Safety
/// There must be no `where_`, or else an output for each result. For the rest, see
/// [`Prepared::run`].
pub(super) unsafe fn finish(prepared: Prepared<'_>) -> Result<Results> {
    // SAFETY: passed on. Without a mask, all elements are written.
    unsafe {
        prepared
            .run()?
            .into_iter()
            .flatten()
            .map(|array| wrap(array))
            .collect()
    }
}

/// Calls a ufunc with one result. This takes the memory of an operand that was given away, if
/// possible: large new arrays take more time to get their memory than to compute.
pub fn ufunc_one(function: &Ufunc, operands: &mut [Operand<'_>]) -> Result<Array> {
    for i in 0..operands.len() {
        if let Operand::Owned(array) = &mut operands[i]
            && array.is_reusable()
            && let Some(result) = replace_operand(function, operands, i)?
        {
            return Ok(result);
        }
    }
    let mut results = ufunc(function, operands)?;
    Ok(results.pop().expect("a ufunc with one result"))
}

/// Writes the result of a ufunc to one of its operands, if that has the right shape and dtype.
fn replace_operand(ufunc: &Ufunc, operands: &mut [Operand<'_>], i: usize) -> Result<Option<Array>> {
    let Operand::Owned(target) = &operands[i] else {
        return Ok(None);
    };
    let shape = &target.raw().shape;
    let has_same_shape = |operand: &Operand<'_>| match operand {
        Operand::Number(_) => true,
        Operand::Borrowed(array) => array.ndim() == 0 || array.raw().shape == *shape,
        Operand::Owned(array) | Operand::View(array) => {
            array.ndim() == 0 || array.raw().shape == *shape
        }
    };
    if ufunc.signature.is_some()
        || !operands.iter().all(has_same_shape)
        || !has_result(ufunc, operands, &target.raw().dtype)?
    {
        return Ok(None);
    }
    let nothing = Operand::Number(Number::Int(0));
    let Operand::Owned(mut target) = std::mem::replace(&mut operands[i], nothing) else {
        unreachable!("just checked");
    };
    {
        let mut elements = target.elements_mut()?;
        let target = elements.raw_mut();
        let literals = literals(operands);
        let mut inputs = inputs(operands, &literals);
        inputs[i] = Input::Array(target);
        // SAFETY: the inputs can be read. Those that are not the output share no memory with
        // it. The engine makes a copy if the loop could read elements that it has overwritten.
        unsafe { call(ufunc, &inputs, &[Some(target)], &Call::default())? };
    }
    Ok(Some(target.into_owned()))
}

/// Calls a ufunc that writes its results to memory that nobody else uses.
pub fn ufunc_into(
    ufunc: &Ufunc,
    operands: &[Operand<'_>],
    targets: &mut [crate::ArrayViewMut<'_>],
    options: &Call,
) -> Result<()> {
    let outputs: SmallVec<[_; 2]> = targets
        .iter_mut()
        .map(|target| Some(target.raw_mut()))
        .collect();
    let literals = literals(operands);
    // SAFETY: the inputs can be read, and the outputs share no memory with them.
    unsafe { call(ufunc, &inputs(operands, &literals), &outputs, options)? };
    Ok(())
}

/// `ufunc(target, *others, out=target)`: replaces the elements of an array.
pub fn update(
    ufunc: &Ufunc,
    target: &mut Elements<'_>,
    others: &[Operand<'_>],
    options: &Call,
) -> Result<()> {
    let target = target.raw_mut();
    let literals = literals(others);
    let mut operands: SmallVec<[Input<'_>; 2]> = smallvec::smallvec![Input::Array(target)];
    operands.extend(inputs(others, &literals));
    // SAFETY: the inputs can be read. Those that are not the output share no memory with it. The
    // engine makes a copy if the loop could read elements that it has overwritten already.
    unsafe { call(ufunc, &operands, &[Some(target)], options)? };
    Ok(())
}

/// Calls a ufunc with options.
pub fn ufunc_with(ufunc: &Ufunc, operands: &[Operand<'_>], options: &Call) -> Result<Results> {
    let literals = literals(operands);
    let inputs = inputs(operands, &literals);
    let Some(mask) = &options.where_ else {
        // SAFETY: the inputs can be read.
        return unsafe { call(ufunc, &inputs, &[], options) };
    };
    // Elements that the mask leaves out are zero.
    let signature = signature(ufunc, options)?;
    let args = CallArgs {
        signature: &signature,
        casting: options.casting.engine(),
        where_: Some(mask.raw()),
        ..CallArgs::new(&inputs)
    };
    let prepared = prepare(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    let shapes: SmallVec<[&[isize]; 4]> = operands
        .iter()
        .filter_map(|operand| match operand {
            Operand::Borrowed(array) => Some(&array.raw().shape[..]),
            Operand::Owned(array) | Operand::View(array) => Some(&array.raw().shape[..]),
            Operand::Number(_) => None,
        })
        .chain([&mask.raw().shape[..]])
        .collect();
    let shape = dims::broadcast_shapes(&shapes)?;
    let mut results = Results::new();
    for dtype in &prepared.dtypes()[ufunc.nin..] {
        let dtype = DType::new(dtype.clone())?;
        results.push(Array::zeroed_in(&shape, &dtype, options.order.engine())?);
    }
    let mut targets = SmallVec::<[_; 1]>::new();
    for result in &mut results {
        targets.push(result.elements_mut()?);
    }
    ufunc_into(ufunc, operands, &mut targets, options)?;
    drop(targets);
    Ok(results)
}

/// `dtype=`: the class of all outputs.
fn signature(ufunc: &Ufunc, options: &Call) -> Result<SmallVec<[Option<DTypeClass>; 3]>> {
    let Some(dtype) = options.dtype.get()? else {
        return Ok(SmallVec::new());
    };
    let class = class_of(dtype)?;
    Ok((0..ufunc.nargs())
        .map(|i| (i >= ufunc.nin).then_some(class))
        .collect())
}

/// `axes=`: a list of axes for each operand.
struct AxesOfOperands<'a>(&'a [Vec<isize>]);

impl AxesList for AxesOfOperands<'_> {
    fn len(&self) -> Result<usize> {
        Ok(self.0.len())
    }

    fn tuple_len(&self, operand: usize) -> Option<usize> {
        self.0.get(operand).map(Vec::len)
    }

    fn axis(&self, operand: usize, index: usize) -> Result<i32> {
        core_axis(self.0[operand][index])
    }
}

fn core_axis(axis: isize) -> Result<i32> {
    // Python's error for such numbers is about the C type.
    i32::try_from(axis).map_err(|_| Error::overflow("the axis is too large"))
}

/// # Safety
/// The inputs must be readable, and nobody else may use the outputs. If there is a mask, there
/// must be an output for each result.
unsafe fn call(
    ufunc: &Ufunc,
    inputs: &[Input<'_>],
    outputs: &[Option<&RawArray>],
    options: &Call,
) -> Result<Results> {
    let axis = || core_axis(options.axis.unwrap_or(-1));
    let axes = options.axes.as_deref().map(AxesOfOperands);
    let args = CallArgs {
        outputs,
        where_: options.where_.as_ref().map(|mask| mask.raw()),
        signature: &signature(ufunc, options)?,
        casting: options.casting.engine(),
        order: options.order.engine(),
        axes: match (&axes, options.axis) {
            (Some(axes), _) => CoreAxes::Axes(axes),
            (None, Some(_)) => CoreAxes::Axis(&axis),
            (None, None) => CoreAxes::Default,
        },
        keepdims: options.keepdims.then_some(true),
        ..CallArgs::new(inputs)
    };
    let prepared = prepare(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: passed on.
    unsafe { finish(prepared) }
}

/// Finds out whether the results of a ufunc have this dtype.
pub fn has_result(ufunc: &Ufunc, operands: &[Operand<'_>], dtype: &engine::DType) -> Result<bool> {
    let literals = literals(operands);
    let inputs = inputs(operands, &literals);
    let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
    Ok(prepared.dtypes()[ufunc.nin..]
        .iter()
        .all(|result| result.ptr_eq(dtype)))
}

/// `axis=` of reductions.
fn reduce_axes(axes: &Axes) -> ReduceAxes<'_> {
    match axes.list() {
        None => ReduceAxes::All,
        Some([axis]) => ReduceAxes::One(*axis),
        Some(axes) => ReduceAxes::Several(axes),
    }
}

/// `ufunc.reduce(array, ...)`
pub fn reduce(ufunc: &Ufunc, array: &ArrayView<'_>, options: &Reduce) -> Result<Array> {
    match reduction(ufunc, array, None, options)? {
        // SAFETY: a reduction writes every element.
        Some(result) => unsafe { wrap(result) },
        None => unreachable!("there is no `out`"),
    }
}

/// `ufunc.reduce(array, out=target, ...)`
pub fn reduce_into(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    target: &mut Elements<'_>,
    options: &Reduce,
) -> Result<()> {
    reduction(ufunc, array, Some(target), options)?;
    Ok(())
}

fn reduction(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    target: Option<&mut Elements<'_>>,
    options: &Reduce,
) -> Result<Option<Allocated>> {
    let initial = options.initial.as_ref().map(single_literal).transpose()?;
    let args = ReduceArgs {
        axes: reduce_axes(&options.axis),
        dtype: options.dtype.get()?.map(class_of).transpose()?,
        out: target.map(Elements::raw_mut),
        keepdims: options.keepdims,
        initial: initial.as_ref().map_or(Initial::Default, Initial::Literal),
        where_: options.where_.as_ref().map(|mask| mask.raw()),
        ..ReduceArgs::new(array.raw())
    };
    let prepared = prepare_reduce(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the array and the mask can be read, and share no memory with the target.
    unsafe { prepared.run() }
}

/// A number that was given as an option, perhaps as an array with one element.
fn single_literal(value: &crate::args::Single) -> Result<Literal> {
    use crate::args::Single;
    let array = match value {
        Single::Number(number) => return Ok(number.literal()),
        Single::Array(array) => array,
    };
    let num = array.raw().dtype.num();
    if num.is_bool() || num.is_unsigned() {
        Ok(Literal::int(array.item::<u64>()?.into()))
    } else if num.is_integer() {
        Ok(Literal::int(array.item::<i64>()?.into()))
    } else if num.is_float() {
        Ok(Literal::float(array.item()?))
    } else if num.is_complex() {
        Ok(Literal::complex(array.item()?))
    } else {
        Err(Error::type_(format!(
            "a value of {:?} is not supported here, only numbers",
            array.dtype()
        )))
    }
}

/// `ufunc.accumulate(array, axis, dtype)`
pub fn accumulate(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    axis: isize,
    dtype: Option<&DType>,
) -> Result<Array> {
    let args = AccumulateArgs {
        axes: ReduceAxes::One(axis),
        dtype: dtype.map(class_of).transpose()?,
        ..AccumulateArgs::new(array.raw())
    };
    let prepared = prepare_accumulate(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(prepared.run()?.expect("there is no `out`")) }
}

/// `ufunc.reduceat(array, indices, axis, dtype)`
pub fn reduceat(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    indices: &[isize],
    axis: isize,
    dtype: Option<&DType>,
) -> Result<Array> {
    let args = AccumulateArgs {
        axes: ReduceAxes::One(axis),
        dtype: dtype.map(class_of).transpose()?,
        ..AccumulateArgs::new(array.raw())
    };
    let prepared = prepare_reduceat(ufunc, &args, indices)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: as above.
    unsafe { wrap(prepared.run()?.expect("there is no `out`")) }
}

/// `ufunc.at(array, index, other)`
pub fn at(
    ufunc: &Ufunc,
    array: &mut Elements<'_>,
    index: &Index<'_>,
    other: Option<&Operand<'_>>,
) -> Result<()> {
    let raw = array.raw_mut();
    let other = other.map(to_array);
    let prepared = engine::ufunc::at::prepare_at(ufunc, raw, other.as_deref().map(ArrayView::raw))?;
    if prepared.needs_host() {
        dtype::check(&raw.dtype)?;
        other
            .as_deref()
            .map_or(Ok(()), |other| dtype::check(&other.raw().dtype))?;
    }
    let index = engine_index(index, &raw.shape)?;
    // SAFETY: only we have the elements. The other arrays can be read, and share no memory with
    // them.
    unsafe { prepared.run(index) }
}
