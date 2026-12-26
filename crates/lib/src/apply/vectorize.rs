//! `np.vectorize`.

use std::cell::RefCell;
use std::collections::HashSet;

use rustynumpy_core::args::Order;
use rustynumpy_core::array::{broadcast_shapes, ndindex};
use rustynumpy_core::create::{ArrayOpts, IntoArray, LikeOpts, Nested, array_with, asarray};
use rustynumpy_core::create::{asanyarray, empty, empty_like_with};
use rustynumpy_core::datetime::calendar::{
    DateTimeItem, TimeDeltaItem, cast_timedelta_to_timedelta, datetime_item, timedelta_item,
};
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::element::Element;
use rustynumpy_core::object::{ObjectRef, runtime};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::strided::best_axis_order;
use rustynumpy_core::{DType, Index, NdArray, Operand, Result, Scalar, TypeNum, bail, c128, err};

use super::signature::{CoreDims, DimSizes, Signature};
use crate::number::python_number;

/// Named arguments of a call.
pub type Kwargs = [(String, Operand)];

/// Dtypes of the results (`otypes=`).
#[derive(Clone, Debug)]
pub enum Otypes {
    /// One type character for each result, such as `"dl"`.
    Codes(String),
    DTypes(Vec<DType>),
}
impl From<&str> for Otypes {
    fn from(codes: &str) -> Otypes {
        Otypes::Codes(codes.to_owned())
    }
}
impl From<Vec<DType>> for Otypes {
    fn from(dtypes: Vec<DType>) -> Otypes {
        Otypes::DTypes(dtypes)
    }
}

/// An argument that is passed on as it is: its position, or its name.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Excluded {
    Position(usize),
    Name(String),
}
impl From<usize> for Excluded {
    fn from(position: usize) -> Excluded {
        Excluded::Position(position)
    }
}
impl From<&str> for Excluded {
    fn from(name: &str) -> Excluded {
        Excluded::Name(name.to_owned())
    }
}

/// Options of [`Vectorize`].
#[derive(Clone, Debug, Default)]
pub struct VectorizeOpts {
    /// Dtypes of the results. If not given, they are those of the results for the first
    /// elements.
    pub otypes: Option<Otypes>,
    /// Text that describes the function.
    pub doc: Option<String>,
    /// Arguments that are not vectorized.
    pub excluded: Vec<Excluded>,
    /// Keep the first results, which are needed for the dtypes, instead of calling the function
    /// a second time for the same elements.
    pub cache: bool,
    /// The dimensions of the arrays that the function takes and returns, such as
    /// `"(m,n),(n)->(m)"`. It is called with single elements otherwise.
    pub signature: Option<String>,
    #[doc(hidden)]
    pub __more: (),
}

type Function<'a> = dyn Fn(&[Operand], &Kwargs) -> Result<Returned> + 'a;

/// What the function returned. Plain numbers do without an array for each.
#[derive(Clone)]
enum Returned {
    Number(WeakScalar),
    Other(Nested),
}

impl Returned {
    fn new<R: IntoArray>(value: R) -> Returned {
        // As an operand `i32` has no dtype. As a result it is an `int32`, like in arrays.
        let is_i32 = size_of::<R>() == size_of::<i32>();
        match value.as_weak() {
            Some(number) if !is_i32 => Returned::Number(number),
            _ => Returned::Other(value.into_nested()),
        }
    }

    fn into_nested(self) -> Nested {
        match self {
            Returned::Number(v) => v.into_nested(),
            Returned::Other(v) => v,
        }
    }

    /// A tuple is several results.
    fn split(self) -> Vec<Returned> {
        match self {
            Returned::Other(Nested::Tuple(results)) => {
                results.into_iter().map(Returned::Other).collect()
            }
            one => vec![one],
        }
    }
}

/// A function of single elements that is called for all elements of arrays: `np.vectorize`.
///
/// Arguments are broadcast against each other. The function gets elements as Python has them:
/// integers, floats and complex numbers without a dtype, everything else as an array without
/// axes. Two calls are different. To find out the dtypes of the results, the function is called
/// once more for the first elements, with their dtypes, unless `otypes` or a signature are
/// given. With a signature it gets arrays with the dtypes of the arguments.
///
/// A function returns a number, text or array. Tuples, and [`Nested::Tuple`], are several
/// results.
///
/// ```
/// use rustynumpy_core::{NdArray, umath};
/// use rustynumpy_lib::apply::Vectorize;
/// let distance = Vectorize::new(|a| umath::absolute(umath::subtract(&a[0], &a[1])?));
/// let d = distance.call(&[NdArray::from([1i64, 2, 3, 4]).into(), 2.into()])?;
/// assert_eq!(d.to_vec::<i64>()?, [1, 0, 1, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub struct Vectorize<'a> {
    function: Box<Function<'a>>,
    otypes: Option<Vec<DType>>,
    excluded: HashSet<Excluded>,
    cache: bool,
    signature: Option<Signature>,
    /// Text that describes the function (`__doc__`).
    pub doc: Option<String>,
}

impl<'a> Vectorize<'a> {
    /// `np.vectorize(function)`
    pub fn new<R: IntoArray>(function: impl Fn(&[Operand]) -> Result<R> + 'a) -> Vectorize<'a> {
        Self::with_opts(function, &VectorizeOpts::default()).expect("the defaults are valid")
    }

    /// `np.vectorize(function, otypes, doc, excluded, cache, signature)`
    pub fn with_opts<R: IntoArray>(
        function: impl Fn(&[Operand]) -> Result<R> + 'a,
        opts: &VectorizeOpts,
    ) -> Result<Vectorize<'a>> {
        Self::with_kwargs(
            move |args, kwargs| {
                if let Some((name, _)) = kwargs.first() {
                    bail!(Type, "function got an unexpected keyword argument '{name}'");
                }
                function(args)
            },
            opts,
        )
    }

    /// The same for a function that also takes named arguments.
    pub fn with_kwargs<R: IntoArray>(
        function: impl Fn(&[Operand], &Kwargs) -> Result<R> + 'a,
        opts: &VectorizeOpts,
    ) -> Result<Vectorize<'a>> {
        let otypes = match &opts.otypes {
            None => None,
            Some(Otypes::Codes(codes)) => {
                let dtype = |c: char| {
                    if !"?bhilqpBHILQPefdgFDGSUVOMm".contains(c) {
                        bail!(Value, "Invalid otype specified: {c}");
                    }
                    DType::from_text(&c.to_string(), false)
                };
                Some(codes.chars().map(dtype).collect::<Result<_>>()?)
            }
            // The length of strings is that of the longest one.
            Some(Otypes::DTypes(dtypes)) => {
                Some(dtypes.iter().map(without_length).collect::<Result<_>>()?)
            }
        };
        Ok(Vectorize {
            function: Box::new(move |args, kwargs| function(args, kwargs).map(Returned::new)),
            otypes,
            excluded: opts.excluded.iter().cloned().collect(),
            cache: opts.cache,
            signature: opts.signature.as_deref().map(Signature::parse).transpose()?,
            doc: opts.doc.clone(),
        })
    }

    /// Call the function for all elements, and return its only result.
    pub fn call(&self, args: &[Operand]) -> Result<NdArray> {
        let mut out = self.call_with(args, &[])?;
        if out.len() != 1 {
            bail!(Value, "the function has {} results: use call_with", out.len());
        }
        Ok(out.remove(0))
    }

    /// Call the function with positional and named arguments, and return all its results.
    pub fn call_with(&self, args: &[Operand], kwargs: &Kwargs) -> Result<Vec<NdArray>> {
        let included = |e: Excluded| !self.excluded.contains(&e);
        let positions: Vec<usize> =
            (0..args.len()).filter(|&i| included(Excluded::Position(i))).collect();
        let names: Vec<usize> =
            (0..kwargs.len()).filter(|&i| included(Excluded::Name(kwargs[i].0.clone()))).collect();
        let vectorized: Vec<Operand> = (positions.iter().map(|&i| args[i].clone()))
            .chain(names.iter().map(|&i| kwargs[i].1.clone()))
            .collect();
        // The arguments of the function: all but the excluded ones are replaced in each call.
        let current = RefCell::new((args.to_vec(), kwargs.to_vec()));
        let function = |values: &[Operand]| {
            let mut now = current.borrow_mut();
            for (&i, v) in positions.iter().zip(values) {
                now.0[i] = v.clone();
            }
            for (&i, v) in names.iter().zip(&values[positions.len()..]) {
                now.1[i].1 = v.clone();
            }
            (self.function)(&now.0, &now.1)
        };
        if let Some(signature) = &self.signature {
            return self.call_with_signature(&function, &vectorized, signature);
        }
        if vectorized.is_empty() {
            let results = function(&[])?.split().into_iter();
            return results.map(|r| asanyarray(r.into_nested())).collect();
        }
        self.call_for_elements(&function, &vectorized)
    }

    /// `_vectorize_call` without a signature
    fn call_for_elements(
        &self,
        function: &dyn Fn(&[Operand]) -> Result<Returned>,
        args: &[Operand],
    ) -> Result<Vec<NdArray>> {
        let args: Vec<NdArray> = args.iter().map(Operand::to_array).collect::<Result<_>>()?;
        let mut cached = None;
        let otypes = match &self.otypes {
            Some(otypes) => otypes.clone(),
            None => {
                if args.iter().any(|a| a.size() == 0) {
                    bail!(Value, "cannot call `vectorize` on size 0 inputs unless `otypes` is set");
                }
                let first: Vec<Operand> = args.iter().map(first_element).collect::<Result<_>>()?;
                let result = function(&first)?;
                cached = self.cache.then(|| result.clone());
                (result.split().into_iter())
                    .map(|r| {
                        let code = asarray(r.into_nested())?.dtype().char();
                        DType::from_text(&code.to_string(), false)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
        };

        const MAX_OPERANDS: usize = 64;
        let (nin, nout) = (args.len(), otypes.len());
        if nin + nout > MAX_OPERANDS {
            bail!(
                Value,
                "Cannot construct a ufunc with more than {MAX_OPERANDS} operands (requested \
                 number were: inputs = {nin} and outputs = {nout})"
            );
        }
        let shape = ufunc_shape(&args)?;
        let order = object_order(&args, &shape);
        let contiguous = if nout == 1 { contiguous_strides(&args, &shape) } else { None };
        let ordered: Vec<usize> = order.iter().map(|&ax| shape[ax]).collect();
        // The arguments with their axes from the slowest to the fastest one.
        let walked: Vec<NdArray> = (args.iter())
            .map(|a| {
                let axes: Vec<isize> = order.iter().map(|&ax| ax as isize).collect();
                let native = a.dtype().to_native();
                a.astype(&native)?.broadcast_to(&shape[..])?.transpose(axes)
            })
            .collect::<Result<_>>()?;
        let size: usize = ordered.iter().product();
        let mut columns: Vec<Vec<Returned>> = vec![Vec::new(); nout];
        for column in &mut columns {
            // Broadcasting can ask for far more results than there are arguments.
            column.try_reserve_exact(size).map_err(|_| err!(Memory, ""))?;
        }
        let mut values = Vec::with_capacity(args.len());
        let mut position = vec![0; ordered.len()];
        for _ in 0..size {
            values.clear();
            for a in &walked {
                values.push(python_value(a, &position)?);
            }
            let result = match cached.take() {
                Some(result) => result,
                None => function(&values)?,
            };
            if let [column] = &mut columns[..] {
                // One result that is a tuple stays one.
                column.push(result);
            } else {
                let results = result.split();
                if results.len() != nout {
                    // NumPy stops here without an error, and leaves `None` for all other
                    // elements.
                    return Err(wrong_count(nout, results.len()));
                }
                for (column, result) in columns.iter_mut().zip(results) {
                    column.push(result);
                }
            }
            for (i, &n) in position.iter_mut().zip(&ordered).rev() {
                *i += 1;
                if *i < n {
                    break;
                }
                *i = 0;
            }
        }
        let back = inverse(&order);
        (columns.into_iter().zip(&otypes))
            .map(|(column, dtype)| {
                let flat = collect(column, dtype)?;
                if size == 0 {
                    // NumPy's iterator does not compute strides here.
                    let strides = std::iter::repeat_n(0, shape.len()).collect();
                    return flat.view_layout(0, shape[..].into(), strides);
                }
                let ordered: Vec<isize> = ordered.iter().map(|&n| n as isize).collect();
                let out = flat.reshape(ordered)?.transpose(back.clone())?;
                // These strides differ for axes of length 1 only.
                let strides = if out.dtype().num() == TypeNum::Object {
                    let Some(strides) = &contiguous else { return Ok(out) };
                    strides.clone()
                } else {
                    // NumPy copies the objects.
                    copied_strides(&out, out.itemsize())
                };
                out.view_layout(0, out.shape().into(), strides.into())
            })
            .collect()
    }

    /// `_vectorize_call_with_signature`
    fn call_with_signature(
        &self,
        function: &dyn Fn(&[Operand]) -> Result<Returned>,
        args: &[Operand],
        signature: &Signature,
    ) -> Result<Vec<NdArray>> {
        let expected = signature.inputs.len();
        if args.len() != expected {
            bail!(
                Type,
                "wrong number of positional arguments: expected {expected}, got {}",
                args.len()
            );
        }
        let args: Vec<NdArray> = args.iter().map(Operand::to_array).collect::<Result<_>>()?;
        let mut sizes = DimSizes::default();
        let mut loops = Vec::with_capacity(args.len());
        for (arg, dims) in args.iter().zip(&signature.inputs) {
            sizes.update(arg.shape(), dims)?;
            loops.push(&arg.shape()[..arg.ndim() - dims.len()]);
        }
        let shape = broadcast_shapes(&loops)?;
        let args: Vec<NdArray> = (args.iter().zip(&signature.inputs))
            .map(|(a, dims)| a.broadcast_to(sizes.shape(&shape, dims)))
            .collect::<Result<_>>()?;

        let nout = signature.outputs.len();
        let mut outputs: Option<Vec<NdArray>> = None;
        for position in ndindex(&shape[..]) {
            let index: Vec<Index> = position.iter().map(|&i| Index::Int(i as isize)).collect();
            let parts: Vec<Operand> =
                args.iter().map(|a| a.index(&index).map(Operand::from)).collect::<Result<_>>()?;
            let results = function(&parts)?.split();
            if results.len() != nout {
                return Err(wrong_count(nout, results.len()));
            }
            let values: Vec<Nested> = results.into_iter().map(Returned::into_nested).collect();
            let results: Vec<NdArray> =
                values.iter().map(|v| asarray(v.clone())).collect::<Result<_>>()?;
            if outputs.is_none() {
                for (result, dims) in results.iter().zip(&signature.outputs) {
                    sizes.update(result.shape(), dims)?;
                }
                outputs =
                    Some(self.create_outputs(&shape, &sizes, &signature.outputs, &results)?);
            }
            let of_objects = |a: &NdArray| a.dtype().num() == TypeNum::Object;
            for (i, output) in outputs.iter().flatten().enumerate() {
                let value = match &values[i] {
                    _ if !of_objects(output) || !signature.outputs[i].is_empty() => {
                        Nested::Array(results[i].clone())
                    }
                    // An element of an array of objects is what the function returned, and
                    // arrays without axes stand for NumPy scalars.
                    Nested::Array(a) if a.ndim() == 0 => Nested::Scalars(a.clone()),
                    value => value.clone(),
                };
                output.set_index(&index, value)?;
            }
        }
        if let Some(outputs) = outputs {
            return Ok(outputs);
        }
        if self.otypes.is_none() {
            bail!(Value, "cannot call `vectorize` on size 0 inputs unless `otypes` is set");
        }
        if signature.outputs.iter().flatten().any(|dim| !sizes.contains(dim)) {
            bail!(
                Value,
                "cannot call `vectorize` with a signature including new output dimensions on size \
                 0 inputs"
            );
        }
        self.create_outputs(&shape, &sizes, &signature.outputs, &[])
    }

    /// `_create_arrays`: zeros, where NumPy has memory that is all overwritten.
    fn create_outputs(
        &self,
        shape: &[usize],
        sizes: &DimSizes,
        dims: &[CoreDims],
        results: &[NdArray],
    ) -> Result<Vec<NdArray>> {
        // Like `zip`, which ends with the shortest list.
        let count = self.otypes.as_ref().map_or(dims.len(), |o| o.len().min(dims.len()));
        (0..count)
            .map(|i| {
                let shape = sizes.shape(shape, &dims[i]);
                let dtype = self.otypes.as_ref().map(|o| o[i].clone());
                match (results.get(i), dtype) {
                    (Some(like), dtype) => {
                        let opts = LikeOpts { dtype, shape: Some(shape), ..Default::default() };
                        empty_like_with(like, &opts)
                    }
                    (None, Some(dtype)) => empty(shape, dtype),
                    (None, None) => unreachable!("there are results or dtypes"),
                }
            })
            .collect()
    }
}

fn wrong_count(expected: usize, got: usize) -> rustynumpy_core::Error {
    err!(Value, "wrong number of outputs from pyfunc: expected {expected}, got {got}")
}

/// `_get_vectorize_dtype`
fn without_length(dtype: &DType) -> Result<DType> {
    match dtype.char() {
        c @ ('S' | 'U') => DType::from_text(&c.to_string(), false),
        _ => Ok(dtype.clone()),
    }
}

/// The shape for all arguments, with the error message of ufuncs.
fn ufunc_shape(args: &[NdArray]) -> Result<Vec<usize>> {
    let shapes: Vec<&[usize]> = args.iter().map(|a| a.shape()).collect();
    broadcast_shapes(&shapes).map(|s| s.to_vec()).map_err(|_| {
        let texts: String = shapes
            .iter()
            .map(|s| match s {
                [n] => format!("({n},) "),
                s => format!("({}) ", s.iter().map(usize::to_string).collect::<Vec<_>>().join(",")),
            })
            .collect();
        err!(Value, "operands could not be broadcast together with shapes {texts}")
    })
}

/// The strides of a copy with elements of `itemsize` bytes in the order "K", as
/// `PyArray_NewLikeArray` determines them.
fn copied_strides(a: &NdArray, itemsize: usize) -> Vec<isize> {
    let mut axes: Vec<usize> = (0..a.ndim()).collect();
    if a.is_c_contiguous() {
        // That is their order already.
    } else if a.is_f_contiguous() {
        axes.reverse();
    } else {
        axes.sort_by_key(|&ax| std::cmp::Reverse(a.strides()[ax].unsigned_abs()));
    }
    new_strides(a.shape(), axes.into_iter().rev(), itemsize)
}

/// The strides of a new array whose axes are given from the fastest to the slowest one.
fn new_strides(shape: &[usize], axes: impl Iterator<Item = usize>, itemsize: usize) -> Vec<isize> {
    let mut strides = vec![0; shape.len()];
    let mut step = itemsize as isize;
    for ax in axes {
        strides[ax] = step;
        step *= shape[ax].max(1) as isize;
    }
    strides
}

/// The strides of an array of objects that was made from the argument, in elements unless it
/// has objects already.
fn object_strides(a: &NdArray) -> (Vec<isize>, usize) {
    match a.dtype().num() {
        TypeNum::Object => (a.strides().to_vec(), a.itemsize()),
        _ => (copied_strides(a, 1), 1),
    }
}

/// The strides of the only result, if all arrays of objects are contiguous in the same order. The
/// ufunc has no iterator then (`try_trivial_single_output_loop`).
fn contiguous_strides(args: &[NdArray], shape: &[usize]) -> Option<Vec<isize>> {
    let mut common = None;
    for a in args.iter().filter(|a| a.ndim() > 0) {
        if a.shape() != shape {
            return None;
        }
        if a.ndim() == 1 {
            continue;
        }
        let (own, step) = object_strides(a);
        let fits = |expected: Vec<isize>| {
            own.iter().zip(expected).zip(shape).all(|((&s, e), &n)| n == 1 || s == e)
        };
        let in_c = fits(new_strides(shape, (0..shape.len()).rev(), step));
        let in_f = fits(new_strides(shape, 0..shape.len(), step));
        if !(in_c || in_f) || common.is_some_and(|c| c != (in_c, in_f)) {
            return None;
        }
        common = Some((in_c, in_f));
    }
    const OBJECT: usize = size_of::<usize>();
    Some(match common {
        Some((false, _)) => new_strides(shape, 0..shape.len(), OBJECT),
        _ => new_strides(shape, (0..shape.len()).rev(), OBJECT),
    })
}

/// The order of the axes in which NumPy's ufunc walks through arrays of objects that were made
/// from the arguments.
fn object_order(args: &[NdArray], shape: &[usize]) -> Vec<usize> {
    let strides: Vec<Vec<isize>> = (args.iter())
        .map(|a| {
            let (own, _) = object_strides(a);
            let mut all = vec![0; shape.len() - a.ndim()];
            all.extend(own.iter().zip(a.shape()).map(|(&s, &n)| if n == 1 { 0 } else { s }));
            all
        })
        .collect();
    let strides: Vec<&[isize]> = strides.iter().map(|s| &s[..]).collect();
    best_axis_order(shape, &strides).to_vec()
}

fn inverse(order: &[usize]) -> Vec<isize> {
    let mut back = vec![0; order.len()];
    for (i, &ax) in order.iter().enumerate() {
        back[ax] = i as isize;
    }
    back
}

/// `a.flat[0]`: a NumPy scalar, or the object itself.
fn first_element(a: &NdArray) -> Result<Operand> {
    match a.dtype().num() {
        TypeNum::Object | TypeNum::VString => python_value(a, &vec![0; a.ndim()]),
        _ => a.item_at(&[0]).map(Operand::from),
    }
}

/// The element at a position as Python has it (`a.item()`). The array must be native.
fn python_value(a: &NdArray, position: &[usize]) -> Result<Operand> {
    let offset: isize = position.iter().zip(a.strides()).map(|(&i, &s)| i as isize * s).sum();
    // SAFETY: the callers' positions are inside of the array.
    let number =
        unsafe { Scalar::read_number(a.dtype().num(), a.data_ptr().offset(offset) as *const u8) };
    Ok(match number {
        Some(Scalar::I8(v)) => (v as i64).into(),
        Some(Scalar::U8(v)) => (v as i64).into(),
        Some(Scalar::I16(v)) => (v as i64).into(),
        Some(Scalar::U16(v)) => (v as i64).into(),
        Some(Scalar::I32(v)) => (v as i64).into(),
        Some(Scalar::U32(v)) => (v as i64).into(),
        Some(Scalar::I64(v) | Scalar::LongLong(v)) => v.into(),
        Some(Scalar::U64(v) | Scalar::ULongLong(v)) => PyInt::from(v).into(),
        Some(Scalar::F16(v)) => v.to_f64().into(),
        Some(Scalar::F32(v)) => (v as f64).into(),
        Some(Scalar::F64(v)) => v.into(),
        Some(Scalar::C64(v)) => c128::new(v.re as f64, v.im as f64).into(),
        Some(Scalar::C128(v)) => v.into(),
        // `bool` and `longdouble`.
        Some(v) => v.into(),
        None => {
            let index: Vec<Index> = position.iter().map(|&i| Index::Int(i as isize)).collect();
            // A copy, because the function may keep the value and the argument may change.
            return python_object(a.index(&index)?.copy()?);
        }
    })
}

/// What is not a number as Python has it. Elements with fields stay arrays instead of tuples.
fn python_object(one: NdArray) -> Result<Operand> {
    let time = |base: DateTimeUnit| DateTimeMeta::new(base, 1);
    Ok(match one.to_scalar()? {
        Scalar::Object(object) => match &runtime().type_name(&object)[..] {
            "str" => asarray(&runtime().str(&object)?[..])?.into(),
            "bytes" => {
                let text = one.astype(DType::from_text("S", false)?)?.to_scalar()?;
                NdArray::from_scalar(&text).into()
            }
            _ => return python_number(one),
        },
        // Without the null characters at the end.
        v @ (Scalar::Str(_) | Scalar::Bytes(_)) => NdArray::from_scalar(&v).into(),
        Scalar::VString(Some(text)) => asarray(&text[..])?.into(),
        Scalar::VString(None) => {
            // SAFETY: the only element of an array.
            let missing = unsafe { runtime().load(one.dtype(), one.data_ptr())? };
            return python_number(NdArray::from_scalar(&Scalar::Object(missing)));
        }
        // `datetime.date` and `datetime.datetime`
        Scalar::DateTime(v, meta) => {
            let of = |meta, v| NdArray::from_scalar(&Scalar::DateTime(v, meta)).into();
            match datetime_item(v, meta)? {
                DateTimeItem::None => none(),
                DateTimeItem::Int(v) => v.into(),
                DateTimeItem::Date(date) => {
                    let meta = time(DateTimeUnit::D);
                    of(meta, date.to_value(meta)?)
                }
                DateTimeItem::DateTime(time_of_day) => {
                    let meta = time(DateTimeUnit::Us);
                    of(meta, time_of_day.to_value(meta)?)
                }
            }
        }
        // `datetime.timedelta`
        Scalar::TimeDelta(v, meta) => match timedelta_item(v, meta)? {
            TimeDeltaItem::None => none(),
            TimeDeltaItem::Int(v) => v.into(),
            TimeDeltaItem::Delta(_) => {
                let us = time(DateTimeUnit::Us);
                let v = cast_timedelta_to_timedelta(meta, us, v)?;
                NdArray::from_scalar(&Scalar::TimeDelta(v, us)).into()
            }
        },
        _ => one.into(),
    })
}

/// Python's `None`
fn none() -> Operand {
    NdArray::from_scalar(&Scalar::Object(ObjectRef::NONE)).into()
}

/// The array of numbers that need no conversion, or `None` if there are others.
fn collect_numbers(results: &[Returned], dtype: &DType) -> Result<Option<NdArray>> {
    let num = dtype.num();
    if !(num.is_number() || num.is_bool()) || !dtype.is_native() {
        return Ok(None);
    }
    let out = NdArray::zeros(results.len(), dtype)?;
    let size = out.itemsize();
    for (i, result) in results.iter().enumerate() {
        // SAFETY (here and below): `i` is less than the length of `out`.
        let place = unsafe { out.data_ptr().add(i * size) };
        match result {
            // SAFETY: an element of this type.
            Returned::Number(WeakScalar::Float(v)) if num == TypeNum::Double => unsafe {
                f64::write(place, *v)
            },
            Returned::Number(WeakScalar::Complex(v)) if num == TypeNum::CDouble => unsafe {
                c128::write(place, *v)
            },
            Returned::Number(WeakScalar::Int(v)) if num == TypeNum::Long => match v.as_i64() {
                // SAFETY: an element of this type.
                Some(v) => unsafe { i64::write(place, v) },
                None => return Ok(None),
            },
            Returned::Other(Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a))
                if a.ndim() == 0 && a.dtype().num() == num && a.dtype().is_native() =>
            {
                // SAFETY: both are elements of the same native number type, in different
                // blocks.
                unsafe { place.copy_from(a.data_ptr(), size) };
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(out))
}

/// One array of all results for an output.
fn collect(results: Vec<Returned>, dtype: &DType) -> Result<NdArray> {
    if let Some(out) = collect_numbers(&results, dtype)? {
        return Ok(out);
    }
    let single = |result: Nested| -> Result<Nested> {
        Ok(match result {
            // Text has the types of Python here.
            Nested::Array(a) if a.ndim() == 0 => match a.dtype().kind() {
                'S' | 'U' | 'b' => Nested::Values(a),
                kind @ ('M' | 'm') if kind != dtype.kind() => match PythonTime::read(&a)? {
                    // An object of the module `datetime`, not a NumPy scalar.
                    Some(_) if dtype.kind() == 'O' => Nested::Scalars(a.astype(DType::OBJECT)?),
                    Some(time) => time.convert(dtype)?,
                    None => Nested::Scalars(a),
                },
                _ => Nested::Scalars(a),
            },
            Nested::Scalars(ref a) | Nested::Values(ref a) if a.ndim() > 0 => {
                sequence_element("list", a.shape()[0], result, dtype)?
            }
            Nested::Array(ref a) => sequence_element("numpy.ndarray", a.size(), result, dtype)?,
            Nested::Tuple(_) if dtype.has_fields() => result,
            Nested::List(ref v) => sequence_element("list", v.len(), result, dtype)?,
            Nested::Tuple(ref v) => sequence_element("tuple", v.len(), result, dtype)?,
            number => number,
        })
    };
    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
    let mut values = Vec::with_capacity(results.len());
    for result in results {
        match single(result.into_nested()) {
            Ok(value) => values.push(value),
            Err(e) => {
                // An error of an earlier element comes first.
                array_with(Nested::List(values), &opts)?;
                return Err(e);
            }
        }
    }
    let is_empty = values.is_empty();
    let out = array_with(Nested::List(values), &opts)?;
    if matches!(dtype.char(), 'S' | 'U') && dtype.itemsize() == 0 && !is_empty {
        // NumPy gives them the size of the objects if all are empty.
        if out.tobytes(Order::C)?.iter().all(|&byte| byte == 0) {
            let width = if dtype.char() == 'S' { "S8" } else { "U2" };
            return out.astype(DType::from_text(width, false)?);
        }
    }
    Ok(out)
}

/// An object of the module `datetime`: its type, whether it counts as true, and its text.
struct PythonTime {
    kind: &'static str,
    is_true: bool,
    text: String,
}

impl PythonTime {
    /// Other times stay NumPy's scalars, or numbers.
    fn read(a: &NdArray) -> Result<Option<PythonTime>> {
        let microseconds = |us: i32| if us == 0 { String::new() } else { format!(".{us:06}") };
        Ok(match a.to_scalar()? {
            Scalar::DateTime(v, meta) => match datetime_item(v, meta)? {
                DateTimeItem::Date(t) => Some(PythonTime {
                    kind: "datetime.date",
                    is_true: true,
                    text: format!("{:04}-{:02}-{:02}", t.year, t.month, t.day),
                }),
                DateTimeItem::DateTime(t) => Some(PythonTime {
                    kind: "datetime.datetime",
                    is_true: true,
                    text: format!(
                        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}{}",
                        t.year,
                        t.month,
                        t.day,
                        t.hour,
                        t.min,
                        t.sec,
                        microseconds(t.us)
                    ),
                }),
                _ => None,
            },
            Scalar::TimeDelta(v, meta) => match timedelta_item(v, meta)? {
                TimeDeltaItem::Delta(t) => {
                    let days = match t.day {
                        0 => String::new(),
                        n => format!("{n} day{}, ", if n.abs() == 1 { "" } else { "s" }),
                    };
                    let (minutes, seconds) = (t.sec / 60, t.sec % 60);
                    let (hours, minutes) = (minutes / 60, minutes % 60);
                    let rest = microseconds(t.us);
                    Some(PythonTime {
                        kind: "datetime.timedelta",
                        is_true: v != 0,
                        text: format!("{days}{hours}:{minutes:02}:{seconds:02}{rest}"),
                    })
                }
                _ => None,
            },
            _ => None,
        })
    }

    /// As an element of an array that is not one of times or objects.
    fn convert(self, dtype: &DType) -> Result<Nested> {
        let kind = self.kind;
        Ok(match dtype.kind() {
            'b' => self.is_true.into_nested(),
            'S'..='U' => self.text.into_nested(),
            'c' => bail!(Type, "must be real number, not {kind}"),
            'M' => bail!(Value, "Could not convert object to NumPy datetime"),
            'm' => bail!(Value, "Could not convert object to NumPy timedelta"),
            'V' => bail!(Type, "A bytes-like object is required, not '{kind}'"),
            'f' => bail!(Type, "float() argument must be a string or a real number, not '{kind}'"),
            _ => bail!(
                Type,
                "int() argument must be a string, a bytes-like object or a real number, not \
                 '{kind}'"
            ),
        })
    }
}

/// A sequence of `len` elements as one element of an array: an object, a truth value or an
/// error, depending on the dtype.
fn sequence_element(kind: &str, len: usize, value: Nested, dtype: &DType) -> Result<Nested> {
    let is_array = kind == "numpy.ndarray";
    let num = dtype.num();
    match num {
        TypeNum::Object => {
            let one = NdArray::from_scalar(&Scalar::Object(sequence_object(value)?));
            return Ok(Nested::Scalars(one));
        }
        TypeNum::VString => {
            let text = match value {
                Nested::Array(a) => format!("{a}"),
                value => runtime().str(&sequence_object(value)?)?,
            };
            return Ok(text.into_nested());
        }
        TypeNum::Bool if !is_array => return Ok((len > 0).into_nested()),
        TypeNum::Bool if len == 1 => {
            let a = asarray(value)?;
            return Ok(truth_value(&a.reshape(())?)?.into_nested());
        }
        _ => {}
    }
    const ONLY_SCALARS: &str = "only 0-dimensional arrays can be converted to Python scalars";
    Err(match dtype.char() {
        _ if num.is_integer() && !is_array => err!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not '{kind}'"
        ),
        'F' | 'D' | 'G' | 'g' if is_array => err!(Type, "{ONLY_SCALARS}"),
        'F' | 'D' | 'G' => err!(Type, "must be real number, not {kind}"),
        'g' => err!(Type, "float() argument must be a string or a real number, not '{kind}'"),
        'S' | 'U' => err!(Value, "setting an array element with a sequence"),
        'M' => err!(Value, "Could not convert object to NumPy datetime"),
        'm' => err!(Value, "Could not convert object to NumPy timedelta"),
        'V' => err!(Type, "A bytes-like object is required, not '{kind}'"),
        _ => err!(Value, "setting an array element with a sequence."),
    })
}

/// A list, a tuple or an array as an object.
fn sequence_object(value: Nested) -> Result<ObjectRef> {
    let is_tuple = matches!(value, Nested::Tuple(_));
    let one = match value {
        Nested::List(items) | Nested::Tuple(items) => {
            let items = items.into_iter().map(sequence_object).collect::<Result<_>>()?;
            return runtime().sequence(items, is_tuple);
        }
        Nested::Scalars(ref a) | Nested::Values(ref a) if a.ndim() > 0 => {
            let item = |i| sequence_object(Nested::Values(a.i(i)?));
            let items = (0..a.shape()[0]).map(item).collect::<Result<_>>()?;
            return runtime().sequence(items, false);
        }
        Nested::Array(ref a) if a.ndim() > 0 => {
            let place = empty((), DType::OBJECT)?;
            place.set_index(&[], value)?;
            place
        }
        one => {
            let opts = ArrayOpts { dtype: Some(DType::OBJECT), ..Default::default() };
            array_with(one, &opts)?
        }
    };
    match one.to_scalar()? {
        Scalar::Object(object) => Ok(object),
        other => bail!(Type, "no object for {other:?}"),
    }
}
