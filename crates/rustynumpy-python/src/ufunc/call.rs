//! Calling ufuncs and their methods (`ufunc_object.c`).

use super::{PyUfunc, UfuncMethods, overrides};
use crate::array::ctors::{Requirements, Wanted, from_any};
use crate::array::object::writing_to;
use crate::array::wrap::{self, Context, Wrap};
use crate::capi::{Aux, ExternalLoop, MethodContext, OwnedAux, StridedLoop, native_loop};
use crate::casting::weak_class;
use crate::descr::construct::from_object;
use crate::descr::{AbstractClass, class_object, class_of_object};
use crate::index::mapping;
use crate::prelude::*;
use crate::scalar::{api::from_memory, builtin_typenum, value_ptr};
use crate::support::convert::{
    bool_arg, c_int_arg, casting_arg, not_no_value, order_arg, python_int_arg, vec_for,
};
use crate::support::{
    Recursion, deprecated, detach_unless, foreign, py_type_name, to_pyerr, warn_with,
};
use pyo3::exceptions::*;
use pyo3::types::{PyComplex, PyFloat, PyInt};
use rustynumpy_core::dims::normalize_axis;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::index::IndexBuilder;
use rustynumpy_core::math::c128;
use rustynumpy_core::object::ObjPtr;
use rustynumpy_core::raw::View;
use rustynumpy_core::ufunc::accumulate::{AccumulateArgs, prepare_accumulate, prepare_reduceat};
use rustynumpy_core::ufunc::at::{self, prepare_at};
use rustynumpy_core::ufunc::exec::{
    AxesList, CallArgs, CoreAxes, Input, call_number as call_unary, prepare,
};
use rustynumpy_core::ufunc::plain::{PlainCall, PlainInput, call_plain};
use rustynumpy_core::ufunc::reduce::{Initial, ReduceArgs, prepare_reduce};
use rustynumpy_core::ufunc::reduction::{ReduceAxes, Reduction};
use rustynumpy_core::ufunc::resolve::{OperandSpec, Resolved, resolve_dtypes as resolve};
use rustynumpy_core::ufunc::{Literal, Loop, LoopFlags, LoopRequest, Ufunc, registry};
use std::cell::UnsafeCell;
use std::ffi::c_int;
use std::ptr::null_mut;

/// The classes that `dtype=` or `signature=` demand of the operands.
type Classes = SmallVec<[Option<DTypeClass>; 4]>;

/// Reads a Python scalar that adapts to the other operands.
pub fn literal_of(obj: &Obj<'_>) -> PyResult<Option<Literal>> {
    let literal = match weak_class(obj) {
        None => return Ok(None),
        Some(DTypeClass::PyInt) => {
            let mut overflow = 0;
            // SAFETY: a live integer.
            let value = unsafe { ffi::PyLong_AsLongLongAndOverflow(obj.as_ptr(), &mut overflow) };
            if overflow == 0 {
                Literal::int(value.into())
            } else if let Ok(value) = obj.extract::<i128>() {
                Literal::int(value)
            } else {
                // SAFETY: the caller holds on to the object.
                return Ok(Some(unsafe {
                    Literal::huge_int(overflow < 0, object_ptr(obj))
                }));
            }
        }
        Some(DTypeClass::PyFloat) => Literal::float(obj.cast::<PyFloat>()?.value()),
        Some(_) => {
            let value = obj.cast::<PyComplex>()?;
            Literal::complex(c128::new(value.real(), value.imag()))
        }
    };
    // SAFETY: the caller holds on to the object.
    Ok(Some(unsafe { literal.with_object(object_ptr(obj)) }))
}

fn object_ptr(obj: &Obj<'_>) -> ObjPtr {
    obj.as_ptr().cast()
}

/// Converts an operand that is not an array yet.
fn operand<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    match obj.cast::<PyArray>() {
        Ok(array) => Ok(array.clone()),
        Err(_) => Ok(from_any(obj, &Wanted::ANYTHING, 0, 0, Requirements::NONE)?.0),
    }
}

/// Checks one entry of the `out` argument (`_set_out_array`).
fn output<'py>(obj: &Obj<'py>) -> PyResult<Option<Arr<'py>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(array) = obj.cast::<PyArray>() {
        array.require_writeable("output array")?;
        return Ok(Some(array.clone()));
    }
    Err(PyTypeError::new_err(match obj.is(obj.py().Ellipsis()) {
        true => "must use `...` as `out=...` and not per-operand/in a tuple",
        false => "return arrays must be of ArrayType",
    }))
}

/// Turns the `out` keyword into a tuple with one entry per output, `None` if there
/// is no array in it (`_set_full_args_out`).
fn outputs_tuple<'py>(nout: usize, out: &Obj<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    if let Ok(tuple) = out.cast_exact::<PyTuple>() {
        if tuple.len() != nout {
            return Err(PyValueError::new_err(
                "The 'out' tuple must have exactly one entry per ufunc output",
            ));
        }
        return Ok(tuple
            .iter()
            .any(|entry| !entry.is_none())
            .then(|| tuple.clone()));
    }
    match nout {
        1 if out.is_none() => Ok(None),
        1 => PyTuple::new(out.py(), [out]).map(Some),
        0 => Err(PyTypeError::new_err(
            "'out' must be an array or a tuple with a single array",
        )),
        _ => Err(PyTypeError::new_err("'out' must be a tuple of arrays")),
    }
}

/// The boolean mask of the `where` argument, `None` if it is `True`.
fn mask_arg<'py>(obj: Option<&Obj<'py>>) -> PyResult<Option<Arr<'py>>> {
    match obj {
        None => Ok(None),
        Some(obj) if obj.is(&*PyBool::new(obj.py(), true)) => Ok(None),
        Some(obj) => {
            let wanted = Wanted::from(DType::builtin_ref(TypeNum::Bool));
            from_any(obj, &wanted, 0, 0, Requirements::NONE).map(|(mask, _)| Some(mask))
        }
    }
}

fn strict_bool(obj: Option<&Obj<'_>>, message: &'static str) -> PyResult<Option<bool>> {
    obj.map(|obj| match obj.cast::<PyBool>() {
        Ok(value) => Ok(value.is_true()),
        Err(_) => Err(PyTypeError::new_err(message)),
    })
    .transpose()
}

/// What `dtype=` or `signature=` demand of an operand.
#[derive(Clone, Copy)]
enum Demand {
    Class(DTypeClass),
    Abstract(AbstractClass),
}

/// What `dtype=` or `signature=` demand of all operands.
#[derive(Default)]
struct Signature {
    classes: Classes,
    /// Abstract classes and the operands they are for, which are outputs. No loop has them.
    abstract_classes: SmallVec<[(usize, AbstractClass); 1]>,
}

impl Signature {
    fn push(&mut self, demand: Option<Demand>) {
        self.classes.push(match demand {
            Some(Demand::Class(class)) => Some(class),
            Some(Demand::Abstract(class)) => {
                self.abstract_classes.push((self.classes.len(), class));
                None
            }
            None => None,
        });
    }

    /// Fails if an output has to be of an abstract class. For the message, `input` has to tell
    /// the class of an input.
    fn check(&self, slf: &Bound<'_, PyUfunc>, input: impl Fn(usize) -> DTypeClass) -> PyResult<()> {
        if self.abstract_classes.is_empty() {
            return Ok(());
        }
        let py = slf.py();
        let operands = self.classes.iter().enumerate().map(|(i, class)| {
            let own = self.abstract_classes.iter().find(|(at, _)| *at == i);
            match (own, class) {
                (Some((_, class)), _) => class.object(py).into_any(),
                (None, Some(class)) => class_object(py, *class).into_any(),
                (None, None) if i < slf.ufunc().nin => class_object(py, input(i)).into_any(),
                (None, None) => py.None().into_bound(py),
            }
        });
        let operands = PyTuple::new(py, operands.collect::<Vec<_>>())?;
        let error = imported!(py, "._core._exceptions", "_UFuncNoLoopError")?;
        Err(PyErr::from_value(error.call1((slf, operands))?))
    }
}

/// The class that a dtype given to a ufunc stands for (`_get_dtype`).
fn class_arg(obj: &Obj<'_>) -> PyResult<Demand> {
    if let Some(class) = AbstractClass::from_object(obj) {
        return Ok(Demand::Abstract(class));
    }
    if let Some(class) = class_of_object(obj) {
        return Ok(Demand::Class(class));
    }
    let descr = from_object(obj, false)?;
    let dtype = descr.dtype();
    let num = dtype.num();
    if !num.is_legacy() {
        return Err(PyTypeError::new_err(
            "Cannot pass a new user DType instance to the `dtype` or `signature` arguments of ufuncs. Pass the DType \
             class instead.",
        ));
    }
    if !DType::builtin_ref(num).equiv(dtype) {
        return Err(PyTypeError::new_err(
            "The `dtype` and `signature` arguments to ufuncs only select the general DType and not details such as \
             the byte order or time unit. You can avoid this error by using the scalar types `np.float64` or the \
             dtype string notation.",
        ));
    }
    Ok(Demand::Class(DTypeClass::Num(num)))
}

/// The classes that are fixed by `dtype=` or `signature=` (`_get_fixed_signature`).
/// Empty if there are none.
fn fixed_signature(
    ufunc: &Ufunc,
    dtype: Option<&Obj<'_>>,
    signature: Option<&Obj<'_>>,
) -> PyResult<Signature> {
    let (nin, nout, nargs) = (ufunc.nin, ufunc.nout, ufunc.nargs());
    let one_too_few = "Use `dtype` or  fill the tuple with more than one 'None'.";
    if let Some(dtype) = dtype {
        if dtype.is_none() {
            return Ok(Signature::default());
        }
        if nout == 0 {
            return Err(PyTypeError::new_err(
                "Cannot provide `dtype` when a ufunc has no outputs",
            ));
        }
        let demand = class_arg(dtype)?;
        let mut fixed = Signature::default();
        (0..nargs).for_each(|i| fixed.push((i >= nin).then_some(demand)));
        return Ok(fixed);
    }
    let Some(signature) = signature else {
        return Ok(Signature::default());
    };
    if let Ok(tuple) = signature.cast::<PyTuple>() {
        if tuple.len() == 1 && nargs != 1 {
            return Err(PyTypeError::new_err(match tuple.get_item(0)?.is_none() {
                true => "a single item type tuple cannot contain None.",
                false => one_too_few,
            }));
        }
        if tuple.len() != nargs {
            return Err(PyValueError::new_err(format!(
                "a type-tuple must be specified of length {nargs} for ufunc '{}'",
                ufunc.name
            )));
        }
        let mut fixed = Signature::default();
        for (i, item) in tuple.iter().enumerate() {
            let demand = if item.is_none() {
                None
            } else {
                Some(class_arg(&item)?)
            };
            let is_fine = matches!(demand, None | Some(Demand::Class(DTypeClass::Num(_))));
            if i < nin && !is_fine {
                return Err(PyTypeError::new_err(
                    "Input DTypes to the signature must not be abstract.  The behaviour may be defined in the future.",
                ));
            }
            fixed.push(demand);
        }
        return Ok(fixed);
    }
    let text = if let Ok(bytes) = signature.cast::<PyBytes>() {
        std::str::from_utf8(bytes.as_bytes())
            .map_err(|err| {
                PyUnicodeDecodeError::new_err_from_utf8(bytes.py(), bytes.as_bytes(), err)
            })?
            .to_owned()
    } else if let Ok(text) = signature.cast::<PyString>() {
        text.to_str()?.to_owned()
    } else {
        return Err(PyTypeError::new_err(
            "the signature object to ufunc must be a string or a tuple.",
        ));
    };
    let bytes = text.as_bytes();
    let codes = match bytes {
        [_] if nargs != 1 => return Err(PyTypeError::new_err(one_too_few)),
        [_] => bytes.to_vec(),
        _ if bytes.len() == nargs + 2 && bytes[nin..].starts_with(b"->") => {
            [&bytes[..nin], &bytes[nin + 2..]].concat()
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "a type-string for {}, {nin} typecode(s) before and {nout} after the -> sign",
                ufunc.name
            )));
        }
    };
    let class = |&code: &u8| match TypeNum::from_char(code) {
        Some(num) => Ok(Some(DTypeClass::Num(num))),
        None => Err(PyValueError::new_err("Invalid data-type for array")),
    };
    Ok(Signature {
        classes: codes.iter().map(class).collect::<PyResult<_>>()?,
        ..Signature::default()
    })
}

/// `signature` or `sig`, and whether they conflict with each other or `dtype`
/// (`_check_and_copy_sig_to_signature`).
fn signature_arg<'a, 'py>(
    sig: Option<&'a Obj<'py>>,
    signature: Option<&'a Obj<'py>>,
    dtype: Option<&Obj<'py>>,
) -> PyResult<Option<&'a Obj<'py>>> {
    if sig.is_some() && signature.is_some() {
        return Err(PyTypeError::new_err(
            "cannot specify both 'sig' and 'signature'",
        ));
    }
    let signature = signature.or(sig);
    if signature.is_some() && dtype.is_some() {
        return Err(PyTypeError::new_err(
            "cannot specify both 'signature' and 'dtype'",
        ));
    }
    Ok(signature)
}

/// The `axes` argument of generalised ufuncs, which is only looked at once the
/// operands are known to fit.
struct AxesArg<'a, 'py>(&'a Obj<'py>);

impl AxesArg<'_, '_> {
    fn entry(&self, operand: usize) -> Option<Obj<'_>> {
        self.0.cast::<PyList>().ok()?.get_item(operand).ok()
    }
}

impl AxesList for AxesArg<'_, '_> {
    fn len(&self) -> rustynumpy_core::Result<usize> {
        match self.0.cast::<PyList>() {
            Ok(list) => Ok(list.len()),
            Err(_) => Err(rustynumpy_core::Error::type_("axes should be a list.")),
        }
    }

    fn tuple_len(&self, operand: usize) -> Option<usize> {
        Some(self.entry(operand)?.cast::<PyTuple>().ok()?.len())
    }

    fn axis(&self, operand: usize, index: usize) -> rustynumpy_core::Result<i32> {
        let run = || {
            let entry = self.0.cast::<PyList>()?.get_item(operand)?;
            match entry.cast::<PyTuple>() {
                Ok(tuple) => c_int_arg(&tuple.get_item(index)?),
                Err(_) => c_int_arg(&entry),
            }
        };
        run().map_err(foreign)
    }
}

/// The arrays behind the operands. An object that is passed more than once has a
/// single entry, by which the engine can tell that it is the same array.
struct Views {
    raw: SmallVec<[RawArray; 4]>,
    objects: SmallVec<[*mut ffi::PyObject; 4]>,
}

impl Views {
    fn new() -> Views {
        Views {
            raw: SmallVec::new(),
            objects: SmallVec::new(),
        }
    }

    fn add(&mut self, array: &Arr<'_>) -> usize {
        let raw = array.raw().detached();
        match self.objects.iter().position(|&seen| seen == array.as_ptr()) {
            Some(index) => {
                // The flags change if there was a warning about writing to the array.
                self.raw[index] = raw;
                index
            }
            None => {
                self.raw.push(raw);
                self.objects.push(array.as_ptr());
                self.raw.len() - 1
            }
        }
    }
}

/// Calls a unary ufunc for a Python number or an array scalar without making arrays
/// (`try_trivial_scalar_call`). `None` if the general way has to be taken.
fn call_number<'py>(slf: &Bound<'py, PyUfunc>, obj: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    let (truth, integer, float, complex): (bool, i64, f64, c128);
    let (num, input): (TypeNum, *const u8) = if let Ok(value) = obj.cast::<PyBool>() {
        truth = value.is_true();
        (TypeNum::Bool, (&raw const truth).cast())
    } else if let Ok(value) = obj.cast_exact::<PyFloat>() {
        float = value.value();
        (TypeNum::Double, (&raw const float).cast())
    } else if let Ok(value) = obj.cast_exact::<PyInt>() {
        match value.extract::<i64>() {
            Ok(value) => integer = value,
            Err(_) => return Ok(None),
        }
        (TypeNum::INTP, (&raw const integer).cast())
    } else if let Ok(value) = obj.cast_exact::<PyComplex>() {
        complex = c128::new(value.real(), value.imag());
        (TypeNum::CDouble, (&raw const complex).cast())
    } else {
        match builtin_typenum(obj.get_type_ptr()) {
            Some(num) if num.is_numeric() => {
                // SAFETY: a scalar of this type.
                (num, unsafe { value_ptr(obj.as_ptr(), num) })
            }
            _ => return Ok(None),
        }
    };
    // Large and aligned enough for a number of any type.
    let mut output = std::mem::MaybeUninit::<rustynumpy_core::math::CLongDouble>::zeroed();
    let output = (&raw mut output).cast::<u8>();
    // SAFETY: the input is of this type, and the output has one if the call was possible.
    unsafe {
        if !call_unary(slf.ufunc(), num, input, output).or_raise_for(slf)? {
            return Ok(None);
        }
        from_memory(output, &PyDescr::builtin(slf.py(), num), None).map(Some)
    }
}

/// Calls a ufunc for one or two small arrays that need no conversion, or for one and a Python
/// number that fits its dtype, with or without an output of this kind: the usual case, for which
/// the general way takes much longer than the calculation. `None` if that has to be taken
/// nevertheless.
fn call_small<'py>(
    slf: &Bound<'py, PyUfunc>,
    inputs: &[Obj<'py>],
    output: Option<&Obj<'py>>,
) -> PyResult<Option<Obj<'py>>> {
    /// From this size on it is worth giving up the lock.
    const MAX_SIZE: usize = 500;
    // Neither subclasses nor other classes with `__array_ufunc__`.
    let mut arrays = inputs.iter().map(|obj| obj.cast_exact::<PyArray>().ok());
    let Some(num) = arrays.find_map(|array| Some(array?.dtype().num())) else {
        return Ok(None);
    };
    let mut numbers = [0u64; 2];
    let mut operands: SmallVec<[PlainInput<'_>; 2]> = SmallVec::new();
    for (obj, number) in inputs.iter().zip(&mut numbers) {
        if let Ok(array) = obj.cast_exact::<PyArray>() {
            if array.size() > MAX_SIZE {
                return Ok(None);
            }
            operands.push(PlainInput {
                view: array.layout(),
                class: DTypeClass::Num(array.dtype().num()),
            });
            continue;
        }
        let Some((class, bits)) = number_like(obj, num) else {
            return Ok(None);
        };
        *number = bits;
        let view = View {
            data: (&raw mut *number).cast(),
            shape: &[],
            strides: &[],
            dtype: DType::builtin_ref(num),
            flags: ArrayFlags::ALIGNED,
        };
        operands.push(PlainInput { view, class });
    }
    let target = match output {
        None => None,
        Some(output) => match output.cast_exact::<PyArray>() {
            Ok(array) if is_plainly_writeable(array) => Some(array.layout()),
            _ => return Ok(None),
        },
    };
    // SAFETY: the arrays are alive, their shapes only change if Python code runs, and that
    // happens after the calculation at most. The numbers have the size of their dtype.
    let called = unsafe { call_plain(slf.ufunc(), &operands, target) };
    match called.or_raise_for(slf)? {
        PlainCall::Refused => Ok(None),
        PlainCall::Stored => Ok(output.cloned()),
        PlainCall::New(result) => {
            PyArray::from_allocated(slf.py(), result).map(|array| Some(array.into_any()))
        }
    }
}

/// Whether nothing has to be said about writing to an array.
fn is_plainly_writeable(array: &Arr<'_>) -> bool {
    let flags = array.flags();
    flags.contains(ArrayFlags::WRITEABLE) && !flags.contains(ArrayFlags::WARN_ON_WRITE)
}

/// The memory of an element of type `num` with the value of a Python number, if this does not
/// change it or only rounds a `float`.
fn number_like(obj: &Obj<'_>, num: TypeNum) -> Option<(DTypeClass, u64)> {
    let single = |value: f32| {
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&value.to_ne_bytes());
        u64::from_ne_bytes(bytes)
    };
    if let Ok(value) = obj.cast_exact::<PyFloat>() {
        let value = value.value();
        let bits = match num {
            TypeNum::Double => value.to_bits(),
            TypeNum::Float => {
                let rounded = value as f32;
                if rounded.is_infinite() && value.is_finite() {
                    return None;
                }
                single(rounded)
            }
            _ => return None,
        };
        return Some((DTypeClass::PyFloat, bits));
    }
    let value: i64 = obj.cast_exact::<PyInt>().ok()?.extract().ok()?;
    let is_exact = |digits| value.unsigned_abs() <= 1u64 << digits;
    let bits = match num {
        TypeNum::INTP => value as u64,
        TypeNum::Double if is_exact(f64::MANTISSA_DIGITS) => (value as f64).to_bits(),
        TypeNum::Float if is_exact(f32::MANTISSA_DIGITS) => single(value as f32),
        _ => return None,
    };
    Some((DTypeClass::PyInt, bits))
}

/// Runs the loops of a ufunc. If they need the interpreter, they can lead back to here, and never
/// end for an array that contains itself.
fn run_loops<T>(
    slf: &Bound<'_, PyUfunc>,
    needs_host: bool,
    size: usize,
    run: impl FnOnce() -> rustynumpy_core::Result<T>,
) -> PyResult<T> {
    let py = slf.py();
    let _guard = needs_host
        .then(|| Recursion::enter(py, c" while calling a ufunc"))
        .transpose()?;
    detach_unless(py, needs_host, size, run).or_raise_for(slf)
}

/// `ufunc(*inputs, out=None, ...)`
pub fn call<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    generic_call(slf, args, false)
}

/// `ufunc.__call__` and `ufunc.outer` (`ufunc_generic_fastcall`).
fn generic_call<'py>(
    slf: &Bound<'py, PyUfunc>,
    args: &Args<'_, 'py>,
    outer: bool,
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ufunc = slf.ufunc();
    let (nin, nout, nargs) = (ufunc.nin, ufunc.nout, ufunc.nargs());
    let given = args.positional.len();
    if given == nin && !args.has_keywords() && !outer {
        if let [obj] = args.positional
            && let Some(result) = call_number(slf, obj)?
        {
            return Ok(result);
        }
        if let Some(result) = call_small(slf, args.positional, None)? {
            return Ok(result);
        }
    }
    if given == nin
        && !outer
        && args.values.len() == 1
        && let Some(out) = args.keyword("out")
        && let Some(result) = call_small(slf, args.positional, Some(out))?
    {
        return Ok(result);
    }
    if !(nin..=nargs).contains(&given) {
        return Err(PyTypeError::new_err(format!(
            "{}() takes from {nin} to {nargs} positional arguments but {given} {} given",
            ufunc.name,
            if given == 1 { "was" } else { "were" },
        )));
    }
    let (inputs, extra) = args.positional.split_at(nin);
    let mut outputs = None;
    if !extra.is_empty() {
        if extra.iter().any(|out| out.is(py.Ellipsis())) {
            return Err(PyTypeError::new_err(
                "out=... is only allowed as a keyword argument.",
            ));
        }
        if ["maximum", "minimum"].contains(&&*ufunc.name)
            && registry::get(&ufunc.name).is_some_and(|own| std::ptr::eq(&**own, ufunc))
        {
            deprecated(
                py,
                "Passing more than 2 positional arguments to np.maximum and np.minimum is deprecated. If you meant to \
                 use the third argument as an output, use the `out` keyword argument instead. If you hoped to work \
                 with more than 2 inputs, combine them into a single array and get the extrema for the relevant axis.",
            )?;
        }
        if let [out] = extra
            && !args.has_keywords()
            && !outer
            && let Some(result) = call_small(slf, inputs, Some(out))?
        {
            return Ok(result);
        }
        if extra.iter().any(|out| !out.is_none()) {
            let none = py.None().into_bound(py);
            let padded: SmallVec<[&Obj<'py>; 4]> = extra
                .iter()
                .chain(std::iter::repeat_n(&none, nout - extra.len()))
                .collect();
            outputs = Some(PyTuple::new(py, padded)?);
        }
    }

    let (mut out, mut where_, mut axes, mut axis, mut keepdims) = (None, None, None, None, None);
    let (mut casting, mut order, mut subok, mut dtype, mut signature) =
        (None, None, None, None, None);
    let mut return_scalar = true;
    if args.has_keywords() {
        let sig;
        if ufunc.signature.is_none() {
            [out, where_, casting, order, subok, dtype, signature, sig] = args.only_keywords(
                &ufunc.name,
                [
                    "out",
                    "where",
                    "casting",
                    "order",
                    "subok",
                    "dtype",
                    "signature",
                    "sig",
                ],
            )?;
        } else {
            [
                out, axes, axis, keepdims, casting, order, subok, dtype, signature, sig,
            ] = args.only_keywords(
                &ufunc.name,
                [
                    "out",
                    "axes",
                    "axis",
                    "keepdims",
                    "casting",
                    "order",
                    "subok",
                    "dtype",
                    "signature",
                    "sig",
                ],
            )?;
            if axes.is_some() && axis.is_some() {
                return Err(PyTypeError::new_err(
                    "cannot specify both 'axis' and 'axes'",
                ));
            }
        }
        if let Some(out) = out {
            if !extra.is_empty() {
                return Err(PyTypeError::new_err(
                    "cannot specify 'out' as both a positional and keyword argument",
                ));
            }
            if out.is(py.Ellipsis()) {
                return_scalar = false;
            } else {
                outputs = outputs_tuple(nout, out)?;
            }
        }
        signature = signature_arg(sig, signature, dtype)?;
    }

    let method = if outer { "outer" } else { "__call__" };
    if let Some(result) = overrides::check(slf, method, inputs, outputs.as_ref(), where_, args)? {
        return Ok(result);
    }
    if out.is_none()
        && outputs.is_none()
        && where_.is_some_and(|mask| !mask.is(&*PyBool::new(py, true)))
    {
        warn_with(
            py.get_type::<PyUserWarning>().as_any(),
            "'where' used without 'out', expect uninitialized memory in output. If this is intentional, use out=None.",
            1,
        )?;
    }
    let reshaped;
    let mut inputs = inputs;
    if outer {
        reshaped = inputs_for_outer(ufunc, inputs)?;
        inputs = &reshaped;
    }
    let signature = fixed_signature(ufunc, dtype, signature)?;

    // Everything stays alive in these until the results are wrapped.
    let mut arrays: SmallVec<[Option<Arr<'py>>; 4]> = SmallVec::new();
    let mut views = Views::new();
    let mut operands: SmallVec<[Result<usize, Literal>; 4]> = SmallVec::new();
    for input in inputs {
        operands.push(match literal_of(input)? {
            Some(literal) => {
                arrays.push(None);
                Err(literal)
            }
            None => {
                let array = operand(input)?;
                let index = views.add(&array);
                arrays.push(Some(array));
                Ok(index)
            }
        });
    }
    let mut results: SmallVec<[Option<Arr<'py>>; 1]> = smallvec::smallvec![None; nout];
    let mut out_views: SmallVec<[Option<usize>; 1]> = smallvec::smallvec![None; nout];
    if let Some(outputs) = &outputs {
        for (i, obj) in outputs.iter().enumerate() {
            results[i] = output(&obj)?;
            out_views[i] = results[i].as_ref().map(|array| views.add(array));
        }
    }
    let mask = mask_arg(where_)?;
    let mask = mask.as_ref().map(|mask| mask.raw());
    let keepdims = strict_bool(keepdims, "'keepdims' must be a boolean")?;
    let casting = casting_arg(casting, Casting::SameKind)?;
    let order = order_arg(order, Order::Keep)?;
    let subok = strict_bool(subok, "'subok' must be a boolean")?.unwrap_or(true);

    let computed = {
        let inputs: SmallVec<[Input<'_>; 4]> = operands
            .iter()
            .map(|operand| match operand {
                Ok(index) => Input::Array(&views.raw[*index]),
                Err(literal) => Input::Literal(literal),
            })
            .collect();
        let out_views: SmallVec<[Option<&RawArray>; 1]> = out_views
            .iter()
            .map(|view| view.map(|index| &views.raw[index]))
            .collect();
        let convert_axis =
            || c_int_arg(axis.expect("only called if there is one")).map_err(foreign);
        let axes = axes.map(AxesArg);
        let finalize = |input: usize, dtype: &DType| match &arrays[input] {
            Some(array) => finalize_copy(array, dtype).map_err(foreign),
            // Python numbers are cast as well.
            None => Ok(()),
        };
        let has_subclasses = arrays.iter().flatten().any(|array| !array.is_base_class());
        let call = CallArgs {
            outputs: if outputs.is_some() { &out_views } else { &[] },
            where_: mask.as_deref(),
            signature: &signature.classes,
            casting,
            order,
            buffer_size: super::extobj::buffer_size(py)?,
            axes: match (&axes, axis) {
                (Some(axes), _) => CoreAxes::Axes(axes),
                (None, Some(_)) => CoreAxes::Axis(&convert_axis),
                (None, None) => CoreAxes::Default,
            },
            keepdims,
            on_copy: has_subclasses.then_some(&finalize),
            ..CallArgs::new(&inputs)
        };
        signature.check(slf, |i| match &inputs[i] {
            Input::Literal(literal) if nin > 1 => literal.class(),
            Input::Literal(literal) => DTypeClass::Num(literal.class().default_num()),
            Input::Array(array) => DTypeClass::Num(array.dtype.num()),
        })?;
        let prepared = prepare(ufunc, &call).or_raise_for(slf)?;
        // Generalised ufuncs convert their axes on the way.
        let needs_host = prepared.needs_host() || ufunc.signature.is_some();
        let size = prepared.size_hint();
        // SAFETY: `arrays` keeps all operands alive, outputs are writeable, and the
        // lock is only given up if the loop does without the interpreter.
        run_loops(slf, needs_host, size, || unsafe { prepared.run() })?
    };
    for (result, computed) in results.iter_mut().zip(computed) {
        if let Some(computed) = computed {
            *result = Some(PyArray::from_allocated(py, computed)?);
        }
    }

    let wrap = if subok {
        wrap::find(inputs)?
    } else {
        Wrap::PLAIN
    };
    let wrapped = |index: usize, result: Option<Arr<'py>>| {
        let result = result.expect("every output has an array");
        let out = outputs
            .as_ref()
            .map(|outputs| outputs.get_item(index))
            .transpose()?;
        let context = Context {
            ufunc: slf,
            inputs,
            outputs: outputs.as_ref(),
            index,
        };
        let return_scalar = return_scalar && result.ndim() == 0;
        wrap::apply(
            result.as_any(),
            out.as_ref(),
            &wrap,
            Some(&context),
            return_scalar,
            true,
        )
    };
    if nout == 1 {
        return wrapped(0, results.pop().expect("there is one output"));
    }
    let results: SmallVec<[Obj<'py>; 2]> = results
        .into_iter()
        .enumerate()
        .map(|(i, result)| wrapped(i, result))
        .collect::<PyResult<_>>()?;
    Ok(PyTuple::new(py, results)?.into_any())
}

/// Lets the class of an input see an array for a copy of it, as if the engine made its copies
/// like `PyArray_CastToType`. `np.char.chararray` for example refuses everything but strings.
fn finalize_copy(input: &Arr<'_>, dtype: &DType) -> PyResult<()> {
    if input.is_base_class() {
        return Ok(());
    }
    let copy = Allocated::uninit(input.dims(), dtype.clone(), Order::C).or_raise()?;
    let class = input.get_type();
    PyArray::from_allocated_as(input.py(), copy, Some(&class), Some(input.as_any())).map(drop)
}

/// Gives the first operand axes of length one for those of the second
/// (`prepare_input_arguments_for_outer`).
fn inputs_for_outer<'py>(ufunc: &Ufunc, inputs: &[Obj<'py>]) -> PyResult<SmallVec<[Obj<'py>; 2]>> {
    let py = inputs[0].py();
    let matrix = imported!(py, "", "matrix")?;
    let convert = |obj: &Obj<'py>, position: &str| {
        if obj.is_instance(matrix)? {
            return Err(PyTypeError::new_err(format!(
                "{}.outer() was passed a numpy matrix as {position} argument. Special handling of matrix is removed. \
                 Convert to a ndarray via 'matrix.A' ",
                ufunc.name
            )));
        }
        operand(obj)
    };
    let first = convert(&inputs[0], "first")?;
    let second = convert(&inputs[1], "second")?;
    let ndim = first.ndim() + second.ndim();
    if ndim > rustynumpy_core::MAXDIMS {
        return Err(PyValueError::new_err(format!(
            "maximum supported dimension for an ndarray is {}, but `{}.outer()` result would have {ndim}.",
            rustynumpy_core::MAXDIMS,
            ufunc.name
        )));
    }
    let mut shape = Dims::from_slice(first.dims());
    shape.resize(ndim, 1);
    let reshaped = crate::array::shape::reshape_to_dims(&first, &shape)?;
    if reshaped.dims() != &shape[..] {
        return Err(PyTypeError::new_err(format!(
            "{}.outer() called with ndarray-subclass of type '{}' which modified its shape after a reshape. \
             `outer()` relies on reshaping the inputs and is for example not supported for the 'np.matrix' class (the \
             usage of matrix is generally discouraged). To work around this issue, please convert the inputs to numpy \
             arrays.",
            ufunc.name,
            py_type_name(&reshaped.get_type())
        )));
    }
    Ok([reshaped.into_any(), second.into_any()]
        .into_iter()
        .collect())
}

pub fn outer<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ufunc = slf.ufunc();
    if ufunc.signature.is_some() {
        return Err(PyTypeError::new_err(
            "method outer is not allowed in ufunc with non-trivial signature",
        ));
    }
    if ufunc.nin != 2 {
        return Err(PyValueError::new_err(
            "outer product only supported for binary functions",
        ));
    }
    if args.positional.len() != 2 {
        return Err(PyTypeError::new_err("exactly two arguments expected"));
    }
    generic_call(slf, args, true)
}

/// The `axis` argument of reductions (`_parse_axis`).
enum AxisArg {
    First,
    All,
    One(isize),
    Several(SmallVec<[isize; 8]>),
}

impl AxisArg {
    /// `ndim` is the number of dimensions of the array. A single axis is checked later, but the
    /// items of a tuple have to be converted and checked one after the other.
    fn new(obj: Option<&Obj<'_>>, ndim: usize) -> PyResult<AxisArg> {
        let Some(obj) = obj else {
            return Ok(AxisArg::First);
        };
        if obj.is_none() {
            return Ok(AxisArg::All);
        }
        if let Ok(tuple) = obj.cast::<PyTuple>() {
            if tuple.len() > rustynumpy_core::MAXDIMS {
                return Err(PyValueError::new_err("too many values for 'axis'"));
            }
            let normalized = tuple.iter().map(|axis| {
                let axis = c_int_arg(&axis)? as isize;
                normalize_axis(axis, ndim)
                    .or_raise()
                    .map(|axis| axis as isize)
            });
            return normalized.collect::<PyResult<_>>().map(AxisArg::Several);
        }
        Ok(AxisArg::One(c_int_arg(obj)? as isize))
    }

    fn as_axes(&self) -> ReduceAxes<'_> {
        match self {
            AxisArg::First => ReduceAxes::First,
            AxisArg::All => ReduceAxes::All,
            AxisArg::One(axis) => ReduceAxes::One(*axis),
            AxisArg::Several(axes) => ReduceAxes::Several(axes),
        }
    }
}

pub fn reduce<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    reduction(slf, args, Reduction::Reduce)
}

pub fn accumulate<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    reduction(slf, args, Reduction::Accumulate)
}

pub fn reduceat<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    reduction(slf, args, Reduction::ReduceAt)
}

/// `PyUFunc_GenericReduction`
fn reduction<'py>(
    slf: &Bound<'py, PyUfunc>,
    args: &Args<'_, 'py>,
    kind: Reduction,
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ufunc = slf.ufunc();
    kind.check(ufunc).or_raise()?;
    let name = kind.name();
    let (array, axis, dtype, out);
    let (mut indices, mut keepdims, mut initial, mut where_) = (None, None, None, None);
    let out_position = match kind {
        Reduction::Reduce => {
            [array, axis, dtype, out, keepdims, initial, where_] = args.parse(
                name,
                [
                    "array",
                    "|axis",
                    "|dtype",
                    "|out",
                    "|keepdims",
                    "|initial",
                    "|where",
                ],
            )?;
            initial = not_no_value(initial)?;
            4
        }
        Reduction::Accumulate => {
            [array, axis, dtype, out] = args.parse(name, ["array", "|axis", "|dtype", "|out"])?;
            4
        }
        Reduction::ReduceAt => {
            [array, indices, axis, dtype, out] =
                args.parse(name, ["array", "indices", "|axis", "|dtype", "|out"])?;
            5
        }
    };
    let array = array.expect("a required argument");
    let mut outputs = None;
    let mut return_scalar = true;
    if let Some(out) = out {
        let is_ellipsis = out.is(py.Ellipsis());
        if args.positional.len() >= out_position {
            if is_ellipsis {
                return Err(PyTypeError::new_err(
                    "out=... is only allowed as a keyword argument.",
                ));
            }
            if !out.is_none() {
                outputs = Some(PyTuple::new(py, [out])?);
            }
        } else if is_ellipsis {
            return_scalar = false;
        } else {
            outputs = outputs_tuple(1, out)?;
        }
    }
    let inputs: SmallVec<[Obj<'py>; 2]> = std::iter::once(array).chain(indices).cloned().collect();
    if let Some(result) = overrides::check(slf, name, &inputs, outputs.as_ref(), where_, args)? {
        return Ok(result);
    }

    let indices = indices
        .map(|indices| {
            let wanted = Wanted::from(DType::builtin_ref(TypeNum::INTP));
            let (array, _) = from_any(indices, &wanted, 1, 1, ArrayFlags::CARRAY.into())?;
            // The loops rely on the indices, but methods of objects or another thread may change
            // the array.
            let mut copy = vec_for(array.size())?;
            // SAFETY: a contiguous, aligned array of this type; nothing else runs meanwhile.
            unsafe {
                std::ptr::copy_nonoverlapping(array.data().cast(), copy.as_mut_ptr(), array.size());
                copy.set_len(array.size());
            }
            PyResult::Ok(copy)
        })
        .transpose()?;
    let demand = dtype
        .filter(|dtype| !dtype.is_none())
        .map(class_arg)
        .transpose()?;
    let out_obj = match &outputs {
        Some(outputs) => Some(outputs.get_item(0)?),
        // NumPy takes a tuple with nothing but `None` for the array, which fails.
        None => out.filter(|_| return_scalar).cloned(),
    };
    let out = out_obj.as_ref().map(output).transpose()?.flatten();
    let keepdims = match keepdims {
        Some(keepdims) => python_int_arg(keepdims)? != 0,
        None => false,
    };
    let mask = mask_arg(where_)?;
    let array_obj = array;
    let array = operand(array)?;
    let axis = AxisArg::new(axis, array.ndim())?;

    let raw = array.raw();
    let mut fixed = Signature::default();
    for demand in [demand, None, demand] {
        fixed.push(demand);
    }
    fixed.check(slf, |_| DTypeClass::Num(raw.dtype.num()))?;
    let dtype = fixed.classes[0];
    let out_raw = out.as_ref().map(|out| out.raw());
    let mask = mask.as_ref().map(|mask| mask.raw());
    // SAFETY (for all runs): the arrays live until the end of the function, `out` is
    // writeable, and the lock is only given up if the loop does without the
    // interpreter.
    let computed = if kind == Reduction::Reduce {
        let literal = initial.map(literal_of).transpose()?.flatten();
        let reduce = ReduceArgs {
            axes: axis.as_axes(),
            dtype,
            out: out_raw.as_deref(),
            keepdims,
            initial: match (initial, &literal) {
                (None, _) => Initial::Default,
                (Some(initial), _) if initial.is_none() => Initial::FirstElement,
                (Some(_), Some(literal)) => Initial::Literal(literal),
                (Some(initial), None) => Initial::Object(object_ptr(initial)),
            },
            where_: mask.as_deref(),
            buffer_size: super::extobj::buffer_size(py)?,
            ..ReduceArgs::new(&raw)
        };
        let prepared = prepare_reduce(ufunc, &reduce).or_raise_for(slf)?;
        let (needs_host, size) = (prepared.needs_host(), prepared.size_hint());
        run_loops(slf, needs_host, size, || unsafe { prepared.run() })?
    } else {
        let accumulate = AccumulateArgs {
            axes: axis.as_axes(),
            dtype,
            out: out_raw.as_deref(),
            ..AccumulateArgs::new(&raw)
        };
        let prepared = match &indices {
            None => prepare_accumulate(ufunc, &accumulate),
            Some(indices) => prepare_reduceat(ufunc, &accumulate, indices),
        }
        .or_raise_for(slf)?;
        let (needs_host, size) = (prepared.needs_host(), prepared.size_hint());
        run_loops(slf, needs_host, size, || unsafe { prepared.run() })?
    };
    let result = match computed {
        Some(computed) => PyArray::from_allocated(py, computed)?,
        None => out.expect("the result went to the output array"),
    };
    let wrap = wrap::find(std::slice::from_ref(array_obj))?;
    let return_scalar = return_scalar && result.ndim() == 0;
    wrap::apply(
        result.as_any(),
        out_obj.as_ref(),
        &wrap,
        None,
        return_scalar,
        false,
    )
}

pub fn at<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ufunc = slf.ufunc();
    at::check(ufunc).or_raise()?;
    args.between("at", 2, 3)?;
    let other = args.positional.get(2);
    if ufunc.nin == 2 && other.is_none() {
        return Err(PyValueError::new_err("second operand needed for ufunc"));
    }
    if ufunc.nin == 1 && other.is_some() {
        return Err(PyValueError::new_err(
            "second operand provided when ufunc is unary",
        ));
    }
    if let Some(result) = overrides::check(slf, "at", args.positional, None, None, args)? {
        return Ok(result);
    }
    let Ok(array) = args.positional[0].cast::<PyArray>() else {
        return Err(PyTypeError::new_err("first operand must be array"));
    };
    let other = other.map(operand).transpose()?;
    let raw = array.raw();
    let other = other.as_ref().map(|other| other.raw());
    let prepared = prepare_at(ufunc, &raw, other.as_deref()).or_raise_for(slf)?;
    let mut keep = mapping::Keep::new();
    let entries = mapping::entries(&args.positional[1])?;
    let mut index = IndexBuilder::new(entries.len()).or_raise()?;
    mapping::push_items(&mut index, &entries, || &raw.shape, &mut keep)?;
    let mut index = index.finish(&raw.shape).or_raise()?;
    index.convert_slices(|| &raw.shape).or_raise()?;
    let size: usize = keep.iter().map(|array| array.size()).sum();
    let needs_host = prepared.needs_host();
    // Without a copy, NumPy looks at the flags of a view of the array. So it is the view that
    // there is only one warning for.
    let output = prepared.needs_copy(&index).then_some(array);
    // SAFETY: the arrays are alive; the iterator checks whether it may write.
    writing_to(output.as_slice(), || {
        run_loops(slf, needs_host, size, || unsafe { prepared.run(index) })
    })?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// `ufunc.resolve_dtypes(dtypes, *, signature=None, casting=None, reduction=False)`
pub fn resolve_dtypes<'py>(slf: &Bound<'py, PyUfunc>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let resolved = resolve_for(slf, args)?;
    Ok(dtype_tuple(slf.py(), &resolved)?.into_any())
}

fn dtype_tuple<'py>(py: Python<'py>, resolved: &Resolved<'_>) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        py,
        resolved
            .dtypes()
            .iter()
            .map(|dtype| PyDescr::from_dtype(py, dtype)),
    )
}

/// Finds the loop for the arguments of `resolve_dtypes`.
fn resolve_for<'u>(slf: &'u Bound<'_, PyUfunc>, args: &Args<'_, '_>) -> PyResult<Resolved<'u>> {
    let py = slf.py();
    let ufunc = slf.ufunc();
    let (dtypes, signature, casting, reduction) = args.parse_with(
        "resolve_dtypes",
        ["", "$signature", "$casting", "$reduction"],
        |[dtypes, signature, casting, reduction]| {
            let casting = casting_arg(casting, Casting::SameKind)?;
            Ok((dtypes, signature, casting, bool_arg(reduction, false)?))
        },
    )?;
    let dtypes = dtypes.expect("a required argument");
    if reduction && (ufunc.nin != 2 || ufunc.nout != 1) {
        return Err(PyValueError::new_err(
            "ufunc is not compatible with reduction operations.",
        ));
    }
    let signature = fixed_signature(ufunc, None, signature)?;
    let dtypes = match dtypes.cast_exact::<PyTuple>() {
        Ok(dtypes) if dtypes.len() == ufunc.nargs() => dtypes,
        _ => {
            return Err(PyTypeError::new_err(
                "resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length.",
            ));
        }
    };
    let mut given: SmallVec<[OperandSpec; 4]> = SmallVec::new();
    for (i, obj) in dtypes.iter().enumerate() {
        given.push(if let Ok(descr) = obj.cast::<PyDescr>() {
            OperandSpec::DType(descr.dtype().clone())
        } else if obj.is(py.get_type::<PyInt>()) {
            OperandSpec::Scalar(DTypeClass::PyInt)
        } else if obj.is(py.get_type::<PyFloat>()) {
            OperandSpec::Scalar(DTypeClass::PyFloat)
        } else if obj.is(py.get_type::<PyComplex>()) {
            OperandSpec::Scalar(DTypeClass::PyComplex)
        } else if !obj.is_none() {
            return Err(PyTypeError::new_err(
                "Provided dtype must be a valid NumPy dtype, int, float, complex, or None.",
            ));
        } else if i < ufunc.nin && !(reduction && i == 0) {
            return Err(PyTypeError::new_err(
                "All input dtypes must be provided (except the first one in reductions)",
            ));
        } else {
            OperandSpec::Open
        });
    }
    signature.check(slf, |i| match &given[i] {
        OperandSpec::DType(dtype) => DTypeClass::Num(dtype.num()),
        OperandSpec::Scalar(class) => *class,
        // Reductions start with the dtype of the array.
        OperandSpec::Open => match &given[1] {
            OperandSpec::DType(dtype) => DTypeClass::Num(dtype.num()),
            _ => DTypeClass::PyInt,
        },
    })?;
    resolve(ufunc, &given, &signature.classes, casting, reduction).or_raise_for(slf)
}

/// What `_resolve_dtypes_and_context` returns in a capsule, which code that was
/// compiled elsewhere can use to call the inner loop.
///
/// The first five fields are the same as NumPy's, the others are ours.
#[repr(C)]
struct CallInfo {
    strided_loop: Option<ExternalLoop>,
    context: *mut MethodContext,
    auxdata: OwnedAux,
    requires_pyapi: u8,
    no_floatingpoint_errors: u8,
    // A registered getter receives this context while it may also
    // re-enter Python and inspect the capsule.
    full_context: UnsafeCell<MethodContext>,
    // The public context borrows the method and the exact descriptors
    // returned from resolution, even if the Python tuple has been dropped.
    _method: Py<PyAny>,
    _descriptors: Box<[*mut ffi::PyObject]>,
    _dtypes: Vec<Py<PyAny>>,
    binding: std::cell::Cell<bool>,
    /// The numbers of core dimensions and of strides that belong to them.
    core: (usize, usize),
    /// Borrows from the ufunc of `caller`.
    resolved: Resolved<'static>,
    caller: Py<PyUfunc>,
}

/// A caller may pass a copy of the public context. Keep the private
/// dispatch state in the auxiliary data, which travels with the loop.
/// The capsule frees it before dropping the ufunc from which it borrows.
#[repr(C)]
struct CallAux {
    base: Aux,
    bound: Loop<'static>,
    dtypes: Box<[DType]>,
    core: (usize, usize),
}

unsafe extern "C" fn free_aux(data: *mut Aux) {
    // SAFETY: this destructor belongs only to the CallAux allocated below.
    unsafe { drop(Box::from_raw(data.cast::<CallAux>())) };
}

const CALL_INFO: &std::ffi::CStr = c"numpy_1.24_ufunc_call_info";

unsafe extern "C" fn call_loop(
    _context: *mut MethodContext,
    data: *const *mut u8,
    dimensions: *const isize,
    strides: *const isize,
    auxdata: *mut Aux,
) -> c_int {
    // SAFETY: the caller passes the capsule's auxiliary data back to
    // its strided loop and keeps the capsule alive throughout the call.
    let aux = unsafe { &*auxdata.cast::<CallAux>() };
    let bound = &aux.bound;
    let dtypes = &aux.dtypes;
    let count = dtypes.len();
    let (core_dims, core_strides) = aux.core;
    // SAFETY: the strided loop caller supplies the operands, core
    // dimensions and strides for exactly this signature.
    let invoke = || unsafe {
        bound.call(
            dtypes,
            std::slice::from_raw_parts(data, count),
            std::slice::from_raw_parts(dimensions, 1 + core_dims),
            std::slice::from_raw_parts(strides, count + core_strides),
        )
    };
    if bound.flags().contains(LoopFlags::NEEDS_HOST) {
        return crate::capi::boundary(-1, |_| invoke().map(|()| 0).map_err(to_pyerr));
    }
    // A numeric loop may run with the interpreter lock released.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(invoke)) {
        Ok(Ok(())) => 0,
        Ok(Err(err)) => {
            Python::attach(|py| to_pyerr(err).restore(py));
            -1
        }
        Err(_) => {
            Python::attach(|py| {
                pyo3::exceptions::PyRuntimeError::new_err("ufunc kernel panicked").restore(py)
            });
            -1
        }
    }
}

unsafe extern "C" fn free_call_info(capsule: *mut ffi::PyObject) {
    // SAFETY: the capsule was made by `resolve_dtypes_and_context`.
    unsafe {
        let info = ffi::PyCapsule_GetPointer(capsule, CALL_INFO.as_ptr()).cast::<CallInfo>();
        if !info.is_null() {
            // PyO3 needs to know this thread is attached when dropping
            // the owner, method and descriptors in the capsule destructor.
            Python::attach(|_| drop(Box::from_raw(info)));
        }
    }
}

/// `ufunc._resolve_dtypes_and_context(dtypes, *, signature=None, casting=None, reduction=False)`
pub fn resolve_dtypes_and_context<'py>(
    slf: &Bound<'py, PyUfunc>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let resolved = resolve_for(slf, args)?;
    let dtypes = dtype_tuple(py, &resolved)?;
    // SAFETY: only borrows from the ufunc, to which `caller` below has a reference.
    let resolved = unsafe { std::mem::transmute::<Resolved<'_>, Resolved<'static>>(resolved) };
    let core = slf.ufunc().signature.as_ref().map_or((0, 0), |signature| {
        (
            signature.dims.len(),
            signature.operands.iter().map(|dims| dims.len()).sum(),
        )
    });
    let method = super::abi::method_handle(slf, resolved.method())?;
    let keep: Vec<_> = dtypes.iter().map(Bound::unbind).collect();
    let descriptors: Box<[_]> = keep.iter().map(Py::as_ptr).collect();
    let info = Box::into_raw(Box::new(CallInfo {
        strided_loop: None,
        context: null_mut(),
        auxdata: OwnedAux(null_mut()),
        requires_pyapi: 0,
        no_floatingpoint_errors: 0,
        full_context: UnsafeCell::new(MethodContext::new(
            slf.as_ptr(),
            method.as_ptr(),
            descriptors.as_ptr(),
        )),
        _method: method,
        _descriptors: descriptors,
        _dtypes: keep,
        binding: std::cell::Cell::new(false),
        core,
        resolved,
        caller: slf.clone().unbind(),
    }));
    // SAFETY: the capsule takes over the new object, unless it could not be made.
    let capsule = unsafe {
        (*info).context = (*info).full_context.get();
        let capsule = ffi::PyCapsule_New(info.cast(), CALL_INFO.as_ptr(), Some(free_call_info));
        if capsule.is_null() {
            drop(Box::from_raw(info));
        }
        Bound::from_owned_ptr_or_err(py, capsule)?
    };
    Ok((dtypes, capsule).into_pyobject(py)?.into_any())
}

impl CallInfo {
    fn bind(&self, slf: &Bound<'_, PyUfunc>, steps: &[Option<isize>]) -> PyResult<StridedLoop> {
        let request = LoopRequest {
            dtypes: self.resolved.dtypes(),
            aligned: true,
            steps,
        };
        // SAFETY: the capsule owns the caller, method and exact descriptors
        // used for resolution. A recursive bind is rejected by the caller.
        let external =
            unsafe { native_loop(slf.py(), self.resolved.method(), &request, self.context)? };
        if let Some(selected) = external {
            return Ok(selected);
        }
        let bound = self.resolved.bind(steps).or_raise_for(slf)?;
        let flags = bound.flags();
        let aux = Box::new(CallAux {
            base: Aux::new(free_aux),
            bound,
            dtypes: request.dtypes.into(),
            core: self.core,
        });
        Ok(StridedLoop {
            func: call_loop,
            aux: OwnedAux(Box::into_raw(aux).cast()),
            flags,
        })
    }
}

/// `ufunc._get_strided_loop(call_info, /, *, fixed_strides=None)`
pub fn get_strided_loop<'py>(
    slf: &Bound<'py, PyUfunc>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let [capsule, fixed_strides] = args.parse("_get_strided_loop", ["", "$fixed_strides"])?;
    let capsule = capsule.expect("a required argument");
    // SAFETY: only capsules made above have this name.
    let ptr = unsafe {
        ffi::PyCapsule_GetPointer(capsule.as_ptr(), CALL_INFO.as_ptr()).cast::<CallInfo>()
    };
    if ptr.is_null() {
        return Err(PyErr::fetch(py));
    }
    // A side-by-side NumPy installation exports the same capsule name.
    // Check the owner before dereferencing fields beyond the public prefix.
    // SAFETY: GetPointer above established a valid capsule.
    let destructor = unsafe { ffi::PyCapsule_GetDestructor(capsule.as_ptr()) };
    if !destructor
        .is_some_and(|f| std::ptr::fn_addr_eq(f, free_call_info as ffi::PyCapsule_Destructor))
    {
        return Err(PyTypeError::new_err(
            "calling get_strided_loop with incompatible context",
        ));
    }
    // SAFETY: the capsule remains alive throughout the call. A get_loop
    // callback can inspect the context or try to bind the same capsule.
    let info = unsafe { &*ptr };
    if info.strided_loop.is_some() || info.binding.get() {
        return Err(PyTypeError::new_err(
            "ufunc call_info has already been filled/used!",
        ));
    }
    if !info.caller.is(slf) {
        return Err(PyTypeError::new_err(
            "calling get_strided_loop with incompatible context",
        ));
    }
    let ufunc = slf.ufunc();
    let mut steps: SmallVec<[Option<isize>; 4]> = SmallVec::from_elem(None, ufunc.nargs());
    if let Some(strides) = fixed_strides.filter(|strides| !strides.is_none()) {
        let strides = match strides.cast_exact::<PyTuple>() {
            Ok(strides) if strides.len() == ufunc.nargs() => strides,
            _ => {
                return Err(PyTypeError::new_err(
                    "_get_strided_loop(): fixed_strides must be a tuple or None",
                ));
            }
        };
        for (step, stride) in steps.iter_mut().zip(strides) {
            if stride.is_exact_instance_of::<PyInt>() {
                *step = Some(stride.extract()?);
            } else if !stride.is_none() {
                return Err(PyTypeError::new_err(
                    "_get_strided_loop(): fixed_strides tuple must contain Python ints or None",
                ));
            }
        }
    }
    info.binding.set(true);
    let bound = info.bind(slf, &steps);
    info.binding.set(false);
    let StridedLoop { func, aux, flags } = bound?;
    // SAFETY: no outstanding borrow of the prefix after the callback.
    // Publish the loop pointer last, while holding the GIL. NumPy stores
    // the masked bits as npy_bool bytes, including 2 for NO_FP_ERRORS.
    unsafe {
        (*ptr).requires_pyapi = (flags.0 & LoopFlags::NEEDS_HOST.0) as u8;
        (*ptr).no_floatingpoint_errors = (flags.0 & LoopFlags::NO_FP_ERRORS.0) as u8;
        (*ptr).auxdata = aux;
        (*ptr).strided_loop = Some(func);
    }
    Ok(py.None().into_bound(py))
}
