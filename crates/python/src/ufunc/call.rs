//! `ufunc(...)` and `ufunc.outer(...)` (`ufunc_generic_fastcall`, `convert_ufunc_arguments`,
//! `replace_with_wrapped_result_and_return`, `ufunc_outer` in `_core/src/umath/ufunc_object.c`).

use std::borrow::Cow;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyEllipsis, PyList, PyString, PyTuple};
use rustynumpy_core::args::{Axis, MAXDIMS, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Error;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts, as_mask, table};
use rustynumpy_core::warnings::Category;
use smallvec::SmallVec;

use super::{OrRaiseFor, overrides, signature, this};
use crate::array::wrap::{Context, Wrap};
use crate::array::{self, lookup, scalar_or_array, shape};
use crate::coerce;
use crate::coerce::converters::{self, CopyMode};
use crate::runtime::{Args, Object, OrRaise, imports, warnings};

/// The keyword arguments.
#[derive(Clone, Copy, PartialEq)]
enum Key {
    Out,
    Where,
    Axes,
    Axis,
    Keepdims,
    Casting,
    Order,
    Subok,
    DType,
    Signature,
    Sig,
}

const KEYS: [(&str, Key); 11] = [
    ("out", Key::Out),
    ("where", Key::Where),
    ("dtype", Key::DType),
    ("casting", Key::Casting),
    ("order", Key::Order),
    ("subok", Key::Subok),
    ("signature", Key::Signature),
    ("sig", Key::Sig),
    ("axis", Key::Axis),
    ("axes", Key::Axes),
    ("keepdims", Key::Keepdims),
];

impl Key {
    /// The names in a call are nearly always interned, and then their addresses tell enough.
    fn find(name: &Object<'_>) -> PyResult<Option<Key>> {
        static NAMES: PyOnceLock<[Py<PyString>; KEYS.len()]> = PyOnceLock::new();
        let py = name.py();
        let names =
            NAMES.get_or_init(py, || KEYS.map(|(key, _)| PyString::intern(py, key).unbind()));
        if let Some(i) = names.iter().position(|n| n.as_ptr() == name.as_ptr()) {
            return Ok(Some(KEYS[i].1));
        }
        let text = name.cast::<PyString>()?.to_string_lossy();
        Ok(KEYS.iter().find(|(key, _)| *key == text).map(|(_, key)| *key))
    }
}

/// Values of the keywords that were given.
#[derive(Default)]
struct Keywords<'a, 'py>([Option<&'a Object<'py>>; KEYS.len()]);

impl<'a, 'py> Keywords<'a, 'py> {
    fn read(ufunc: &UFunc, args: &Args<'a, 'py>) -> PyResult<Keywords<'a, 'py>> {
        let mut found = Keywords::default();
        let generalized = ufunc.signature().is_some();
        for (name, value) in args.keywords() {
            let key = Key::find(name)?.filter(|key| match key {
                Key::Where => !generalized,
                Key::Axes | Key::Axis | Key::Keepdims => generalized,
                _ => true,
            });
            let Some(key) = key else {
                return Err(PyTypeError::new_err(format!(
                    "{}() got an unexpected keyword argument '{}'",
                    ufunc.name(),
                    crate::runtime::text::lossy(name.cast::<PyString>()?)
                )));
            };
            found.0[key as usize] = Some(value);
        }
        Ok(found)
    }
    #[inline]
    fn get(&self, key: Key) -> Option<&'a Object<'py>> {
        self.0[key as usize]
    }
}

/// The call of a ufunc from Python.
pub(super) fn call<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let core = this(slf).core();
    let result = match (args.positional(), args.keyword_values()) {
        ([a], []) => simple(slf, core, &[a], None)?,
        ([a, b], []) if core.nin() == 2 => simple(slf, core, &[a, b], None)?,
        ([a, out], []) => simple(slf, core, &[a], Some(out))?,
        ([a, b, out], []) if !is_extremum(core) => simple(slf, core, &[a, b], Some(out))?,
        ([a], [out]) if is_out(args.keyword_name(0)) => simple(slf, core, &[a], Some(out))?,
        ([a, b], [out]) if is_out(args.keyword_name(0)) => simple(slf, core, &[a, b], Some(out))?,
        _ => None,
    };
    match result {
        Some(result) => Ok(result),
        None => general(slf, args, false),
    }
}

/// The ufuncs that warn about an output given by position.
fn is_extremum(core: &UFunc) -> bool {
    std::ptr::eq(core, &*table::MAXIMUM) || std::ptr::eq(core, &*table::MINIMUM)
}

#[inline]
fn is_out(name: &Object<'_>) -> bool {
    name.is(intern!(name.py(), "out"))
}

/// The call with nothing but inputs and perhaps an array for the result, all of them plain arrays or
/// scalars: then nobody can take over or wrap the result. `None` if it is something else.
#[inline]
pub(super) fn simple<'py>(
    ufunc: &Object<'py>,
    core: &UFunc,
    args: &[&Object<'py>],
    out: Option<&Object<'py>>,
) -> PyResult<Option<Object<'py>>> {
    if core.nout() != 1 || core.nin() != args.len() {
        return Ok(None);
    }
    let plain = |object: &Object<'py>| array::is_exact(object) || lookup::is_any_scalar(object);
    let operand = |object: &Object<'py>| -> PyResult<Operand> {
        match array::is_exact(object) {
            true => Ok(Operand::Array(array::this(object).handle())),
            false => coerce::operand(object),
        }
    };
    if !args.iter().all(|arg| plain(arg)) {
        return Ok(None);
    }
    if let Some(out) = out {
        if !array::is_exact(out) {
            return Ok(None);
        }
        let mut opts = UFuncOpts::default();
        match args {
            [a] => run_into(core, [operand(a)?], out, &mut opts),
            [a, b] => run_into(core, [operand(a)?, operand(b)?], out, &mut opts),
            _ => return Ok(None),
        }?
        .or_raise_for(ufunc)?;
        return Ok(Some(out.clone()));
    }
    let result = match args {
        [a] => core.call([operand(a)?]),
        [a, b] => core.call([operand(a)?, operand(b)?]),
        _ => return Ok(None),
    };
    let result = result.or_raise_for(ufunc)?;
    let scalar = result.ndim() == 0;
    let result = array::new(ufunc.py(), result)?;
    if scalar { scalar_or_array(result).map(Some) } else { Ok(Some(result)) }
}

#[inline]
fn run_into<const N: usize>(
    core: &UFunc,
    inputs: [Operand; N],
    out: &Object<'_>,
    opts: &mut UFuncOpts,
) -> PyResult<rustynumpy_core::error::Result<()>> {
    array::require_writeable(out, "output array")?;
    opts.out.push(Some(array::this(out).handle()));
    Ok(core.call_with(&inputs, opts).map(drop))
}

/// The value of `out=` as a tuple; `None` if it holds nothing but `None` (`_set_full_args_out`).
pub(super) fn outputs<'py>(
    out: &Object<'py>,
    nout: usize,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    if let Ok(tuple) = out.cast_exact::<PyTuple>() {
        if tuple.len() != nout {
            return Err(PyValueError::new_err(
                "The 'out' tuple must have exactly one entry per ufunc output",
            ));
        }
        let empty = tuple.as_slice().iter().all(|out| out.is_none());
        return Ok((!empty).then(|| tuple.clone()));
    }
    match nout {
        1 if out.is_none() => Ok(None),
        1 => PyTuple::new(out.py(), [out]).map(Some),
        0 => Err(PyTypeError::new_err("'out' must be an array or a tuple with a single array")),
        _ => Err(PyTypeError::new_err("'out' must be a tuple of arrays")),
    }
}

/// `out=...` asks for arrays also where the result would be a scalar.
pub(super) fn is_ellipsis(object: &Object<'_>) -> bool {
    object.is(PyEllipsis::get(object.py()))
}

pub(super) const ELLIPSIS_BY_POSITION: &str = "out=... is only allowed as a keyword argument.";

/// An array to write a result to, or `None` (`_set_out_array`).
pub(super) fn output(object: &Object<'_>) -> PyResult<Option<NdArray>> {
    if object.is_none() {
        return Ok(None);
    }
    if array::is_array(object) {
        array::require_writeable(object, "output array")?;
        return Ok(array::extract(object));
    }
    Err(PyTypeError::new_err(match is_ellipsis(object) {
        true => "must use `...` as `out=...` and not per-operand/in a tuple",
        false => "return arrays must be of ArrayType",
    }))
}

/// `where=`; `None` for `True` (`_wheremask_converter`).
pub(super) fn mask(object: &Object<'_>) -> PyResult<Option<NdArray>> {
    use rustynumpy_core::dtype::DType;
    if object.is(PyBool::new(object.py(), true)) {
        return Ok(None);
    }
    match array::extract(object) {
        Some(array) => as_mask(&array).or_raise().map(Some),
        None => coerce::to_array(object, Some(&DType::BOOL)).map(Some),
    }
}

fn boolean(object: &Object<'_>, message: &'static str) -> PyResult<bool> {
    match object.cast::<PyBool>() {
        Ok(value) => Ok(value.is_true()),
        Err(_) => Err(PyTypeError::new_err(message)),
    }
}

/// The call in all its forms. `outer`: the inputs are combined like in `ufunc.outer`.
pub(super) fn general<'py>(
    slf: &Object<'py>,
    args: Args<'_, 'py>,
    outer: bool,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let core = this(slf).core();
    let (nin, nout) = (core.nin(), core.nout());
    let given = args.positional();
    if given.len() < nin || given.len() > core.nargs() {
        return Err(PyTypeError::new_err(format!(
            "{}() takes from {nin} to {} positional arguments but {} {} given",
            core.name(),
            core.nargs(),
            given.len(),
            if given.len() == 1 { "was" } else { "were" }
        )));
    }

    let mut inputs = Cow::Borrowed(&given[..nin]);
    let by_position = given.len() > nin;
    let mut out = None;
    if by_position {
        let places = &given[nin..];
        if places.iter().any(is_ellipsis) {
            return Err(PyTypeError::new_err(ELLIPSIS_BY_POSITION));
        }
        let none = py.None().into_bound(py);
        let all = (0..nout).map(|i| places.get(i).unwrap_or(&none));
        let all = PyTuple::new(py, all.collect::<SmallVec<[_; 4]>>())?;
        if is_extremum(core) {
            warnings::warn(
                py,
                Category::Deprecation,
                "Passing more than 2 positional arguments to np.maximum and np.minimum is \
                 deprecated. If you meant to use the third argument as an output, use the `out` \
                 keyword argument instead. If you hoped to work with more than 2 inputs, combine \
                 them into a single array and get the extrema for the relevant axis.",
            )?;
        }
        out = places.iter().any(|place| !place.is_none()).then_some(all);
    }

    // Overrides get the arguments unchanged, so nothing is converted before they are looked for.
    let keywords = Keywords::read(core, &args)?;
    if keywords.get(Key::Axes).is_some() && keywords.get(Key::Axis).is_some() {
        return Err(PyTypeError::new_err("cannot specify both 'axis' and 'axes'"));
    }
    let mut return_scalar = true;
    if let Some(given) = keywords.get(Key::Out) {
        if by_position {
            return Err(PyTypeError::new_err(
                "cannot specify 'out' as both a positional and keyword argument",
            ));
        }
        if is_ellipsis(given) {
            return_scalar = false;
        } else {
            out = outputs(given, nout)?;
        }
    }
    let loop_types = match (keywords.get(Key::Sig), keywords.get(Key::Signature)) {
        (Some(_), Some(_)) => {
            return Err(PyTypeError::new_err("cannot specify both 'sig' and 'signature'"));
        }
        (sig, signature) => sig.or(signature),
    };
    if loop_types.is_some() && keywords.get(Key::DType).is_some() {
        return Err(PyTypeError::new_err("cannot specify both 'signature' and 'dtype'"));
    }
    let where_ = keywords.get(Key::Where);
    let taken_over = overrides::check(&overrides::Call {
        ufunc: slf,
        method: if outer { "outer" } else { "__call__" },
        inputs: &inputs,
        out: out.as_ref(),
        mask: where_,
        args,
        names: &[],
    })?;
    if let Some(result) = taken_over {
        return Ok(result);
    }

    let masked = where_.is_some_and(|mask| !mask.is(PyBool::new(py, true)));
    if masked && out.is_none() && keywords.get(Key::Out).is_none() {
        warnings::warn(
            py,
            Category::User,
            "'where' used without 'out', expect uninitialized memory in output. If this is \
             intentional, use out=None.",
        )?;
    }
    if outer {
        inputs = Cow::Owned(outer_inputs(core, &inputs)?.into());
    }

    let (signature, no_loop) = signature::fixed(slf, core, keywords.get(Key::DType), loop_types)?;
    let mut opts = UFuncOpts { signature, ..Default::default() };
    // Operands are large, and collecting them would move each several times.
    let mut operands: SmallVec<[Operand; 3]> = SmallVec::new();
    for input in inputs.iter() {
        operands.push(coerce::operand(input)?);
    }
    match &out {
        Some(out) => {
            for out in out.as_slice() {
                opts.out.push(output(out)?);
            }
        }
        // The warning about it was issued above.
        None if masked => opts.out.resize(nout, None),
        None => {}
    }
    if let Some(given) = where_ {
        opts.mask = mask(given)?;
    }
    if let Some(given) = keywords.get(Key::Keepdims) {
        opts.keepdims = Some(boolean(given, "'keepdims' must be a boolean")?);
    }
    if let Some(given) = keywords.get(Key::Casting) {
        opts.casting = converters::casting(given)?;
    }
    if let Some(given) = keywords.get(Key::Order) {
        opts.order = converters::order(given)?.unwrap_or(Order::K);
    }
    let subok = match keywords.get(Key::Subok) {
        Some(given) => boolean(given, "'subok' must be a boolean")?,
        None => true,
    };
    let mut bad_axis = BadAxis::default();
    if let Some(given) = keywords.get(Key::Axes) {
        opts.axes = Some(bad_axis.convert_all(given));
    }
    if let Some(given) = keywords.get(Key::Axis) {
        opts.axis = Some(bad_axis.convert(given));
    }

    if let Some(no_loop) = no_loop {
        return Err(no_loop.error(slf, operands.iter().map(|a| Some(a.class())))?);
    }
    let results = match core.call_with(&operands, &opts) {
        Err(error) => match bad_axis.replace(error) {
            Ok(own) => return Err(own),
            Err(error) => Err(error),
        },
        results => results,
    };
    let results = results.or_raise_for(slf)?;
    drop((operands, opts));

    let wrap = match subok {
        true => Wrap::find(py, &inputs)?,
        false => Wrap::none(py)?,
    };
    let mut wrapped: SmallVec<[Object<'py>; 2]> = SmallVec::new();
    for (i, result) in results.into_iter().enumerate() {
        let place = match &out {
            Some(out) => Some(out.get_item(i)?).filter(|place| !place.is_none()),
            None => None,
        };
        let scalar = result.ndim() == 0 && return_scalar;
        let result = match &place {
            Some(place) => place.clone(),
            None => array::new(py, result)?,
        };
        let context = Context { ufunc: slf, inputs: &inputs, outputs: out.as_ref(), output: i };
        wrapped.push(wrap.apply(&result, place.as_ref(), Some(&context), scalar, true)?);
    }
    match wrapped.pop() {
        Some(only) if nout == 1 => Ok(only),
        last => {
            wrapped.extend(last);
            Ok(PyTuple::new(py, wrapped)?.into_any())
        }
    }
}

/// The error for a bad `axis=` or `axes=`, and the start of the message that tells that it is time to
/// raise it.
///
/// NumPy converts the axes last, after errors about dtypes and shapes. So the core crate gets a
/// placeholder that it refuses at the right time, and its error is replaced by this one.
#[derive(Default)]
struct BadAxis(Option<(PyErr, String)>);

impl BadAxis {
    /// No C `int` has this value.
    const PLACEHOLDER: isize = isize::MIN;

    /// The error of the core crate for `Axis::None` in `axes=` where a number would do.
    const NO_NUMBER: &str = "'NoneType' object cannot be interpreted as an integer";

    fn convert(&mut self, axis: &Object<'_>) -> isize {
        // What comes after the first bad one is not looked at.
        if self.0.is_none() {
            match converters::int(axis) {
                Ok(axis) => return axis as isize,
                Err(error) => {
                    let start = format!("axis {} is out of bounds", Self::PLACEHOLDER);
                    self.0 = Some((error, start));
                }
            }
        }
        Self::PLACEHOLDER
    }

    /// `axes=`
    fn convert_all(&mut self, axes: &Object<'_>) -> Vec<Axis> {
        let Ok(axes) = axes.cast::<PyList>() else {
            let error = PyTypeError::new_err("axes should be a list.");
            self.0 = Some((error, "axes should be a list with".into()));
            // Every ufunc has more operands than this.
            return Vec::new();
        };
        let entry = |item: Object<'_>| match item.cast::<PyTuple>() {
            Ok(tuple) => Axis::Many(tuple.iter().map(|axis| self.convert(&axis)).collect()),
            Err(_) => match self.convert(&item) {
                Self::PLACEHOLDER => Axis::None,
                axis => Axis::One(axis),
            },
        };
        axes.iter().map(entry).collect()
    }

    /// The error to raise for one of the core crate.
    fn replace(self, error: Error) -> Result<PyErr, Error> {
        match self.0 {
            Some((own, start))
                if error.message().starts_with(&start) || error.message() == Self::NO_NUMBER =>
            {
                Ok(own)
            }
            _ => Err(error),
        }
    }
}

/// `ufunc.outer(A, B, /, **kwargs)`
pub(super) fn outer<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let core = this(slf).core();
    if core.signature().is_some() {
        return Err(PyTypeError::new_err(
            "method outer is not allowed in ufunc with non-trivial signature",
        ));
    }
    if core.nin() != 2 {
        return Err(PyValueError::new_err("outer product only supported for binary functions"));
    }
    if args.positional().len() != 2 {
        return Err(PyTypeError::new_err("exactly two arguments expected"));
    }
    general(slf, args, true)
}

/// Give the first input an axis of length 1 for each axis of the second
/// (`prepare_input_arguments_for_outer`).
fn outer_inputs<'py>(core: &UFunc, inputs: &[Object<'py>]) -> PyResult<[Object<'py>; 2]> {
    let py = inputs[0].py();
    let name = core.name();
    let convert = |i: usize, position: &str| -> PyResult<Object<'py>> {
        let input = &inputs[i];
        let subclass = array::is_array(input) && !array::is_exact(input);
        if subclass && input.is_instance(imports::MATRIX.get(py)?)? {
            return Err(PyTypeError::new_err(format!(
                "{name}.outer() was passed a numpy matrix as {position} argument. Special handling \
                 of matrix is removed. Convert to a ndarray via 'matrix.A' "
            )));
        }
        coerce::from_any(input, None)
    };
    let (a, b) = (convert(0, "first")?, convert(1, "second")?);
    let mut wanted: Vec<isize> =
        array::this(&a).borrow().shape().iter().map(|&n| n as isize).collect();
    let ndim = wanted.len() + array::this(&b).borrow().ndim();
    if ndim > MAXDIMS {
        return Err(PyValueError::new_err(format!(
            "maximum supported dimension for an ndarray is {MAXDIMS}, but `{name}.outer()` result \
             would have {ndim}."
        )));
    }
    wanted.resize(ndim, 1);
    let a = shape::reshape_with(&a, &wanted, Order::C, CopyMode::IfNeeded)?;
    let is_wanted = {
        let handle = array::this(&a).borrow();
        handle.shape().iter().map(|&n| n as isize).eq(wanted)
    };
    if !is_wanted {
        return Err(PyTypeError::new_err(format!(
            "{name}.outer() called with ndarray-subclass of type '{}' which modified its shape \
             after a reshape. `outer()` relies on reshaping the inputs and is for example not \
             supported for the 'np.matrix' class (the usage of matrix is generally discouraged). \
             To work around this issue, please convert the inputs to numpy arrays.",
            overrides::type_name(&a)
        )));
    }
    Ok([a, b])
}
