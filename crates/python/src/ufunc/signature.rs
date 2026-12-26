//! `dtype=` and `signature=` (`_get_dtype`, `_get_fixed_signature` in
//! `_core/src/umath/ufunc_object.c`).

use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString, PyTuple};
use rustynumpy_core::dtype::{DType, DTypeClass, TypeArg};
use rustynumpy_core::ufunc::{self, DTypeSignature, UFunc};

use super::OrRaiseFor;
use crate::dtype::{self, classes, classes::Family};
use crate::runtime::{Object, OrRaise, imports};

/// What stands for a DType in `dtype=` or `signature=`.
enum Given<'a, 'py> {
    Type(TypeArg),
    /// `numpy.dtype` or one of the abstract classes, for which no ufunc has a loop.
    Abstract(&'a Object<'py>),
}

/// A DType class, or a dtype that stands for its class (`_get_dtype`).
fn given<'a, 'py>(object: &'a Object<'py>) -> PyResult<Given<'a, 'py>> {
    match classes::family_of(object) {
        Some(Family::Is(class)) => Ok(Given::Type(TypeArg::Class(class))),
        Some(Family::Abstract(_)) => Ok(Given::Abstract(object)),
        None => {
            let dtype = dtype::from_object(object)?;
            ufunc::check_instance(&dtype).or_raise()?;
            Ok(Given::Type(TypeArg::Instance(dtype)))
        }
    }
}

/// The classes of a signature that has an abstract class for an output: the search for a loop cannot
/// succeed. The error comes when NumPy starts that search, after the other arguments are converted.
pub(super) struct NoLoop<'py>(Vec<Option<Object<'py>>>);

impl<'py> NoLoop<'py> {
    /// Does the signature have an entry for the last output?
    pub fn names_result(&self) -> bool {
        self.0.last().is_some_and(Option::is_some)
    }

    /// The error. `operands` has the classes of the inputs, which count where the signature leaves
    /// them open.
    pub fn error(
        self,
        ufunc: &Object<'py>,
        operands: impl IntoIterator<Item = Option<DTypeClass>>,
    ) -> PyResult<PyErr> {
        let py = ufunc.py();
        let mut operands = operands.into_iter();
        let mut shown = Vec::with_capacity(self.0.len());
        for fixed in self.0 {
            shown.push(match (fixed, operands.next().flatten()) {
                (Some(fixed), _) => fixed,
                (None, Some(class)) => classes::class_object(py, class)?.into_any(),
                (None, None) => py.None().into_bound(py),
            });
        }
        let class = imports::UFUNC_NO_LOOP_ERROR.get(py)?;
        Ok(PyErr::from_value(class.call1((ufunc, PyTuple::new(py, shown)?))?))
    }
}

/// `dtype=` of `reduce` and its like, which counts for the first operand and the result.
pub(super) fn of_reduction<'py>(
    dtype: Option<&Object<'py>>,
) -> PyResult<(Option<TypeArg>, Option<NoLoop<'py>>)> {
    match dtype.filter(|dtype| !dtype.is_none()).map(given).transpose()? {
        None => Ok((None, None)),
        Some(Given::Type(arg)) => Ok((Some(arg), None)),
        Some(Given::Abstract(class)) => {
            let class = Some(class.clone());
            Ok((None, Some(NoLoop(vec![class.clone(), None, class]))))
        }
    }
}

/// What a call asks for with `dtype=` or `signature=`; empty for nothing.
pub(super) fn fixed<'py>(
    ufunc: &Object<'py>,
    core: &UFunc,
    dtype: Option<&Object<'py>>,
    signature: Option<&Object<'py>>,
) -> PyResult<(DTypeSignature, Option<NoLoop<'py>>)> {
    let nothing = || Ok((DTypeSignature::new(), None));
    if let Some(dtype) = dtype {
        if dtype.is_none() {
            return nothing();
        }
        if core.nout() == 0 {
            return Err(PyTypeError::new_err("Cannot provide `dtype` when a ufunc has no outputs"));
        }
        return match given(dtype)? {
            Given::Type(arg) => Ok((core.signature_from_dtype(arg).or_raise_for(ufunc)?, None)),
            Given::Abstract(class) => {
                let entry = |i| (i >= core.nin()).then(|| class.clone());
                let shown = (0..core.nargs()).map(entry).collect();
                Ok((DTypeSignature::new(), Some(NoLoop(shown))))
            }
        };
    }
    let Some(signature) = signature else { return nothing() };
    if let Ok(tuple) = signature.cast::<PyTuple>() {
        return from_tuple(ufunc, core, tuple);
    }
    let text = if let Ok(bytes) = signature.cast::<PyBytes>() {
        // SAFETY: a valid object. Null means UTF-8.
        unsafe {
            let none = std::ptr::null();
            let text = ffi::PyUnicode_FromEncodedObject(bytes.as_ptr(), none, none);
            Bound::from_owned_ptr_or_err(bytes.py(), text)?.cast_into::<PyString>()?
        }
    } else if let Ok(text) = signature.cast::<PyString>() {
        text.clone()
    } else {
        return Err(PyTypeError::new_err(
            "the signature object to ufunc must be a string or a tuple.",
        ));
    };
    Ok((core.signature_from_str(text.to_str()?).or_raise_for(ufunc)?, None))
}

fn from_tuple<'py>(
    ufunc: &Object<'py>,
    core: &UFunc,
    tuple: &Bound<'py, PyTuple>,
) -> PyResult<(DTypeSignature, Option<NoLoop<'py>>)> {
    if tuple.len() != core.nargs() {
        // That is an error whatever is in it.
        let any = |item: &Object<'_>| (!item.is_none()).then(|| DType::BOOL.into());
        let items: Vec<Option<TypeArg>> = tuple.as_slice().iter().map(any).collect();
        return Ok((core.signature_from_tuple(&items).or_raise_for(ufunc)?, None));
    }
    let (mut types, mut abstract_ones) = (DTypeSignature::new(), Vec::new());
    for (i, item) in tuple.as_slice().iter().enumerate() {
        types.push(match if item.is_none() { None } else { Some(given(item)?) } {
            None => None,
            Some(Given::Type(arg)) => Some(arg),
            Some(Given::Abstract(_)) if i < core.nin() => {
                return Err(PyTypeError::new_err(
                    "Input DTypes to the signature must not be abstract.  The behaviour may be \
                     defined in the future.",
                ));
            }
            Some(Given::Abstract(class)) => {
                abstract_ones.push((i, class));
                None
            }
        });
    }
    if abstract_ones.is_empty() {
        return Ok((types, None));
    }
    let py = ufunc.py();
    let class = |arg: &TypeArg| Ok(classes::class_object(py, arg.class())?.into_any());
    let mut shown = types
        .iter()
        .map(|arg| arg.as_ref().map(class).transpose())
        .collect::<PyResult<Vec<_>>>()?;
    for (i, class) in abstract_ones {
        shown[i] = Some(class.clone());
    }
    Ok((DTypeSignature::new(), Some(NoLoop(shown))))
}
