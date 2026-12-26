//! `np.frompyfunc` (`ufunc_frompyfunc` in `_core/src/umath/umathmodule.c`, `PyUFunc_On_Om` in
//! `_core/src/umath/loops.c.src`).

use std::sync::Arc;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::ufunc::{FromPyFuncOpts, ObjectFn, ObjectIdentity, Objects, frompyfunc_with};

use crate::parse_tuple;
use crate::runtime::args::{number, optional, required};
use crate::runtime::objects::{borrow_element, to_element};
use crate::runtime::types::Visit;
use crate::runtime::{Object, OrCore, OrRaise};

/// The Python objects of a ufunc made by `frompyfunc`. The ufunc and its object share them, so that
/// there is one reference for the garbage collector to find.
pub struct Function {
    callable: Py<PyAny>,
    identity: Option<Py<PyAny>>,
    nout: usize,
}

impl Function {
    pub(super) fn traverse(&self, visit: &mut Visit) {
        visit.object(&self.callable);
        if let Some(identity) = &self.identity {
            visit.object(identity);
        }
    }

    /// Call the function for one element of each input. If the number of results is wrong the loop
    /// ends without an error, like NumPy's.
    fn call(&self, args: &[ObjectRef]) -> PyResult<Objects> {
        Python::attach(|py| {
            let args = args.iter().map(|arg| borrow_element(py, arg).to_owned());
            let args = PyTuple::new(py, args.collect::<Vec<_>>())?;
            let result = self.callable.bind(py).call1(args)?;
            if self.nout == 1 {
                return Ok(Objects::from_iter([to_element(result)]));
            }
            if self.nout == 0 && result.is_none() {
                return Ok(Objects::new());
            }
            match result.cast::<PyTuple>() {
                Ok(tuple) => Ok(tuple.iter().map(to_element).collect()),
                // Neither nothing nor a tuple.
                Err(_) => Ok(std::iter::repeat_n(none(py), self.nout + 1).collect()),
            }
        })
    }
}

/// `np.frompyfunc(func, /, nin, nout, *[, identity])`
pub fn frompyfunc<'py>(
    module: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = module.py();
    parse_tuple!(args, kwargs, c"Oii|$O:frompyfunc", [c"", c"nin", c"nout", c"identity"],
        callable: required(), nin: number(0i32), nout: number(0i32), identity: optional());
    if !callable.is_callable() {
        return Err(PyTypeError::new_err("function must be callable"));
    }
    // Any error means that there is no name.
    let name = callable.getattr("__name__").ok().and_then(|name| {
        let name = name.cast::<PyString>().ok()?;
        name.to_str().ok().map(str::to_owned)
    });
    let (Ok(nin), Ok(nout)) = (usize::try_from(nin), usize::try_from(nout)) else {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "frompyfunc() needs numbers of arguments that are not negative, not {nin} and {nout}"
        )));
    };

    let function = Arc::new(Function {
        callable: callable.unbind(),
        identity: identity.map(Bound::unbind),
        nout,
    });
    let opts = FromPyFuncOpts {
        name,
        identity: match &function.identity {
            None => ObjectIdentity::Missing,
            Some(value) if value.is_none(py) => ObjectIdentity::None,
            Some(_) => {
                let function = function.clone();
                ObjectIdentity::Value(Arc::new(move || {
                    Python::attach(|py| match &function.identity {
                        Some(value) => to_element(value.bind(py).clone()),
                        None => none(py),
                    })
                }))
            }
        },
        ..Default::default()
    };
    let call: ObjectFn = {
        let function = function.clone();
        Arc::new(move |args| function.call(args).or_core())
    };
    let core = frompyfunc_with(call, nin, nout, &opts).or_raise()?;
    let doc = "dynamic ufunc based on a python function";
    super::make(py, core.into(), Some(doc.into()), Some(function))
}

fn none(py: Python<'_>) -> ObjectRef {
    to_element(py.None().into_bound(py))
}
