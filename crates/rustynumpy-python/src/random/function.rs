//! The functions and methods of `numpy.random`.
//!
//! Those that Cython makes differ from builtin ones: they know their module, turn into
//! ordinary bound methods, can be pickled by their name, and take new attributes.

use crate::prelude::*;
use crate::support::{Field, Instance, StaticType};
use pyo3::exceptions::PyTypeError;
use pyo3::types::PyCFunction;
use std::cell::Cell;
use std::ffi::CString;
use std::mem::offset_of;

static FUNCTION: StaticType = StaticType::new();

unsafe extern "C" {
    fn PyMethod_New(function: *mut ffi::PyObject, slf: *mut ffi::PyObject) -> *mut ffi::PyObject;
}

/// A wrapper around a builtin function or a method descriptor.
#[repr(C)]
struct Function {
    vectorcall: ffi::vectorcallfunc,
    dict: Field,
    weak_references: Cell<*mut ffi::PyObject>,
    wrapped: Py<PyAny>,
    /// Whether Cython itself notices that a method is called without an object. Otherwise,
    /// it is the descriptor that does.
    checks_self: bool,
    name: Field,
    qualname: Field,
    module: Field,
    doc: Field,
    /// See [`parameters`]. `None` until somebody asks.
    parameters: Field,
}

fn this<'a>(slf: &'a Obj<'_>) -> &'a Function {
    // SAFETY: only called by the slots of the type.
    unsafe { Instance::value(slf) }
}

unsafe extern "C" fn vectorcall(
    slf: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargs: usize,
    names: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    // SAFETY: called by the interpreter on an instance; the wrapped object gets the
    // arguments as they are.
    unsafe {
        let function = Instance::<Function>::value_of(slf);
        if function.checks_self && ffi::PyVectorcall_NARGS(nargs) == 0 {
            let py = Python::assume_attached();
            missing_self(function.wrapped.bind(py)).restore(py);
            return std::ptr::null_mut();
        }
        ffi::PyObject_Vectorcall(function.wrapped.as_ptr(), args, nargs, names)
    }
}

/// The error for a method that is called without an object.
fn missing_self(method: &Obj<'_>) -> PyErr {
    match method.getattr(intern!(method.py(), "__name__")) {
        Ok(name) => PyTypeError::new_err(format!("{name}() needs an argument")),
        Err(err) => err,
    }
}

unsafe extern "C" fn descr_get(
    slf: *mut ffi::PyObject,
    obj: *mut ffi::PyObject,
    _type: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    // SAFETY: called by the interpreter with valid objects. There is no `obj` if the
    // function is looked up in the class.
    unsafe {
        if obj.is_null() {
            ffi::Py_INCREF(slf);
            slf
        } else {
            PyMethod_New(slf, obj)
        }
    }
}

unsafe fn dealloc(py: Python<'_>, slf: *mut ffi::PyObject) {
    // SAFETY: called on an instance without any references.
    unsafe {
        if !Instance::<Function>::value_of(slf)
            .weak_references
            .get()
            .is_null()
        {
            ffi::PyObject_ClearWeakRefs(slf);
        }
        Instance::<Function>::dealloc(py, slf);
    }
}

fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let qualname = this(slf).qualname.get(slf.py());
    let text = format!("<cyfunction {} at {:p}>", qualname.str()?, slf.as_ptr());
    Ok(PyString::new(slf.py(), &text).into_any())
}

/// Pickled by name.
fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("__reduce__")?;
    Ok(this(slf).qualname.get(slf.py()))
}

/// A Python function with the same parameters, which does nothing. It has what
/// `inspect.signature` wants to know about a function.
fn parameters<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let this = this(slf);
    let known = this.parameters.get(py);
    if !known.is_none() {
        return Ok(known);
    }
    let wrapped = this.wrapped.bind(py);
    let signature = wrapped.getattr(intern!(py, "__text_signature__"))?;
    let name = wrapped.getattr(intern!(py, "__name__"))?;
    let signature = match signature.cast::<PyString>() {
        // `$` marks the object that a method belongs to.
        Ok(signature) => signature.to_str()?.replacen("($", "(", 1),
        Err(_) => "(self)".to_owned(),
    };
    let code = CString::new(format!("def {name}{signature}: pass"))?;
    let scope = PyDict::new(py);
    // For defaults that are types.
    scope.set_item("np", super::np(py)?)?;
    py.run(&code, Some(&scope), None)?;
    let function = scope.as_any().get_item(name)?;
    this.parameters.set(function.clone());
    Ok(function)
}

/// Getters of attributes that say something about the parameters.
macro_rules! parameter_attributes {
    ($($get:ident, $name:literal;)*) => { $(
        fn $get<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
            parameters(slf)?.getattr($name)
        }
    )* };
}

parameter_attributes! {
    code, "__code__";
    defaults, "__defaults__";
    kwdefaults, "__kwdefaults__";
    annotations, "__annotations__";
}

/// Getters and setters of attributes that are strings.
macro_rules! text_attributes {
    ($($field:ident, $set:ident, $name:literal;)*) => { $(
        fn $field<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
            Ok(this(slf).$field.get(slf.py()))
        }

        fn $set<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
            match value {
                Some(value) if value.is_instance_of::<PyString>() => {
                    this(slf).$field.set(value.clone());
                    Ok(())
                }
                _ => Err(PyTypeError::new_err(concat!($name, " must be set to a string object"))),
            }
        }
    )* };
}

text_attributes! {
    name, set_name, "__name__";
    qualname, set_qualname, "__qualname__";
}

/// Attributes that can be anything, and are `None` if deleted.
macro_rules! free_attributes {
    ($($field:ident, $set:ident;)*) => { $(
        fn $field<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
            Ok(this(slf).$field.get(slf.py()))
        }

        fn $set<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
            let none = || slf.py().None().into_bound(slf.py());
            this(slf).$field.set(value.cloned().unwrap_or_else(none));
            Ok(())
        }
    )* };
}

free_attributes! {
    module, set_module;
    doc, set_doc;
}

fn dict<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(this(slf).dict.get(slf.py()))
}

fn set_dict<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    match value {
        Some(value) if value.is_instance_of::<PyDict>() => {
            this(slf).dict.set(value.clone());
            Ok(())
        }
        Some(_) => Err(PyTypeError::new_err("__dict__ must be set to a dictionary")),
        None => Err(PyTypeError::new_err("cannot delete __dict__")),
    }
}

/// Creates the type. Must run only once.
pub fn init(py: Python<'_>) -> PyResult<()> {
    let offset = |field: usize| (Instance::<Function>::OFFSET + field) as isize;
    // SAFETY: the slots and offsets match the layout.
    unsafe {
        FUNCTION.ready(
            py,
            qualified!(".random._common.cython_function_or_method"),
            size_of::<Instance<Function>>(),
            |t| {
                t.tp_flags |= ffi::Py_TPFLAGS_HAVE_VECTORCALL | ffi::Py_TPFLAGS_METHOD_DESCRIPTOR;
                t.tp_vectorcall_offset = offset(offset_of!(Function, vectorcall));
                t.tp_dictoffset = offset(offset_of!(Function, dict));
                t.tp_weaklistoffset = offset(offset_of!(Function, weak_references));
                t.tp_call = Some(ffi::PyVectorcall_Call);
                t.tp_descr_get = Some(descr_get);
                t.tp_dealloc = Some(slot!(dealloc dealloc));
                t.tp_repr = Some(slot!(unary PyAny, repr));
                t.tp_methods = methods!(PyAny { "__reduce__" => reduce });
                t.tp_getset = getset!(PyAny {
                    "__name__" => name, set set_name;
                    "__qualname__" => qualname, set set_qualname;
                    "__module__" => module, set set_module;
                    "__doc__" => doc, set set_doc;
                    "__dict__" => dict, set set_dict;
                    "__code__" => code;
                    "__defaults__" => defaults;
                    "__kwdefaults__" => kwdefaults;
                    "__annotations__" => annotations;
                });
            },
        )
    }
}

fn wrap<'py>(wrapped: &Obj<'py>, module: &Obj<'py>, checks_self: bool) -> PyResult<Obj<'py>> {
    let py = wrapped.py();
    let attribute = |name: &str| wrapped.getattr(name).map(Field::new);
    let function = Function {
        vectorcall,
        dict: Field::new(PyDict::new(py).into_any()),
        weak_references: Cell::new(std::ptr::null_mut()),
        wrapped: wrapped.clone().unbind(),
        checks_self,
        name: attribute("__name__")?,
        qualname: attribute("__qualname__")?,
        module: Field::new(module.clone()),
        doc: attribute("__doc__")?,
        parameters: Field::none(py),
    };
    // SAFETY: the type for this layout.
    unsafe { Instance::create(&FUNCTION.bind(py), function) }
}

/// Wraps the methods that a class defines, except for those that are slots.
pub fn wrap_methods(class: &Bound<'_, PyType>) -> PyResult<()> {
    let py = class.py();
    let module = class.getattr(intern!(py, "__module__"))?;
    // SAFETY: a static type of ours, whose dictionary nobody has seen yet.
    unsafe {
        let ptr = class.as_ptr().cast::<ffi::PyTypeObject>();
        let dict: Obj<'_> = Bound::from_borrowed_ptr(py, (*ptr).tp_dict);
        let dict = dict.cast::<PyDict>()?;
        for (name, value) in dict.copy()? {
            if ffi::Py_TYPE(value.as_ptr()) == &raw mut ffi::PyMethodDescr_Type {
                // Functions that take any number of arguments are called in another way.
                let signature = value.getattr(intern!(py, "__text_signature__"))?;
                let checks_self = !signature.str()?.to_str()?.contains("*args");
                dict.set_item(name, wrap(&value, &module, checks_self)?)?;
            }
        }
        ffi::PyType_Modified(ptr);
    }
    Ok(())
}

/// Wraps the functions that a module defines.
pub fn wrap_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let name = module.getattr(intern!(module.py(), "__name__"))?;
    let dict = module.dict();
    for (key, value) in dict.copy()? {
        if value.is_instance_of::<PyCFunction>()
            && value
                .getattr(intern!(module.py(), "__module__"))?
                .eq(&name)?
        {
            dict.set_item(key, wrap(&value, &name, false)?)?;
        }
    }
    Ok(())
}
