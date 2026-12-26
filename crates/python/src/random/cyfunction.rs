//! Functions as Cython makes them: the type, and how arguments are read (`random/*.pyx`, with the
//! parts of Cython's runtime that they are compiled to).
//!
//! A function is described by a [`Function`] with its parameters written as in Python, and by the
//! [`Scope`] it is defined in. [`Scope::object`] makes the Python object. Its body receives a
//! [`Call`] with one value for each parameter, `None` in the sense of Rust standing for a parameter
//! that was not given.

use std::cell::Cell;
use std::ffi::c_int;
use std::mem::offset_of;
use std::ptr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyString, PyTuple};
use rustynumpy_core::warnings::Category;

use super::cell::ObjectCell;
use super::docs::Docs;
use crate::runtime::call::vectorcall_of;
use crate::runtime::types::{Visit, data_unchecked, new_instance, vectorcall_call};
use crate::runtime::{
    Args, Object, Payload, Property, Slot, StaticType, TypeBuilder, slot, warnings,
};

/// The most parameters a function has, without `self`.
const MAX_PARAMETERS: usize = 6;

/// What runs for a call. The first argument is `self`, or the function itself outside of classes.
pub type Body = for<'a, 'py> fn(&'a Object<'py>, &Call<'a, 'py>) -> PyResult<Object<'py>>;

/// A function or method.
pub struct Function {
    name: &'static str,
    parameters: Parameters,
    body: Body,
}

/// Parameters without `self`, written as in a `def` statement.
pub struct Parameters {
    text: &'static str,
    parsed: PyOnceLock<Signature>,
}

struct Signature {
    /// Interned, so that most comparisons are those of addresses.
    names: Vec<Py<PyString>>,
    /// The text of the default value for parameters that have one.
    defaults: Vec<Option<&'static str>>,
    /// How many parameters can be given by position, and how many have to be given.
    positional: usize,
    required: usize,
    /// `*args`, `**kwargs`
    star: bool,
    keywords: bool,
}

/// The arguments of a call.
pub struct Call<'a, 'py> {
    py: Python<'py>,
    values: [Option<&'a Object<'py>>; MAX_PARAMETERS],
    /// The arguments as they were given, without `self`, for `*args` and `**kwargs`.
    pub positional: &'a [Object<'py>],
    pub keywords: Option<Args<'a, 'py>>,
}

impl<'a, 'py> Call<'a, 'py> {
    pub fn py(&self) -> Python<'py> {
        self.py
    }
    /// The value of parameter `i`, if it was given.
    #[inline]
    pub fn get(&self, i: usize) -> Option<&'a Object<'py>> {
        self.values[i]
    }
    /// The value of a parameter that has no default.
    #[inline]
    pub fn required(&self, i: usize) -> &'a Object<'py> {
        match self.values[i] {
            Some(value) => value,
            None => unreachable!("a call without this argument is refused"),
        }
    }
    /// The value of a parameter whose default is `None`: no value for `None`.
    #[inline]
    pub fn given(&self, i: usize) -> Option<&'a Object<'py>> {
        self.values[i].filter(|value| !value.is_none())
    }
    /// The truth of a parameter.
    pub fn truth(&self, i: usize, default: bool) -> PyResult<bool> {
        self.values[i].map_or(Ok(default), |value| value.is_truthy())
    }
}

impl Function {
    pub const fn new(name: &'static str, parameters: &'static str, body: Body) -> Function {
        Function { name, parameters: Parameters::new(parameters), body }
    }
}

impl Parameters {
    pub const fn new(text: &'static str) -> Parameters {
        Parameters { text, parsed: PyOnceLock::new() }
    }

    fn parsed(&self, py: Python<'_>) -> &Signature {
        self.parsed.get_or_init(py, || Signature::parse(py, self.text))
    }

    /// Read the arguments of a `tp_init` and run `body` with them.
    pub fn init<'py, R>(
        &self,
        args: &Object<'py>,
        kwargs: Option<&Object<'py>>,
        body: impl FnOnce(&Call<'_, 'py>) -> PyResult<R>,
    ) -> PyResult<R> {
        let py = args.py();
        let positional: Vec<_> = args.cast::<PyTuple>()?.iter().collect();
        let keywords: Vec<_> = match kwargs {
            Some(kwargs) => kwargs.cast::<PyDict>()?.iter().collect(),
            None => Vec::new(),
        };
        let keywords = keywords.iter().map(|(name, value)| (name, value));
        let values = self.parsed(py).bind("__init__", &positional, keywords)?;
        body(&Call { py, values, positional: &positional, keywords: None })
    }
}

impl Signature {
    fn parse(py: Python<'_>, text: &'static str) -> Signature {
        let mut made = Signature {
            names: Vec::new(),
            defaults: Vec::new(),
            positional: 0,
            required: 0,
            star: false,
            keywords: false,
        };
        let mut keyword_only = false;
        for part in text.split(", ").filter(|part| !part.is_empty()) {
            if part == "*" {
                keyword_only = true;
                continue;
            }
            if part == "*args" || part == "**kwargs" {
                *(if part == "*args" { &mut made.star } else { &mut made.keywords }) = true;
                continue;
            }
            let (name, default) = match part.split_once('=') {
                Some((name, default)) => (name, Some(default)),
                None => (part, None),
            };
            made.names.push(PyString::intern(py, name).unbind());
            made.defaults.push(default);
            made.positional += !keyword_only as usize;
            made.required += default.is_none() as usize;
        }
        made
    }

    /// Bring the arguments into the order of the parameters.
    fn bind<'a, 'py: 'a>(
        &self,
        function: &str,
        positional: &'a [Object<'py>],
        keywords: impl Iterator<Item = (&'a Object<'py>, &'a Object<'py>)>,
    ) -> PyResult<[Option<&'a Object<'py>>; MAX_PARAMETERS]> {
        let mut values = [None; MAX_PARAMETERS];
        if positional.len() > self.positional && !self.star {
            return Err(self.wrong_count(function, positional.len()));
        }
        for (value, given) in values.iter_mut().zip(positional.iter().take(self.positional)) {
            *value = Some(given);
        }
        if self.keywords {
            return Ok(values);
        }
        for (name, value) in keywords {
            let Some(i) = self.find(function, name)? else {
                let shown = name.str()?;
                return Err(PyTypeError::new_err(format!(
                    "{function}() got an unexpected keyword argument '{}'",
                    shown.to_string_lossy()
                )));
            };
            if values[i].replace(value).is_some() {
                let shown = name.str()?;
                return Err(PyTypeError::new_err(format!(
                    "{function}() got multiple values for keyword argument '{}'",
                    shown.to_string_lossy()
                )));
            }
        }
        match values[..self.required].iter().position(Option::is_none) {
            Some(missing) => Err(self.wrong_count(function, missing)),
            None => Ok(values),
        }
    }

    fn find(&self, function: &str, name: &Object<'_>) -> PyResult<Option<usize>> {
        if let Some(i) = self.names.iter().position(|known| known.is(name)) {
            return Ok(Some(i));
        }
        if !name.is_instance_of::<PyString>() {
            let message = format!("{function}() keywords must be strings");
            return Err(PyTypeError::new_err(message));
        }
        for (i, known) in self.names.iter().enumerate() {
            if name.eq(known)? {
                return Ok(Some(i));
            }
        }
        Ok(None)
    }

    #[cold]
    fn wrong_count(&self, function: &str, given: usize) -> PyErr {
        let (word, count) = if self.required == self.positional {
            ("exactly", self.positional)
        } else if given < self.required {
            ("at least", self.required)
        } else {
            ("at most", self.positional)
        };
        let plural = if count == 1 { "" } else { "s" };
        PyTypeError::new_err(format!(
            "{function}() takes {word} {count} positional argument{plural} ({given} given)"
        ))
    }

    /// `__defaults__` or, for `keyword_only`, the names and values of `__kwdefaults__`.
    fn default_values<'py>(
        &self,
        py: Python<'py>,
        keyword_only: bool,
    ) -> PyResult<Vec<(Bound<'py, PyString>, Object<'py>)>> {
        let range =
            if keyword_only { self.positional..self.names.len() } else { 0..self.positional };
        range
            .filter_map(|i| self.defaults[i].map(|text| (self.names[i].bind(py).clone(), text)))
            .map(|(name, text)| Ok((name, default_value(py, text)?)))
            .collect()
    }
}

/// The value of a default written as in Python.
fn default_value<'py>(py: Python<'py>, text: &'static str) -> PyResult<Object<'py>> {
    let number = |text: &str| PyValueError::new_err(format!("not a default value: {text}"));
    Ok(match text {
        "None" => py.None().into_bound(py),
        "True" | "False" => (text == "True").into_pyobject(py)?.to_owned().into_any(),
        "()" => PyTuple::empty(py).into_any(),
        "int" => py.get_type::<PyInt>().into_any(),
        _ => {
            if let Some(name) = text.strip_prefix("np.") {
                py.import("numpy")?.getattr(name)?
            } else if let Some(string) = text.strip_prefix('\'') {
                PyString::new(py, string.trim_end_matches('\'')).into_any()
            } else if text.contains(['.', 'e']) {
                PyFloat::new(py, text.parse().map_err(|_| number(text))?).into_any()
            } else {
                text.parse::<i64>().map_err(|_| number(text))?.into_pyobject(py)?.into_any()
            }
        }
    })
}

/// Where functions are defined.
#[derive(Clone, Copy)]
pub struct Scope {
    /// The class around the functions.
    pub class: Option<&'static str>,
    /// The type that `self` must have. Without it `self` is a parameter like others.
    pub owner: Option<&'static StaticType>,
    /// What `__module__` says, which is not always the module the function is in.
    pub module: &'static str,
    /// The .pyx file.
    pub file: &'static str,
    pub docs: &'static Docs,
}

impl Scope {
    /// The Python object for a function.
    pub fn object<'py>(
        &self,
        py: Python<'py>,
        function: &'static Function,
    ) -> PyResult<Object<'py>> {
        let qualname = match self.class {
            Some(class) => format!("{class}.{}", function.name),
            None => function.name.to_owned(),
        };
        let (line, doc) = self.docs.find(&qualname);
        let text = |text: &str| ObjectCell::new(PyString::new(py, text).into_any());
        new_instance(
            py,
            None,
            CyFunction {
                vectorcall: Some(vectorcall_of(call)),
                function,
                scope: *self,
                line,
                weakrefs: Cell::new(ptr::null_mut()),
                dict: Cell::new(ptr::null_mut()),
                module: text(self.module),
                name: text(function.name),
                qualname: text(&qualname),
                doc: doc.map_or(ObjectCell::empty(), text),
                code: ObjectCell::empty(),
                annotations: ObjectCell::empty(),
                defaults: ObjectCell::empty(),
                keyword_defaults: ObjectCell::empty(),
            },
        )
    }

    /// The methods of a class, for the `__dict__` of the type.
    pub fn methods<'a, 'py>(
        &self,
        mut builder: TypeBuilder<'a, 'py>,
        py: Python<'py>,
        functions: &'static [Function],
    ) -> PyResult<TypeBuilder<'a, 'py>> {
        for function in functions {
            builder = builder.attribute(function.name, self.object(py, function)?);
        }
        Ok(builder)
    }
}

/// An instance of `cython_function_or_method`.
struct CyFunction {
    vectorcall: Option<ffi::vectorcallfunc>,
    function: &'static Function,
    scope: Scope,
    line: u32,
    weakrefs: Cell<*mut ffi::PyObject>,
    dict: Cell<*mut ffi::PyObject>,
    module: ObjectCell,
    name: ObjectCell,
    qualname: ObjectCell,
    doc: ObjectCell,
    /// The rest is made when it is asked for.
    code: ObjectCell,
    annotations: ObjectCell,
    defaults: ObjectCell,
    keyword_defaults: ObjectCell,
}

// SAFETY: the type is made with `instances_of`, and `Cell` has the layout of what it holds.
unsafe impl Payload for CyFunction {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &CYFUNCTION;
    const WEAKREFS: Option<usize> = Some(offset_of!(CyFunction, weakrefs));
    const DICT: Option<usize> = Some(offset_of!(CyFunction, dict));
    const VECTORCALL: Option<usize> = Some(offset_of!(CyFunction, vectorcall));
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        self.cells().iter().for_each(|cell| cell.traverse(visit));
    }
    fn clear(&self) {
        self.cells().iter().for_each(|cell| cell.clear());
    }
}

impl CyFunction {
    fn cells(&self) -> [&ObjectCell; 8] {
        [
            &self.module,
            &self.name,
            &self.qualname,
            &self.doc,
            &self.code,
            &self.annotations,
            &self.defaults,
            &self.keyword_defaults,
        ]
    }
}

/// `cython_function_or_method`. Its module is one that Cython makes for types which the extensions
/// of a process share. This type cannot be shared, so it is not to be found there.
pub static CYFUNCTION: StaticType = StaticType::new(|py| {
    // A method called on an instance need not make a bound method first.
    const METHOD_DESCRIPTOR: std::ffi::c_ulong = 1 << 17;
    TypeBuilder::new(c"_cython_3_3_0.cython_function_or_method")
        .instances_of::<CyFunction>()
        .subclassable()
        .not_instantiable()
        .flags(METHOD_DESCRIPTOR)
        .slots(SLOTS)
        .methods(METHODS)
        .properties(PROPERTIES)
        .build(py)
});

// SAFETY: the signature in `Include/cpython/classobject.h`.
unsafe extern "C" {
    fn PyMethod_New(function: *mut ffi::PyObject, slf: *mut ffi::PyObject) -> *mut ffi::PyObject;
}

static SLOTS: &[Slot] = &[
    vectorcall_call(),
    // A property `__module__` would also be what the type itself gives as its module.
    slot::tp_getattro(|slf, name| {
        if name.eq(intern!(slf.py(), "__module__"))? {
            return Ok(this(slf).module.or_none(slf.py()));
        }
        // SAFETY: two valid objects.
        unsafe {
            let value = ffi::PyObject_GenericGetAttr(slf.as_ptr(), name.as_ptr());
            Bound::from_owned_ptr_or_err(slf.py(), value)
        }
    }),
    slot::tp_setattro(|slf, name, value| {
        if name.eq(intern!(slf.py(), "__module__"))? {
            this(slf).module.set(slf.py(), value.cloned());
            return Ok(());
        }
        let value = value.map_or(ptr::null_mut(), |value| value.as_ptr());
        // SAFETY: valid objects; null stands for deleting the attribute.
        match unsafe { ffi::PyObject_GenericSetAttr(slf.as_ptr(), name.as_ptr(), value) } {
            0 => Ok(()),
            _ => Err(PyErr::fetch(slf.py())),
        }
    }),
    slot::tp_repr(|slf| {
        let name = this(slf).qualname.or_none(slf.py());
        let shown = format!("<cyfunction {} at {:p}>", name.str()?.to_string_lossy(), slf.as_ptr());
        Ok(PyString::new(slf.py(), &shown).into_any())
    }),
    slot::tp_descr_get(|slf, object, _| match object {
        // SAFETY: two valid objects.
        Some(object) if !object.is_none() => unsafe {
            let made = PyMethod_New(slf.as_ptr(), object.as_ptr());
            Bound::from_owned_ptr_or_err(slf.py(), made)
        },
        _ => Ok(slf.clone()),
    }),
];

static METHODS: &[crate::runtime::Method] =
    // Functions are pickled by name.
    &[crate::runtime::Method::no_args(c"__reduce__", |slf| {
            Ok(this(slf).qualname.or_none(slf.py()))
        })];

static PROPERTIES: &[Property] = &[
    Property::new(c"func_doc", get_doc, set_doc),
    Property::new(c"__doc__", get_doc, set_doc),
    Property::new(c"func_name", get_name, set_name),
    Property::new(c"__name__", get_name, set_name),
    Property::new(
        c"__qualname__",
        |slf| Ok(this(slf).qualname.or_none(slf.py())),
        |slf, value| {
            this(slf).qualname.set(slf.py(), Some(string(value, "__qualname__")?));
            Ok(())
        },
    ),
    Property::new(c"func_dict", get_dict, set_dict),
    Property::new(c"__dict__", get_dict, set_dict),
    Property::read_only(c"func_globals", get_globals),
    Property::read_only(c"__globals__", get_globals),
    Property::read_only(c"func_closure", |slf| Ok(slf.py().None().into_bound(slf.py()))),
    Property::read_only(c"__closure__", |slf| Ok(slf.py().None().into_bound(slf.py()))),
    Property::read_only(c"func_code", get_code),
    Property::read_only(c"__code__", get_code),
    Property::new(c"func_defaults", get_defaults, set_defaults),
    Property::new(c"__defaults__", get_defaults, set_defaults),
    Property::new(
        c"__kwdefaults__",
        |slf| {
            let (py, this) = (slf.py(), this(slf));
            if let Some(known) = this.keyword_defaults.get(py) {
                return Ok(known);
            }
            let values = this.function.parameters.parsed(py).default_values(py, true)?;
            let made = PyDict::new(py);
            for (name, value) in &values {
                made.set_item(name, value)?;
            }
            let made = if values.is_empty() { py.None().into_bound(py) } else { made.into_any() };
            this.keyword_defaults.set(py, Some(made.clone()));
            Ok(made)
        },
        |slf, value| {
            let value =
                or_none::<PyDict>(slf, value, "__kwdefaults__ must be set to a dict object")?;
            no_effect(slf.py(), "__kwdefaults__")?;
            this(slf).keyword_defaults.set(slf.py(), Some(value));
            Ok(())
        },
    ),
    Property::new(
        c"__annotations__",
        |slf| {
            let (py, this) = (slf.py(), this(slf));
            if let Some(known) = this.annotations.get(py) {
                return Ok(known);
            }
            let made = PyDict::new(py).into_any();
            this.annotations.set(py, Some(made.clone()));
            Ok(made)
        },
        |slf, value| {
            let value =
                or_none::<PyDict>(slf, value, "__annotations__ must be set to a dict object")?;
            this(slf).annotations.set(slf.py(), Some(value).filter(|value| !value.is_none()));
            Ok(())
        },
    ),
];

fn this<'a>(slf: &'a Object<'_>) -> &'a CyFunction {
    // SAFETY: Python checks the type of `self`.
    unsafe { data_unchecked(slf) }
}

/// The object that an attribute is set to, which has to be a `T` or `None`. Deleting it stands for
/// `None`.
fn or_none<'py, T: pyo3::type_object::PyTypeCheck>(
    slf: &Object<'py>,
    value: Option<&Object<'py>>,
    message: &'static str,
) -> PyResult<Object<'py>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(slf.py().None().into_bound(slf.py()));
    };
    if T::type_check(value) { Ok(value.clone()) } else { Err(PyTypeError::new_err(message)) }
}

fn string<'py>(value: Option<&Object<'py>>, attribute: &str) -> PyResult<Object<'py>> {
    value
        .filter(|value| value.is_instance_of::<PyString>())
        .cloned()
        .ok_or_else(|| PyTypeError::new_err(format!("{attribute} must be set to a string object")))
}

fn no_effect(py: Python<'_>, attribute: &str) -> PyResult<()> {
    let message = format!(
        "changes to cyfunction.{attribute} will not currently affect the values used in function calls"
    );
    warnings::warn(py, Category::Runtime, &message)
}

fn get_doc<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(this(slf).doc.or_none(slf.py()))
}

fn set_doc<'py>(slf: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    this(slf).doc.set(slf.py(), value.cloned());
    Ok(())
}

fn get_name<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(this(slf).name.or_none(slf.py()))
}

fn set_name<'py>(slf: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    this(slf).name.set(slf.py(), Some(string(value, "__name__")?));
    Ok(())
}

fn get_dict<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: the type has a `tp_dictoffset`.
    unsafe {
        let dict = ffi::PyObject_GenericGetDict(slf.as_ptr(), ptr::null_mut());
        Bound::from_owned_ptr_or_err(slf.py(), dict)
    }
}

fn set_dict<'py>(slf: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    let value = value.map_or(ptr::null_mut(), |value| value.as_ptr());
    // SAFETY: as above; null stands for deleting the attribute.
    let failed: c_int =
        unsafe { ffi::PyObject_GenericSetDict(slf.as_ptr(), value, ptr::null_mut()) };
    if failed < 0 { Err(PyErr::fetch(slf.py())) } else { Ok(()) }
}

/// The names of the module that the function is defined in.
fn get_globals<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let module = this(slf).scope.file.trim_end_matches(".pyx").replace('/', ".");
    Ok(slf.py().import(module)?.dict().into_any())
}

/// A code object that describes the parameters, for `inspect` and the like. It cannot run.
fn get_code<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let (py, this) = (slf.py(), this(slf));
    if let Some(known) = this.code.get(py) {
        return Ok(known);
    }
    let signature = this.function.parameters.parsed(py);
    let slf_name = this.scope.owner.map(|_| intern!(py, "self").clone());
    let positional = signature.positional + slf_name.is_some() as usize;
    let names = slf_name
        .into_iter()
        .chain(signature.names.iter().map(|name| name.bind(py).clone()))
        .chain(signature.star.then(|| intern!(py, "args").clone()))
        .chain(signature.keywords.then(|| intern!(py, "kwargs").clone()));
    let names = PyTuple::new(py, names.collect::<Vec<_>>())?;
    let mut flags = ffi::CO_OPTIMIZED | ffi::CO_NEWLOCALS;
    flags |= if signature.star { ffi::CO_VARARGS } else { 0 };
    flags |= if signature.keywords { ffi::CO_VARKEYWORDS } else { 0 };
    let empty = py.import("builtins")?.call_method1("compile", ("", this.scope.file, "exec"))?;
    let fields = PyDict::new(py);
    fields.set_item("co_name", this.function.name)?;
    fields.set_item("co_qualname", this.function.name)?;
    fields.set_item("co_argcount", positional)?;
    fields.set_item("co_kwonlyargcount", signature.names.len() - signature.positional)?;
    fields.set_item("co_nlocals", names.len())?;
    fields.set_item("co_varnames", names)?;
    fields.set_item("co_flags", flags)?;
    fields.set_item("co_firstlineno", this.line)?;
    let code = empty.call_method("replace", (), Some(&fields))?;
    this.code.set(py, Some(code.clone()));
    Ok(code)
}

fn get_defaults<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let (py, this) = (slf.py(), this(slf));
    if let Some(known) = this.defaults.get(py) {
        return Ok(known);
    }
    let values = this.function.parameters.parsed(py).default_values(py, false)?;
    let made = match values.is_empty() {
        true => py.None().into_bound(py),
        false => PyTuple::new(py, values.into_iter().map(|(_, value)| value))?.into_any(),
    };
    this.defaults.set(py, Some(made.clone()));
    Ok(made)
}

fn set_defaults<'py>(slf: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    let value = or_none::<PyTuple>(slf, value, "__defaults__ must be set to a tuple object")?;
    no_effect(slf.py(), "__defaults__")?;
    this(slf).defaults.set(slf.py(), Some(value));
    Ok(())
}

/// The vectorcall of a function.
fn call<'py>(callable: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let this = this(callable);
    let (function, py) = (this.function, args.py());
    let mut positional = args.positional();
    let mut slf = callable;
    if let Some(class) = this.scope.owner {
        let Some((first, rest)) = positional.split_first() else {
            return Err(PyTypeError::new_err(format!("{}() needs an argument", function.name)));
        };
        if !class.is_instance(first) {
            return Err(wrong_self(py, function.name, class, first));
        }
        (slf, positional) = (first, rest);
    } else if function.parameters.text.is_empty() {
        if !positional.is_empty() {
            return Err(PyTypeError::new_err(format!(
                "{}() takes no arguments ({} given)",
                function.name,
                positional.len()
            )));
        }
        if !args.keyword_values().is_empty() {
            let message = format!("{}() takes no keyword arguments", function.name);
            return Err(PyTypeError::new_err(message));
        }
    }
    let signature = function.parameters.parsed(py);
    let values = signature.bind(function.name, positional, args.keywords())?;
    (function.body)(slf, &Call { py, values, positional, keywords: Some(args) })
}

/// Cython does not look at the type and would go on with memory that is something else.
#[cold]
fn wrong_self(py: Python<'_>, name: &str, class: &StaticType, given: &Object<'_>) -> PyErr {
    let shown = || -> PyResult<String> {
        let class = class.get(py)?.fully_qualified_name()?;
        let given = given.get_type().fully_qualified_name()?;
        Ok(format!("descriptor '{name}' for '{class}' objects doesn't apply to a '{given}' object"))
    };
    match shown() {
        Ok(message) => PyTypeError::new_err(message),
        Err(error) => error,
    }
}
