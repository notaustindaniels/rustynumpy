//! How a compiled module is described: a list of names, each with a function, a constant, a type or
//! a placeholder, and the code that turns the list into a module.
//!
//! ```ignore
//! pub static MODULE: Module = Module::new(c"numpy.fft._pocketfft_umath", &[ENTRIES]);
//! static ENTRIES: &[Entry] = &[
//!     function(Method::fastcall(c"where", where_)),
//!     class(c"flatiter", &FLATITER),
//!     int(c"BUFSIZE", 8192),
//!     missing_ufunc(c"fft", 2, 1),       // until it is ported
//! ];
//! ```

use std::ffi::{CStr, c_int, c_void};
use std::ptr;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use pyo3::exceptions::{PyImportError, PySystemError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyModule, PyString};
use rustynumpy_core::ufunc::UFunc;

use super::placeholder;
use crate::runtime::types::StaticType;
use crate::runtime::{self, Method, Object};

/// A name in a module.
pub struct Entry {
    name: &'static CStr,
    make: Make,
}

enum Make {
    Function(Method),
    Class(&'static StaticType),
    Object(for<'py> fn(Python<'py>) -> PyResult<Object<'py>>),
    Int(i64),
    Float(f64),
    Text(&'static str),
    Alias(&'static str),
    Import(&'static str, &'static str),
    Ufunc(&'static LazyLock<UFunc>),
    MissingFunction,
    MissingUfunc(usize, usize),
    MissingClass(placeholder::Class),
    MissingObject,
}

/// A function of the module.
pub const fn function(method: Method) -> Entry {
    Entry { name: method.name(), make: Make::Function(method) }
}
/// A type.
pub const fn class(name: &'static CStr, class: &'static StaticType) -> Entry {
    Entry { name, make: Make::Class(class) }
}
/// A ufunc of NumPy's table.
pub const fn ufunc(name: &'static CStr, ufunc: &'static LazyLock<UFunc>) -> Entry {
    Entry { name, make: Make::Ufunc(ufunc) }
}
/// Any object, made when the module starts.
pub const fn object(
    name: &'static CStr,
    make: for<'py> fn(Python<'py>) -> PyResult<Object<'py>>,
) -> Entry {
    Entry { name, make: Make::Object(make) }
}
pub const fn int(name: &'static CStr, value: i64) -> Entry {
    Entry { name, make: Make::Int(value) }
}
pub const fn float(name: &'static CStr, value: f64) -> Entry {
    Entry { name, make: Make::Float(value) }
}
pub const fn text(name: &'static CStr, value: &'static str) -> Entry {
    Entry { name, make: Make::Text(value) }
}
/// Another name for an entry further up.
pub const fn alias(name: &'static CStr, of: &'static str) -> Entry {
    Entry { name, make: Make::Alias(of) }
}
/// An attribute of a Python module, or with an empty `attr` the module itself.
pub const fn import(name: &'static CStr, module: &'static str, attr: &'static str) -> Entry {
    Entry { name, make: Make::Import(module, attr) }
}
/// A function that is not ported: calling it raises `NotImplementedError`.
pub const fn missing_function(name: &'static CStr) -> Entry {
    Entry { name, make: Make::MissingFunction }
}
/// A ufunc that is not ported, with its number of inputs and outputs.
pub const fn missing_ufunc(name: &'static CStr, nin: usize, nout: usize) -> Entry {
    Entry { name, make: Make::MissingUfunc(nin, nout) }
}
/// A type that is not ported: creating an instance raises `NotImplementedError`. `full_name` is its
/// name with the module it claims to be from.
pub const fn missing_class(name: &'static CStr, full_name: &'static CStr) -> Entry {
    Entry { name, make: Make::MissingClass(placeholder::Class::new(full_name)) }
}
/// Any other object that is not ported: using it raises `NotImplementedError`.
pub const fn missing_object(name: &'static CStr) -> Entry {
    Entry { name, make: Make::MissingObject }
}

impl Entry {
    /// The entry further up from which a [`missing_class`] derives, or `"module:name"`.
    pub const fn base(mut self, name: &'static str) -> Entry {
        if let Make::MissingClass(class) = &mut self.make {
            class.base = Some(name);
        }
        self
    }
    /// The metaclass of a [`missing_class`].
    pub const fn metaclass(mut self, metaclass: &'static StaticType) -> Entry {
        if let Make::MissingClass(class) = &mut self.make {
            class.metaclass = Some(metaclass);
        }
        self
    }
    /// Python code can derive from this [`missing_class`].
    pub const fn subclassable(mut self) -> Entry {
        if let Make::MissingClass(class) = &mut self.make {
            class.subclassable = true;
        }
        self
    }

    /// Attributes and methods of a [`missing_class`] that Python code looks at when it is imported.
    pub const fn attributes(mut self, names: &'static [&'static CStr]) -> Entry {
        if let Make::MissingClass(class) = &mut self.make {
            class.attributes = names;
        }
        self
    }

    fn make<'py>(&self, module: &Bound<'py, PyModule>) -> PyResult<Object<'py>> {
        let py = module.py();
        let qualified = || -> PyResult<Bound<'py, PyString>> {
            let name = self.name.to_string_lossy();
            Ok(PyString::new(py, &format!("{}.{name}", module.name()?)))
        };
        match &self.make {
            Make::Function(method) => new_function(method, module.as_any(), &module.name()?),
            Make::Class(class) => Ok(class.get(py)?.into_any()),
            Make::Object(make) => make(py),
            Make::Ufunc(ufunc) => crate::ufunc::object(py, ufunc).cloned(),
            Make::Int(value) => Ok(value.into_pyobject(py)?.into_any()),
            Make::Float(value) => Ok(PyFloat::new(py, *value).into_any()),
            Make::Text(value) => Ok(PyString::new(py, value).into_any()),
            Make::Alias(of) => module.getattr(*of),
            Make::Import(from, "") => Ok(py.import(*from)?.into_any()),
            Make::Import(from, attr) => py.import(*from)?.getattr(*attr),
            Make::MissingFunction => {
                placeholder::function(self.name, qualified()?, &module.name()?)
            }
            Make::MissingUfunc(nin, nout) => {
                let (name, qualified) = (self.name.to_string_lossy(), qualified()?);
                crate::ufunc::placeholder(py, &name, &qualified.to_string_lossy(), *nin, *nout)
            }
            Make::MissingClass(class) => class.make(module, qualified()?),
            Make::MissingObject => placeholder::object(qualified()?),
        }
    }
}

/// A built-in function with `slf` as its first argument. `module` becomes its `__module__`.
pub fn new_function<'py>(
    method: &Method,
    slf: &Object<'py>,
    module: &Bound<'py, PyString>,
) -> PyResult<Object<'py>> {
    // The function keeps a pointer to its definition, and `add_docstring` writes to it.
    let definition = Box::leak(Box::new(method.raw()));
    // SAFETY: a definition that lives forever, and live objects.
    unsafe {
        let made = ffi::PyCFunction_NewEx(definition, slf.as_ptr(), module.as_ptr());
        Bound::from_owned_ptr_or_err(slf.py(), made)
    }
}

/// A compiled module.
pub struct Module {
    name: &'static CStr,
    doc: Option<&'static CStr>,
    entries: &'static [&'static [Entry]],
    before: Option<fn(Python<'_>) -> PyResult<()>>,
    after: Option<for<'a, 'py> fn(&'a Bound<'py, PyModule>) -> PyResult<()>>,
    once: bool,
    loaded: AtomicBool,
    definition: AtomicPtr<ffi::PyModuleDef>,
}

impl Module {
    /// A module with its full name and lists of entries, which are added in order.
    pub const fn new(name: &'static CStr, entries: &'static [&'static [Entry]]) -> Module {
        Module {
            name,
            doc: None,
            entries,
            before: None,
            after: None,
            once: false,
            loaded: AtomicBool::new(false),
            definition: AtomicPtr::new(ptr::null_mut()),
        }
    }
    pub const fn doc(mut self, doc: &'static CStr) -> Module {
        self.doc = Some(doc);
        self
    }
    /// Run `function` before any entry is made.
    pub const fn before(mut self, function: fn(Python<'_>) -> PyResult<()>) -> Module {
        self.before = Some(function);
        self
    }
    /// Run `function` after all entries were added.
    pub const fn after(
        mut self,
        function: for<'a, 'py> fn(&'a Bound<'py, PyModule>) -> PyResult<()>,
    ) -> Module {
        self.after = Some(function);
        self
    }
    /// Refuse to make the module a second time, like the modules of NumPy that are written in C.
    pub const fn once_per_process(mut self) -> Module {
        self.once = true;
        self
    }

    /// Fill in a new module object.
    fn start(&self, module: &Bound<'_, PyModule>) -> PyResult<()> {
        // As in NumPy the first attempt counts, even if it fails.
        if self.once && self.loaded.swap(true, Ordering::AcqRel) {
            return Err(PyImportError::new_err("cannot load module more than once per process"));
        }
        runtime::install(module.py())?;
        if let Some(before) = self.before {
            before(module.py())?;
        }
        for entry in self.entries.iter().copied().flatten() {
            let name = PyString::intern(module.py(), &entry.name.to_string_lossy());
            module.setattr(name, entry.make(module)?)?;
        }
        match self.after {
            Some(after) => after(module),
            None => Ok(()),
        }
    }

    /// The body of `PyInit_name`: tells Python how to make the module.
    ///
    /// # Safety
    /// `exec` must be a `Py_mod_exec` function, and the thread must be attached.
    pub unsafe fn init(
        &'static self,
        exec: unsafe extern "C" fn(*mut ffi::PyObject) -> c_int,
    ) -> *mut ffi::PyObject {
        let mut definition = self.definition.load(Ordering::Acquire);
        if definition.is_null() {
            let slot = |slot, value| ffi::PyModuleDef_Slot { slot, value };
            let slots = vec![
                slot(ffi::Py_mod_exec, exec as *mut c_void),
                #[cfg(Py_3_12)]
                slot(
                    ffi::Py_mod_multiple_interpreters,
                    ffi::Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED,
                ),
                #[cfg(Py_3_13)]
                slot(ffi::Py_mod_gil, ffi::Py_MOD_GIL_USED),
                ffi::PyModuleDef_Slot::default(),
            ];
            definition = Box::into_raw(Box::new(ffi::PyModuleDef {
                m_base: ffi::PyModuleDef_HEAD_INIT,
                m_name: self.name.as_ptr(),
                m_doc: self.doc.map_or(ptr::null(), CStr::as_ptr),
                m_size: 0,
                m_methods: ptr::null_mut(),
                m_slots: Box::leak(slots.into_boxed_slice()).as_mut_ptr(),
                m_traverse: None,
                m_clear: None,
                m_free: None,
            }));
            self.definition.store(definition, Ordering::Release);
        }
        // SAFETY: the definition is complete and lives forever.
        unsafe { ffi::PyModuleDef_Init(definition) }
    }

    /// The body of the `Py_mod_exec` function.
    ///
    /// # Safety
    /// To be called by Python only.
    pub unsafe fn exec(&self, module: *mut ffi::PyObject) -> c_int {
        unsafe {
            runtime::ffi_call(|py| {
                let module = runtime::call::borrow(py, &module)
                    .cast::<PyModule>()
                    .map_err(|_| PySystemError::new_err("the module is no module object"))?;
                self.start(module)
            })
        }
    }
}

/// Export the function that Python looks for in a compiled module, for each `name => module`.
macro_rules! export_modules {
    ($($init:ident => $module:expr;)*) => {$(
        /// What Python calls to load the module.
        ///
        /// # Safety
        /// To be called by Python only.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $init() -> *mut ::pyo3::ffi::PyObject {
            unsafe extern "C" fn exec(module: *mut ::pyo3::ffi::PyObject) -> ::std::ffi::c_int {
                unsafe { $module.exec(module) }
            }
            unsafe { $module.init(exec) }
        }
    )*};
}
pub(crate) use export_modules;
