//! Argument parsing, a port of `npy_argparse.c`.

use crate::prelude::*;
use pyo3::exceptions::PyTypeError;
use pyo3::types::PyDict;
use std::ffi::{CString, c_char};
use std::ptr::{null, null_mut};

/// No function has more parameters than this.
const MAX_PARAMETERS: usize = 14;

/// The arguments of a call as the vectorcall protocol delivers them.
#[derive(Clone, Copy)]
pub struct Args<'a, 'py> {
    pub(crate) py: Python<'py>,
    /// Positional arguments.
    pub positional: &'a [Obj<'py>],
    /// Values of the keyword arguments.
    pub values: &'a [Obj<'py>],
    /// Names of the keyword arguments, in the same order.
    pub names: &'a [Obj<'py>],
}

/// Views `len` object pointers as `Bound`s.
///
/// # Safety
/// The pointers must be valid, non-null and stay alive for `'a`.
unsafe fn as_bounds<'a, 'py>(ptr: *const *mut ffi::PyObject, len: usize) -> &'a [Obj<'py>] {
    const { assert!(size_of::<Obj<'static>>() == size_of::<*mut ffi::PyObject>()) };
    if len == 0 {
        return &[];
    }
    // SAFETY: `Bound` is a transparent wrapper around a non-null object pointer
    // (`Bound::ref_from_ptr` relies on the same thing).
    unsafe { std::slice::from_raw_parts(ptr.cast(), len) }
}

impl<'a, 'py> Args<'a, 'py> {
    /// Wraps the arguments of a `METH_FASTCALL | METH_KEYWORDS` function.
    ///
    /// # Safety
    /// The arguments must follow that calling convention.
    pub unsafe fn from_fastcall(
        py: Python<'py>,
        args: *const *mut ffi::PyObject,
        nargs: isize,
        names: *mut ffi::PyObject,
    ) -> Args<'a, 'py> {
        let n = nargs as usize;
        // SAFETY: the convention puts keyword values right after the positional
        // ones and their names in a tuple.
        unsafe {
            let (names, nkw) = if names.is_null() {
                (&[][..], 0)
            } else {
                let nkw = ffi::PyTuple_GET_SIZE(names) as usize;
                let items = (*names.cast::<ffi::PyTupleObject>()).ob_item.as_ptr();
                (as_bounds(items, nkw), nkw)
            };
            let all = as_bounds(args, n + nkw);
            Args {
                py,
                positional: &all[..n],
                values: &all[n..],
                names,
            }
        }
    }

    pub fn from_slice(py: Python<'py>, positional: &'a [Obj<'py>]) -> Args<'a, 'py> {
        Args {
            py,
            positional,
            values: &[],
            names: &[],
        }
    }

    #[inline]
    pub fn py(&self) -> Python<'py> {
        self.py
    }

    pub fn is_empty(&self) -> bool {
        self.positional.is_empty() && self.values.is_empty()
    }

    pub fn has_keywords(&self) -> bool {
        !self.values.is_empty()
    }

    /// Keyword arguments as `(name, value)` pairs.
    pub fn keywords(&self) -> impl Iterator<Item = (&'a Obj<'py>, &'a Obj<'py>)> + use<'a, 'py> {
        self.names.iter().zip(self.values)
    }

    /// The value of one keyword argument.
    pub fn keyword(&self, name: &str) -> Option<&'a Obj<'py>> {
        self.keywords()
            .find(|(key, _)| is_named(key, name))
            .map(|(_, value)| value)
    }

    pub fn positional_tuple(&self) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(self.py, self.positional)
    }

    /// The keyword arguments as a dict, or `None` when there are none.
    pub fn keyword_dict(&self) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.names.is_empty() {
            return Ok(None);
        }
        let dict = PyDict::new(self.py);
        for (name, value) in self.keywords() {
            dict.set_item(name, value)?;
        }
        Ok(Some(dict))
    }

    /// Matches arguments to parameters.
    ///
    /// `spec` lists the parameters in order. A plain name is required, `|name`
    /// is optional and `$name` keyword-only; an empty name (`""` or `"|"`) can
    /// only be passed by position. Parameters that were not given are `None`.
    ///
    /// ```ignore
    /// let [indices, axis, out, mode] = args.parse("take", ["indices", "|axis", "|out", "|mode"])?;
    /// ```
    /// Required parameters are always `Some`; see [`Args::parse_required`] to
    /// get them without unwrapping.
    #[inline]
    pub fn parse<const N: usize>(
        &self,
        func: &str,
        spec: [&str; N],
    ) -> PyResult<[Option<&'a Obj<'py>>; N]> {
        if self.are_first_of(&spec) {
            return Ok(std::array::from_fn(|i| self.positional.get(i)));
        }
        let mut out = [None; N];
        self.parse_into(func, &spec, &mut out)?;
        Ok(out)
    }

    /// Whether all arguments are positional, and enough but not too many: then there is nothing
    /// to match. Inline, since most of it is known when the call is compiled.
    #[inline(always)]
    fn are_first_of(&self, spec: &[&str]) -> bool {
        let given = self.positional.len();
        self.values.is_empty()
            && given <= spec.len()
            && spec[..given].iter().all(|name| !name.starts_with('$'))
            && spec[given..]
                .iter()
                .all(|name| name.starts_with(['|', '$']))
    }

    /// Like [`Args::parse`], with a function that converts the arguments. It runs
    /// before missing arguments are reported, which is the order in NumPy.
    pub fn parse_with<T, const N: usize>(
        &self,
        func: &str,
        spec: [&str; N],
        convert: impl FnOnce([Option<&'a Obj<'py>>; N]) -> PyResult<T>,
    ) -> PyResult<T> {
        if self.are_first_of(&spec) {
            return convert(std::array::from_fn(|i| self.positional.get(i)));
        }
        let mut out = [None; N];
        let nrequired = self.match_names(func, &spec, &mut out)?;
        let converted = convert(out)?;
        self.check_missing(func, &spec, &out[..nrequired])?;
        Ok(converted)
    }

    /// Like [`Args::parse`], with the first `R` parameters required and
    /// returned as plain references.
    #[inline]
    pub fn parse_required<const R: usize, const N: usize>(
        &self,
        func: &str,
        required: [&str; R],
        optional: [&str; N],
    ) -> PyResult<([&'a Obj<'py>; R], [Option<&'a Obj<'py>>; N])> {
        if let Some((first, positional)) = self.positional.split_first_chunk()
            && (Args {
                positional,
                ..*self
            })
            .are_first_of(&optional)
        {
            return Ok((first.each_ref(), std::array::from_fn(|i| positional.get(i))));
        }
        self.match_required(func, required, optional)
    }

    fn match_required<const R: usize, const N: usize>(
        &self,
        func: &str,
        required: [&str; R],
        optional: [&str; N],
    ) -> PyResult<([&'a Obj<'py>; R], [Option<&'a Obj<'py>>; N])> {
        const { assert!(R + N <= MAX_PARAMETERS) };
        let mut spec = [""; MAX_PARAMETERS];
        spec[..R].copy_from_slice(&required);
        spec[R..R + N].copy_from_slice(&optional);
        let mut out = [None; MAX_PARAMETERS];
        self.parse_into(func, &spec[..R + N], &mut out[..R + N])?;
        Ok((
            std::array::from_fn(|i| out[i].expect("required parameters were checked")),
            std::array::from_fn(|i| out[R + i]),
        ))
    }

    /// The optional keyword arguments of functions that treat positional ones in
    /// their own way (`NpyArg_ParseKeywords`), converted like by [`Args::parse_c_with`].
    pub fn parse_keywords<T, const N: usize>(
        &self,
        names: [&str; N],
        convert: impl FnOnce([Option<&'a Obj<'py>>; N]) -> PyResult<T>,
    ) -> PyResult<T> {
        let keywords = Args {
            positional: &[],
            ..*self
        };
        keywords.parse_c_with("", [], names, |[], values| convert(values))
    }

    /// The optional keyword arguments of functions that have checked the positional
    /// ones themselves (`npy_parse_arguments` with nothing but `$name` entries).
    pub fn only_keywords<const N: usize>(
        &self,
        func: &str,
        names: [&str; N],
    ) -> PyResult<[Option<&'a Obj<'py>>; N]> {
        let mut out = [None; N];
        for (key, value) in self.keywords() {
            let Some(i) = names.iter().position(|name| is_named(key, name)) else {
                return Err(PyTypeError::new_err(format!(
                    "{func}() got an unexpected keyword argument '{}'",
                    key.str()?
                )));
            };
            out[i] = Some(value);
        }
        Ok(out)
    }

    /// A fixed number of positional arguments, like `PyArg_ParseTuple` without
    /// optional ones. An empty name is one the function did not tell.
    pub fn exactly<const N: usize>(&self, func: &str) -> PyResult<&'a [Obj<'py>; N]> {
        self.no_keywords(func)?;
        self.positional
            .try_into()
            .map_err(|_| self.wrong_count(func, N, N))
    }

    /// Checks the number of positional arguments like `PyArg_ParseTuple`.
    pub fn between(&self, func: &str, min: usize, max: usize) -> PyResult<()> {
        self.no_keywords(func)?;
        if (min..=max).contains(&self.positional.len()) {
            Ok(())
        } else {
            Err(self.wrong_count(func, min, max))
        }
    }

    #[cold]
    fn wrong_count(&self, func: &str, min: usize, max: usize) -> PyErr {
        let given = self.positional.len();
        let (what, n) = if min == max {
            ("exactly", min)
        } else if given < min {
            ("at least", min)
        } else {
            ("at most", max)
        };
        let s = if n == 1 { "" } else { "s" };
        PyTypeError::new_err(format!(
            "{} takes {what} {n} argument{s} ({given} given)",
            CalledFunction(func)
        ))
    }

    /// The arguments if all of them are positional, and enough but not too many. See
    /// [`Args::parse_c`] for the names.
    #[inline(always)]
    fn split_positional<const R: usize, const N: usize>(
        &self,
        optional: &[&str; N],
    ) -> Option<([&'a Obj<'py>; R], [Option<&'a Obj<'py>>; N])> {
        let (required, others) = self.positional.split_first_chunk()?;
        let is_simple = self.values.is_empty()
            && others.len() <= N
            && !optional[..others.len()]
                .iter()
                .any(|name| name.starts_with('$'));
        is_simple.then(|| (required.each_ref(), std::array::from_fn(|i| others.get(i))))
    }

    /// Like [`Args::parse_required`] with the messages of
    /// `PyArg_ParseTupleAndKeywords`, which NumPy's older functions use.
    #[inline]
    pub fn parse_c<const R: usize, const N: usize>(
        &self,
        func: &str,
        required: [&str; R],
        optional: [&str; N],
    ) -> PyResult<([&'a Obj<'py>; R], [Option<&'a Obj<'py>>; N])> {
        if let Some(arguments) = self.split_positional(&optional) {
            return Ok(arguments);
        }
        self.match_c(func, required, optional, |required, optional| {
            let required: SmallVec<[_; 4]> = required.into_iter().collect::<PyResult<_>>()?;
            Ok((std::array::from_fn(|i| required[i]), optional))
        })
    }

    /// Like [`Args::parse_c`], with a function that converts the arguments. It runs
    /// before unexpected arguments are reported, and gets an error for a required one
    /// that is missing: Python only finds out after it has converted those before it.
    pub fn parse_c_with<T, const R: usize, const N: usize>(
        &self,
        func: &str,
        required: [&str; R],
        optional: [&str; N],
        convert: impl FnOnce([PyResult<&'a Obj<'py>>; R], [Option<&'a Obj<'py>>; N]) -> PyResult<T>,
    ) -> PyResult<T> {
        match self.split_positional(&optional) {
            Some((required, optional)) => convert(required.map(Ok), optional),
            None => self.match_c(func, required, optional, convert),
        }
    }

    fn match_c<T, const R: usize, const N: usize>(
        &self,
        func: &str,
        required: [&str; R],
        optional: [&str; N],
        convert: impl FnOnce([PyResult<&'a Obj<'py>>; R], [Option<&'a Obj<'py>>; N]) -> PyResult<T>,
    ) -> PyResult<T> {
        let error = || self.error_of_python(func, &required, &optional);
        let given = self.positional.len();
        if given + self.values.len() > R + N {
            return Err(error());
        }
        let npositional = R + optional
            .iter()
            .position(|name| name.starts_with('$'))
            .unwrap_or(N);
        // Python notices that there are too many positional arguments when it comes to the first
        // parameter that must have a name.
        let too_many = given > npositional;
        let seen = if too_many { npositional } else { R + N };
        const { assert!(R + N <= MAX_PARAMETERS) };
        let mut out: [Option<&'a Obj<'py>>; MAX_PARAMETERS] = [None; _];
        let mut found = 0;
        let names = required.iter().chain(&optional).map(|name| bare(name));
        for (i, (slot, name)) in out.iter_mut().zip(names).enumerate().take(seen) {
            *slot = self.positional.get(i).or_else(|| {
                let value = self.keyword(name).filter(|_| !name.is_empty());
                found += value.is_some() as usize;
                value
            });
        }
        let is_missing = out[..R].iter().any(Option::is_none);
        let is_wrong = is_missing || too_many || found < self.values.len();
        let error = is_wrong.then(error);
        let missing = || {
            let error = error.as_ref().expect("an argument is missing");
            error.clone_ref(self.py)
        };
        let converted = convert(
            std::array::from_fn(|i| out[i].ok_or_else(missing)),
            std::array::from_fn(|i| out[R + i]),
        )?;
        error.map_or(Ok(converted), Err)
    }

    /// The exception of `PyArg_ParseTupleAndKeywords` for arguments that do not match the
    /// parameters. What it says depends on the version of Python: newer ones suggest names
    /// that are similar to an unexpected one.
    #[cold]
    fn error_of_python(&self, func: &str, required: &[&str], optional: &[&str]) -> PyErr {
        let mut format = "O".repeat(required.len());
        for (i, name) in optional.iter().enumerate() {
            if i == 0 {
                format.push('|');
            }
            if name.starts_with('$') && !format.contains('$') {
                format.push('$');
            }
            format.push('O');
        }
        if !func.is_empty() {
            format.extend([":", func]);
        }
        let c_string = |text: &str| CString::new(text).expect("names do not contain zeros");
        let names = required.iter().chain(optional);
        let names: Vec<CString> = names.map(|name| c_string(bare(name))).collect();
        let mut keywords: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        keywords.push(null());
        let format = c_string(&format);
        let (args, kwargs) = match (self.positional_tuple(), self.keyword_dict()) {
            (Ok(args), Ok(kwargs)) => (args, kwargs),
            (Err(err), _) | (_, Err(err)) => return err,
        };
        let mut values = [null_mut::<ffi::PyObject>(); MAX_PARAMETERS];
        assert!(names.len() <= values.len(), "too many parameters");
        let [a, b, c, d, e, f, g, h, i, j, k, l, m, n] = values.each_mut().map(std::ptr::from_mut);
        // SAFETY: a tuple and a dict or null, an `O` for each of the names, which are followed by
        // null, and at least as many places for the arguments.
        unsafe {
            ffi::PyArg_ParseTupleAndKeywords(
                args.as_ptr(),
                kwargs.map_or(null_mut(), |kwargs| kwargs.as_ptr()),
                format.as_ptr(),
                // The type of this argument depends on the version of Python.
                keywords.as_mut_ptr().cast(),
                a,
                b,
                c,
                d,
                e,
                f,
                g,
                h,
                i,
                j,
                k,
                l,
                m,
                n,
            );
        }
        PyErr::fetch(self.py)
    }

    /// Like [`Args::parse_required`] with the messages of Cython, in which the
    /// modules of `numpy.random` are written.
    pub fn parse_cython<const R: usize, const N: usize>(
        &self,
        func: &str,
        required: [&str; R],
        optional: [&str; N],
    ) -> PyResult<([&'a Obj<'py>; R], [Option<&'a Obj<'py>>; N])> {
        let npositional = R + optional
            .iter()
            .position(|name| name.starts_with('$'))
            .unwrap_or(N);
        let wrong_count = |given: usize| {
            let (what, n) = if R == npositional {
                ("exactly", R)
            } else if given < R {
                ("at least", R)
            } else {
                ("at most", npositional)
            };
            let s = if n == 1 { "" } else { "s" };
            PyTypeError::new_err(format!(
                "{func}() takes {what} {n} positional argument{s} ({given} given)"
            ))
        };
        let given = self.positional.len();
        if given > npositional {
            return Err(wrong_count(given));
        }
        let mut required_args = [None; R];
        let mut optional_args = [None; N];
        let slots = || required.iter().chain(&optional).map(|name| bare(name));
        for (slot, arg) in required_args
            .iter_mut()
            .chain(&mut optional_args)
            .zip(self.positional)
        {
            *slot = Some(arg);
        }
        for (key, value) in self.keywords() {
            let Some(i) = slots().position(|name| is_named(key, name)) else {
                return Err(PyTypeError::new_err(format!(
                    "{func}() got an unexpected keyword argument '{}'",
                    key.str()?
                )));
            };
            let slot = if i < R {
                &mut required_args[i]
            } else {
                &mut optional_args[i - R]
            };
            if slot.replace(value).is_some() {
                return Err(PyTypeError::new_err(format!(
                    "{func}() got multiple values for keyword argument '{}'",
                    key.str()?
                )));
            }
        }
        if let Some(i) = required_args.iter().position(Option::is_none) {
            return Err(wrong_count(i));
        }
        Ok((
            required_args.map(|arg| arg.expect("required parameters were checked")),
            optional_args,
        ))
    }

    fn parse_into(
        &self,
        func: &str,
        spec: &[&str],
        out: &mut [Option<&'a Obj<'py>>],
    ) -> PyResult<()> {
        let nrequired = self.match_names(func, spec, out)?;
        self.check_missing(func, spec, &out[..nrequired])
    }

    /// Puts the arguments in the order of the parameters, and returns how many of
    /// these are required.
    fn match_names(
        &self,
        func: &str,
        spec: &[&str],
        out: &mut [Option<&'a Obj<'py>>],
    ) -> PyResult<usize> {
        let mut nrequired = 0;
        let mut npositional = 0;
        for name in spec {
            match name.as_bytes().first() {
                Some(b'$') => break,
                Some(b'|') => {}
                _ => nrequired += 1,
            }
            npositional += 1;
        }
        let given = self.positional.len();
        if given > npositional {
            return Err(wrong_positional_count(func, nrequired, npositional, given));
        }
        for (slot, arg) in out.iter_mut().zip(self.positional) {
            *slot = Some(arg);
        }
        for (key, value) in self.keywords() {
            let found = spec.iter().position(|name| {
                let name = bare(name);
                !name.is_empty() && is_named(key, name)
            });
            let Some(i) = found else {
                return Err(PyTypeError::new_err(format!(
                    "{func}() got an unexpected keyword argument '{}'",
                    key.str()?
                )));
            };
            if out[i].is_some() {
                return Err(PyTypeError::new_err(format!(
                    "argument for {func}() given by name ('{}') and position (position {i})",
                    key.str()?
                )));
            }
            out[i] = Some(value);
        }
        Ok(nrequired)
    }

    /// Complains about the first of the required parameters without an argument.
    fn check_missing(
        &self,
        func: &str,
        spec: &[&str],
        required: &[Option<&'a Obj<'py>>],
    ) -> PyResult<()> {
        if self.positional.len() < required.len()
            && let Some(i) = required.iter().position(Option::is_none)
        {
            return Err(PyTypeError::new_err(match bare(spec[i]) {
                "" => format!("{func}() missing required positional argument {i}"),
                name => format!("{func}() missing required argument '{name}' (pos {i})"),
            }));
        }
        Ok(())
    }

    /// Fails unless the call has no arguments.
    pub fn none(&self, func: &str) -> PyResult<()> {
        self.no_keywords(func)?;
        match self.positional.len() {
            0 => Ok(()),
            n => Err(PyTypeError::new_err(format!(
                "{func}() takes no arguments ({n} given)"
            ))),
        }
    }

    /// Exactly one positional argument, like a `METH_O` function.
    pub fn one(&self, func: &str) -> PyResult<&'a Obj<'py>> {
        self.no_keywords(func)?;
        match self.positional {
            [arg] => Ok(arg),
            args => Err(PyTypeError::new_err(format!(
                "{func}() takes exactly one argument ({} given)",
                args.len()
            ))),
        }
    }

    /// Fails if keyword arguments were given, for `METH_VARARGS` functions of modules.
    pub fn no_keywords(&self, func: &str) -> PyResult<()> {
        if self.values.is_empty() {
            return Ok(());
        }
        Err(PyTypeError::new_err(format!(
            "{func}() takes no keyword arguments"
        )))
    }
}

/// How CPython refers to a function in messages.
struct CalledFunction<'a>(&'a str);

impl std::fmt::Display for CalledFunction<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.rsplit('.').next() {
            None | Some("") => f.write_str("function"),
            Some(name) => write!(f, "{name}()"),
        }
    }
}

fn bare(name: &str) -> &str {
    name.strip_prefix(['|', '$']).unwrap_or(name)
}

/// Whether a keyword name object spells `name`.
fn is_named(key: &Obj<'_>, name: &str) -> bool {
    let mut len = 0;
    // SAFETY: the pointer is an object; the UTF-8 buffer lives as long as it.
    unsafe {
        // Names of parameters are ASCII, so most others already have a different length.
        if ffi::PyUnicode_Check(key.as_ptr()) == 0
            || ffi::PyUnicode_GET_LENGTH(key.as_ptr()) as usize != name.len()
        {
            return false;
        }
        let text = ffi::PyUnicode_AsUTF8AndSize(key.as_ptr(), &mut len);
        if text.is_null() {
            ffi::PyErr_Clear();
            return false;
        }
        std::slice::from_raw_parts(text.cast::<u8>(), len as usize) == name.as_bytes()
    }
}

#[cold]
fn wrong_positional_count(func: &str, required: usize, max: usize, given: usize) -> PyErr {
    let verb = if given == 1 { "was" } else { "were" };
    PyTypeError::new_err(if required == max {
        format!("{func}() takes {max} positional arguments but {given} {verb} given")
    } else {
        format!(
            "{func}() takes from {required} to {max} positional arguments but {given} {verb} given"
        )
    })
}

/// Arguments collected from an `(args, kwargs)` pair.
pub struct OwnedArgs<'py> {
    positional: Bound<'py, PyTuple>,
    values: Vec<Obj<'py>>,
    names: Vec<Obj<'py>>,
}

impl<'py> OwnedArgs<'py> {
    pub fn new(args: &Bound<'py, PyTuple>, kwargs: Option<&Bound<'py, PyDict>>) -> OwnedArgs<'py> {
        let (names, values) = kwargs.map(|d| d.iter().unzip()).unwrap_or_default();
        OwnedArgs {
            positional: args.clone(),
            values,
            names,
        }
    }

    /// # Safety
    /// `args` must be a tuple and `kwargs` a dict or null.
    pub unsafe fn from_ptrs(
        py: Python<'py>,
        args: *mut ffi::PyObject,
        kwargs: *mut ffi::PyObject,
    ) -> OwnedArgs<'py> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let args = Borrowed::from_ptr(py, args).cast_unchecked::<PyTuple>();
            let kwargs =
                Borrowed::from_ptr_or_opt(py, kwargs).map(|k| k.cast_unchecked::<PyDict>());
            OwnedArgs::new(&args, kwargs.as_deref())
        }
    }

    pub fn as_args(&self) -> Args<'_, 'py> {
        Args {
            py: self.positional.py(),
            positional: self.positional.as_slice(),
            values: &self.values,
            names: &self.names,
        }
    }
}
