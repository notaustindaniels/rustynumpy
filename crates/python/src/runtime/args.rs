//! Argument parsing (`_core/src/common/npy_argparse.{c,h}`).
//!
//! [`parse_args!`](crate::parse_args) reads the arguments of a fast call with NumPy's own parser,
//! whose errors differ from Python's; use it where NumPy calls `npy_parse_arguments`.
//! [`parse_tuple!`](crate::parse_tuple) calls Python's `PyArg_ParseTupleAndKeywords` with the
//! format string NumPy uses.

use std::ffi::{CStr, c_char, c_double, c_int, c_long, c_longlong, c_uint, c_ulong, c_void};
use std::marker::PhantomData;
use std::ptr;

use pyo3::exceptions::{PyOverflowError, PySystemError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyFloat, PyString, PyTuple, PyType};
use smallvec::SmallVec;

use super::call::{Args, Object, borrow, borrow_opt};
use super::{hooks, text};

/// More keyword arguments than any function has (`_NPY_MAX_KWARGS`).
const MAX_KEYWORDS: usize = 14;

/// The parameters of a function.
///
/// A name marks its kind like in NumPy's C code: `""` is positional only, `"name"` required,
/// `"|name"` optional and `"$name"` optional and keyword only.
pub struct Parser<const N: usize> {
    function: &'static str,
    names: [&'static str; N],
    /// All of these are counted from the first parameter on.
    positional_only: usize,
    required: usize,
    positional: usize,
    interned: PyOnceLock<[Py<PyString>; N]>,
}

/// Does the parameter have to be given?
pub const fn is_required(name: &str) -> bool {
    name.is_empty() || (name.as_bytes()[0] != b'|' && name.as_bytes()[0] != b'$')
}

impl<const N: usize> Parser<N> {
    /// Fails, at compile time for a `static`, if the names are in the wrong order.
    pub const fn new(function: &'static str, names: [&'static str; N]) -> Parser<N> {
        let mut parser = Parser {
            function,
            names,
            positional_only: 0,
            required: 0,
            positional: 0,
            interned: PyOnceLock::new(),
        };
        let mut state = 0;
        let mut keywords = 0;
        let mut i = 0;
        while i < N {
            let name = names[i].as_bytes();
            let optional = !name.is_empty() && name[0] == b'|';
            let keyword_only = !name.is_empty() && name[0] == b'$';
            if optional {
                assert!(state != b'$', "positional argument `|` after a keyword only one `$`");
                state = b'|';
                parser.positional += 1;
            } else if keyword_only {
                state = b'$';
            } else {
                assert!(state == 0, "non-required argument after a required one");
                parser.required += 1;
                parser.positional += 1;
            }
            let bare = name.len() - (optional || keyword_only) as usize;
            if bare == 0 {
                assert!(!keyword_only, "a keyword only argument needs a name");
                assert!(keywords == 0, "positional only argument after one with a name");
                parser.positional_only += 1;
            } else {
                keywords += 1;
            }
            i += 1;
        }
        assert!(keywords <= MAX_KEYWORDS, "too many keyword arguments");
        parser
    }

    fn bare_name(&self, i: usize) -> &'static str {
        self.names[i].trim_start_matches(['|', '$'])
    }

    fn interned(&self, py: Python<'_>) -> &[Py<PyString>; N] {
        self.interned.get_or_init(py, || {
            std::array::from_fn(|i| PyString::intern(py, self.bare_name(i)).unbind())
        })
    }

    /// Assign arguments to parameters. Missing ones are only found by [`Arguments::finish`],
    /// because NumPy converts those that are there first.
    #[inline]
    pub fn bind<'a, 'py>(&'static self, args: &Args<'a, 'py>) -> PyResult<Arguments<'a, 'py, N>> {
        let given = args.positional();
        if given.len() > self.positional {
            return Err(self.too_many(given.len()));
        }
        let mut values = [None; N];
        for (value, arg) in values.iter_mut().zip(given) {
            *value = Some(arg);
        }
        if !args.keyword_values().is_empty() {
            self.bind_keywords(args, &mut values)?;
        }
        Ok(Arguments { parser: self, values, given: given.len() })
    }

    fn bind_keywords<'a, 'py>(
        &'static self,
        args: &Args<'a, 'py>,
        values: &mut [Option<&'a Object<'py>>; N],
    ) -> PyResult<()> {
        let names = &self.interned(args.py())[self.positional_only..];
        for (key, value) in args.keywords() {
            let mut found = names.iter().position(|name| name.as_ptr() == key.as_ptr());
            if found.is_none() {
                for (i, name) in names.iter().enumerate() {
                    if name.bind(args.py()).as_any().eq(key)? {
                        found = Some(i);
                        break;
                    }
                }
            }
            let Some(found) = found else {
                // Joined by Python, as the name can have surrogates.
                let start = format!("{}() got an unexpected keyword argument '", self.function);
                let message = PyString::new(args.py(), &start).add(key.str()?)?.add("'")?;
                return Err(PyTypeError::new_err(message.unbind()));
            };
            let position = found + self.positional_only;
            if values[position].is_some() {
                return Err(PyTypeError::new_err(format!(
                    "argument for {}() given by name ('{}') and position (position {position})",
                    self.function,
                    text::lossy(&key.str()?)
                )));
            }
            values[position] = Some(value);
        }
        Ok(())
    }

    #[cold]
    fn too_many(&self, given: usize) -> PyErr {
        let verb = if given == 1 { "was" } else { "were" };
        let takes = if self.positional == self.required {
            format!("{}", self.positional)
        } else {
            format!("from {} to {}", self.required, self.positional)
        };
        PyTypeError::new_err(format!(
            "{}() takes {takes} positional arguments but {given} {verb} given",
            self.function
        ))
    }

    #[cold]
    fn missing(&self, i: usize) -> PyErr {
        PyTypeError::new_err(if i < self.positional_only {
            format!("{}() missing required positional argument {i}", self.function)
        } else {
            format!(
                "{}() missing required argument '{}' (pos {i})",
                self.function,
                self.bare_name(i)
            )
        })
    }
}

/// The argument for each parameter.
pub struct Arguments<'a, 'py, const N: usize> {
    parser: &'static Parser<N>,
    values: [Option<&'a Object<'py>>; N],
    given: usize,
}

impl<'a, 'py, const N: usize> Arguments<'a, 'py, N> {
    /// The argument for each parameter, before conversion.
    #[inline]
    pub fn values(&self) -> impl Iterator<Item = Option<&'a Object<'py>>> + use<'a, 'py, N> {
        self.values.into_iter()
    }

    /// Fail if a required argument is missing. Call it after the converters.
    #[inline]
    pub fn finish(&self) -> PyResult<()> {
        if self.given < self.parser.required {
            let required = &self.values[..self.parser.required];
            if let Some(i) = required.iter().position(Option::is_none) {
                return Err(self.parser.missing(i));
            }
        }
        Ok(())
    }
}

/// Read the arguments of a fast call into local variables, like `npy_parse_arguments`.
///
/// ```ignore
/// fn dot<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
///     parse_args!(args, "dot",
///         a: "a" => any,              // required: the converter's result
///         b: "b" => any,
///         out: "|out" ? output,       // optional: an `Option` of it
///         axis: "$axis" => axis; -1,  // optional with a default
///     );
/// ```
///
/// A converter is a function `fn(&Object) -> PyResult<T>`, which only runs if the argument is
/// given. The names mark the kind of the parameter: see [`Parser`](crate::runtime::args::Parser).
/// Returns early with NumPy's error for wrong arguments.
#[macro_export]
macro_rules! parse_args {
    (@finish $spec:literal => $value:ident) => {{
        const { assert!($crate::runtime::args::is_required($spec), "give a default or use `?`") }
        match $value {
            Some(value) => value,
            None => unreachable!("checked by finish"),
        }
    }};
    (@finish $spec:literal => $value:ident $default:expr) => {
        match $value {
            Some(value) => value,
            None => $default,
        }
    };
    (@finish $spec:literal ? $value:ident) => { $value };
    (
        $args:expr, $function:literal,
        $($name:ident : $spec:literal $kind:tt $converter:expr $(; $default:expr)?),* $(,)?
    ) => {
        let ($($name,)*) = {
            static PARSER: $crate::runtime::args::Parser<{ [$($spec),*].len() }> =
                $crate::runtime::args::Parser::new($function, [$($spec),*]);
            let arguments = PARSER.bind(&$args)?;
            let mut values = arguments.values();
            $(
                let $name = match values.next().flatten() {
                    Some(argument) => Some(($converter)(argument)?),
                    None => None,
                };
            )*
            arguments.finish()?;
            ($($crate::parse_args!(@finish $spec $kind $name $($default)?),)*)
        };
    };
}

// Converters. Those for arrays, dtypes, orders and so on are defined with their subject.

/// The object itself.
#[inline]
pub fn any<'a, 'py>(object: &'a Object<'py>) -> PyResult<&'a Object<'py>> {
    Ok(object)
}

/// `bool(object)` (`PyArray_BoolConverter`).
#[inline]
pub fn boolean(object: &Object<'_>) -> PyResult<bool> {
    object.is_truthy()
}

/// `bool(object)`, or `None` for `None` (`PyArray_OptionalBoolConverter`).
#[inline]
pub fn optional_boolean(object: &Object<'_>) -> PyResult<Option<bool>> {
    if object.is_none() { Ok(None) } else { object.is_truthy().map(Some) }
}

/// A C `int` from anything with `__index__`; floats have their own error
/// (`PyArray_PythonPyIntFromInt`).
pub fn int(object: &Object<'_>) -> PyResult<c_int> {
    if object.is_instance_of::<PyFloat>() {
        return Err(PyTypeError::new_err("integer argument expected, got float"));
    }
    // SAFETY: a valid object.
    let value = unsafe { ffi::PyLong_AsLong(object.as_ptr()) };
    if value == -1
        && let Some(error) = PyErr::take(object.py())
    {
        return Err(error);
    }
    c_int::try_from(value)
        .map_err(|_| PyOverflowError::new_err("Python int too large to convert to C int"))
}

/// An index-sized integer from anything with `__index__` but `bool`
/// and `numpy.bool` (`PyArray_IntpFromPyIntConverter`).
#[inline]
pub fn int_from_index(object: &Object<'_>) -> PyResult<isize> {
    index_or(object, "an integer is required")
}

/// [`int_from_index`] with another message for booleans
/// (`PyArray_PyIntAsIntp_ErrMsg`).
pub fn index_or(object: &Object<'_>, message: &'static str) -> PyResult<isize> {
    let py = object.py();
    let raw = object.as_ptr();
    // SAFETY: valid objects.
    unsafe {
        if ffi::PyLong_CheckExact(raw) != 0 {
            return as_isize(py, raw);
        }
        if ffi::PyBool_Check(raw) != 0
            || hooks::IS_BOOL_SCALAR.get().is_some_and(|is_bool| is_bool(object))
        {
            return Err(PyTypeError::new_err(message));
        }
        // The message is only for booleans: the error of `__index__` is not replaced.
        let index = Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(raw))?;
        as_isize(py, index.as_ptr())
    }
}

/// # Safety
/// `number` must be an `int`.
#[inline]
unsafe fn as_isize(py: Python<'_>, number: *mut ffi::PyObject) -> PyResult<isize> {
    // C's `long` is not 64 bits wide on every platform.
    let value = unsafe { ffi::PyLong_AsLongLong(number) };
    if value == -1
        && let Some(error) = PyErr::take(py)
    {
        // The name of the type in the message is that of the platform where they are the same.
        return Err(if error.is_instance_of::<PyOverflowError>(py) {
            PyOverflowError::new_err("Python int too large to convert to C long")
        } else {
            error
        });
    }
    isize::try_from(value)
        .map_err(|_| PyOverflowError::new_err("Python int too large to convert to C numpy.intp"))
}

/// `None` for `np._NoValue` (`_not_NoValue`).
pub fn not_no_value<'a, 'py>(object: &'a Object<'py>) -> PyResult<Option<&'a Object<'py>>> {
    let no_value = super::imports::NO_VALUE.get(object.py())?;
    Ok(if object.is(no_value) { None } else { Some(object) })
}

/// A variable that Python's parser fills: one unit of its format string.
pub trait Unit<'a, 'py> {
    /// The unit in the format string.
    const CODE: &'static str;
    type Output;
    /// Append the C arguments that belong to the unit. All of them are pointers.
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>);
    /// The value after the call.
    fn finish(self, py: Python<'py>, args: PhantomData<&'a ()>) -> PyResult<Self::Output>;
}

/// `O` for a required argument.
pub struct Required(*mut ffi::PyObject);
/// `O` for an optional argument.
pub struct Optional(*mut ffi::PyObject);
/// `O!`: an optional argument that must be an instance of a type.
pub struct Typed<'py>(*mut ffi::PyObject, Bound<'py, PyType>);
/// `s`, `z`: a string without NUL; `None` if it was not given or, with `z`, for `None`.
pub struct Text<const NONE: bool>(*const c_char);
/// `s#`: a string or the bytes of an object, which can contain NUL.
pub struct SizedText(*const c_char, isize);
/// `U`: a string object.
pub struct Unicode(*mut ffi::PyObject);
/// `p`: the truth of an object.
pub struct Truth(c_int);
/// `L`: a `long long`.
pub struct LongLong(c_longlong);
/// `i`, `l`, `n`, `d` and so on: a number with its default.
pub struct Number<T>(T);
/// `O&` with a converter.
pub struct With<T, F> {
    convert: F,
    value: Option<T>,
}

/// `O` for a required argument.
pub fn required() -> Required {
    Required(ptr::null_mut())
}
/// `O` for an optional argument.
pub fn optional() -> Optional {
    Optional(ptr::null_mut())
}
/// `O!`
pub fn typed<'py>(ty: &Bound<'py, PyType>) -> Typed<'py> {
    Typed(ptr::null_mut(), ty.clone())
}
/// `s`
pub fn text() -> Text<false> {
    Text(ptr::null())
}
/// `z`
pub fn text_or_none() -> Text<true> {
    Text(ptr::null())
}
/// `s#`
pub fn sized_text() -> SizedText {
    SizedText(ptr::null(), 0)
}
/// `U`
pub fn unicode() -> Unicode {
    Unicode(ptr::null_mut())
}
/// `p`
pub fn truth(default: bool) -> Truth {
    Truth(default.into())
}
/// `L`
pub fn long_long(default: i64) -> LongLong {
    LongLong(default)
}
/// `i` (`c_int`), `I` (`c_uint`), `l` (`c_long`), `k` (`c_ulong`), `n` (`isize`), `f` (`f32`) or `d`
/// (`f64`), depending on the type.
pub fn number<T>(default: T) -> Number<T> {
    Number(default)
}
/// `O&`: an `Option` of what the converter returns.
pub fn with<'py, T, F: FnMut(&Object<'py>) -> PyResult<T>>(convert: F) -> With<T, F> {
    With { convert, value: None }
}

impl<'a, 'py: 'a> Unit<'a, 'py> for Required {
    const CODE: &'static str = "O";
    type Output = Object<'py>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, py: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Object<'py>> {
        // SAFETY: null or an argument, which the caller of the function keeps alive.
        unsafe { borrow_opt(py, &self.0) }
            .cloned()
            .ok_or_else(|| PySystemError::new_err("a required argument comes after `|`"))
    }
}
impl<'a, 'py: 'a> Unit<'a, 'py> for Optional {
    const CODE: &'static str = "O";
    type Output = Option<Object<'py>>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, py: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Option<Object<'py>>> {
        // SAFETY: as above.
        Ok(unsafe { borrow_opt(py, &self.0) }.cloned())
    }
}
impl<'a, 'py: 'a> Unit<'a, 'py> for Typed<'py> {
    const CODE: &'static str = "O!";
    type Output = Option<Object<'py>>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push(self.1.as_ptr().cast());
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, py: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Option<Object<'py>>> {
        // SAFETY: as above.
        Ok(unsafe { borrow_opt(py, &self.0) }.cloned())
    }
}
impl<'a, 'py: 'a, const NONE: bool> Unit<'a, 'py> for Text<NONE> {
    const CODE: &'static str = if NONE { "z" } else { "s" };
    /// Belongs to the argument, which lives longer than the call.
    type Output = Option<&'a CStr>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, _: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Option<&'a CStr>> {
        // SAFETY: null or the UTF-8 text of an argument.
        Ok(if self.0.is_null() { None } else { Some(unsafe { CStr::from_ptr(self.0) }) })
    }
}
macro_rules! numbers {
    ($($ty:ty => $code:literal),*) => {$(
        impl<'a, 'py: 'a> Unit<'a, 'py> for Number<$ty> {
            const CODE: &'static str = $code;
            type Output = $ty;
            fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
                out.push((&raw mut self.0).cast());
            }
            fn finish(self, _: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<$ty> {
                Ok(self.0)
            }
        }
    )*};
}
// `isize` and `c_long` are different types, even where they have the same size.
numbers!(
    c_int => "i", c_uint => "I", c_long => "l", c_ulong => "k", isize => "n", f32 => "f",
    c_double => "d"
);

impl<'a, 'py: 'a> Unit<'a, 'py> for LongLong {
    const CODE: &'static str = "L";
    type Output = i64;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, _: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<i64> {
        Ok(self.0)
    }
}
impl<'a, 'py: 'a> Unit<'a, 'py> for Truth {
    const CODE: &'static str = "p";
    type Output = bool;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, _: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<bool> {
        Ok(self.0 != 0)
    }
}
impl<'a, 'py: 'a> Unit<'a, 'py> for Unicode {
    const CODE: &'static str = "U";
    type Output = Option<Object<'py>>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
    }
    fn finish(self, py: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Option<Object<'py>>> {
        // SAFETY: null or an argument, which the caller of the function keeps alive.
        Ok(unsafe { borrow_opt(py, &self.0) }.cloned())
    }
}
impl<'a, 'py: 'a> Unit<'a, 'py> for SizedText {
    const CODE: &'static str = "s#";
    /// Belongs to the argument, which lives longer than the call.
    type Output = Option<&'a [u8]>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push((&raw mut self.0).cast());
        out.push((&raw mut self.1).cast());
    }
    fn finish(self, _: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Option<&'a [u8]>> {
        // SAFETY: null or memory of an argument, which is immutable: Python refuses others.
        Ok(match self.0.is_null() {
            true => None,
            false => Some(unsafe { std::slice::from_raw_parts(self.0.cast(), self.1 as usize) }),
        })
    }
}

/// The converter Python calls for `O&`.
unsafe extern "C" fn run_converter<'py, T, F>(
    object: *mut ffi::PyObject,
    with: *mut c_void,
) -> c_int
where
    F: FnMut(&Object<'py>) -> PyResult<T>,
{
    unsafe {
        super::call::ffi_call(|_| {
            // The token of the function that calls the parser: results may contain objects.
            let py = Python::<'py>::assume_attached();
            let with = &mut *(with as *mut With<T, F>);
            with.value = Some((with.convert)(borrow(py, &object))?);
            Ok(true)
        })
        .max(0)
    }
}
impl<'a, 'py: 'a, T, F: FnMut(&Object<'py>) -> PyResult<T>> Unit<'a, 'py> for With<T, F> {
    const CODE: &'static str = "O&";
    type Output = Option<T>;
    fn arguments(&mut self, out: &mut SmallVec<[*mut c_void; 16]>) {
        out.push(run_converter::<'py, T, F> as *mut c_void);
        out.push((&raw mut *self).cast());
    }
    fn finish(self, _: Python<'py>, _: PhantomData<&'a ()>) -> PyResult<Option<T>> {
        Ok(self.value)
    }
}

/// The arguments for Python's parser: `args`, in which every argument that `format` takes apart with
/// parentheses is a tuple.
///
/// Python takes any sequence there, but forgets the references to its elements before the variables
/// are read. A tuple keeps them.
#[doc(hidden)]
pub fn own_nested<'py>(args: &Object<'py>, format: &CStr) -> PyResult<Object<'py>> {
    if !format.to_bytes().contains(&b'(') {
        return Ok(args.clone());
    }
    let py = args.py();
    let mut items: Vec<Object<'py>> = args.cast::<PyTuple>()?.iter().collect();
    let (mut position, mut inside) = (0, false);
    for &c in format.to_bytes() {
        match c {
            b':' | b';' => break,
            b'(' => {
                assert!(!inside, "parentheses inside of parentheses in {format:?}");
                inside = true;
                if let Some(item) = items.get_mut(position) {
                    // SAFETY: a valid object.
                    let is_sequence = unsafe { ffi::PySequence_Check(item.as_ptr()) } != 0;
                    // Python has its own error for other objects, among them `bytes`.
                    if is_sequence
                        && !item.is_instance_of::<PyTuple>()
                        && !item.is_instance_of::<PyBytes>()
                    {
                        *item = own_items(item)?.into_any();
                    }
                }
            }
            b')' => {
                inside = false;
                position += 1;
            }
            b'|' | b'$' | b'!' | b'&' | b'#' | b'*' => {}
            _ if inside => {}
            _ => position += 1,
        }
    }
    Ok(PyTuple::new(py, items)?.into_any())
}

/// The items of an object with the sequence protocol, which `collections.abc.Sequence` need not know.
fn own_items<'py>(sequence: &Object<'py>) -> PyResult<Bound<'py, PyTuple>> {
    let (py, raw) = (sequence.py(), sequence.as_ptr());
    // SAFETY: a valid object; both functions report errors.
    let items = unsafe {
        let size = ffi::PySequence_Size(raw);
        if size < 0 {
            return Err(PyErr::fetch(py));
        }
        (0..size)
            .map(|i| Bound::from_owned_ptr_or_err(py, ffi::PySequence_GetItem(raw, i)))
            .collect::<PyResult<Vec<_>>>()?
    };
    PyTuple::new(py, items)
}

/// How long the variables of Python's parser are valid: as long as the arguments.
#[doc(hidden)]
pub fn lifetime<'a>(_: &'a Object<'_>, _: Option<&'a Object<'_>>) -> PhantomData<&'a ()> {
    PhantomData
}

/// Does the format string consist of these units?
fn format_matches(format: &CStr, units: &[&str]) -> bool {
    let mut rest = format.to_bytes();
    let mut units = units.iter();
    loop {
        match rest.first() {
            Some(b'|' | b'$' | b'(' | b')') => rest = &rest[1..],
            None | Some(b':' | b';') => return units.next().is_none(),
            Some(_) => match units.next().and_then(|unit| rest.strip_prefix(unit.as_bytes())) {
                // `O!`, `s#` and the like must not pass for the shorter unit.
                Some(after) if !matches!(after.first(), Some(b'!' | b'&' | b'#' | b'*')) => {
                    rest = after;
                }
                _ => return false,
            },
        }
    }
}

/// Python's parsers. Before 3.13 those with other names have to be called for `s#`.
mod python {
    use super::*;
    unsafe extern "C" {
        #[cfg_attr(not(Py_3_13), link_name = "_PyArg_ParseTuple_SizeT")]
        pub fn PyArg_ParseTuple(args: *mut ffi::PyObject, format: *const c_char, ...) -> c_int;
        #[cfg_attr(not(Py_3_13), link_name = "_PyArg_ParseTupleAndKeywords_SizeT")]
        pub fn PyArg_ParseTupleAndKeywords(
            args: *mut ffi::PyObject,
            kwargs: *mut ffi::PyObject,
            format: *const c_char,
            names: *const *const c_char,
            ...
        ) -> c_int;
    }
}

/// Call Python's parser: what [`parse_tuple!`](crate::parse_tuple) expands to.
///
/// # Safety
/// `out` must hold the arguments that the units of `format` demand.
#[doc(hidden)]
pub unsafe fn parse_tuple_raw(
    args: &Object<'_>,
    kwargs: Option<&Object<'_>>,
    format: &CStr,
    names: Option<&[*const c_char]>,
    units: &[&str],
    out: &[*mut c_void],
) -> PyResult<()> {
    // A wrong format string would make Python write to any address.
    assert!(format_matches(format, units), "the variables do not fit the format {format:?}");
    macro_rules! call {
        ($($count:literal: $($i:literal)*;)*) => {
            match out.len() {
                $($count => unsafe {
                    match names {
                        Some(names) => python::PyArg_ParseTupleAndKeywords(
                            args.as_ptr(),
                            kwargs.map_or(ptr::null_mut(), |k| k.as_ptr()),
                            format.as_ptr(),
                            names.as_ptr()
                            $(, out[$i])*
                        ),
                        None => python::PyArg_ParseTuple(args.as_ptr(), format.as_ptr() $(, out[$i])*),
                    }
                },)*
                many => return Err(PySystemError::new_err(format!("{many} parameters"))),
            }
        };
    }
    let parsed = call! {
        0: ; 1: 0; 2: 0 1; 3: 0 1 2; 4: 0 1 2 3; 5: 0 1 2 3 4; 6: 0 1 2 3 4 5;
        7: 0 1 2 3 4 5 6; 8: 0 1 2 3 4 5 6 7; 9: 0 1 2 3 4 5 6 7 8; 10: 0 1 2 3 4 5 6 7 8 9;
        11: 0 1 2 3 4 5 6 7 8 9 10; 12: 0 1 2 3 4 5 6 7 8 9 10 11;
        13: 0 1 2 3 4 5 6 7 8 9 10 11 12; 14: 0 1 2 3 4 5 6 7 8 9 10 11 12 13;
        15: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14; 16: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15;
        17: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16;
        18: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17;
        19: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18;
        20: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19;
        21: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20;
        22: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21;
        23: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22;
        24: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23;
    };
    if parsed == 0 { Err(PyErr::fetch(args.py())) } else { Ok(()) }
}

/// Read arguments with `PyArg_ParseTupleAndKeywords` or, without keywords, `PyArg_ParseTuple`.
///
/// ```ignore
/// fn choose<'py>(_: &Object<'py>, args: &Object<'py>, kwargs: Option<&Object<'py>>) -> ... {
///     parse_tuple!(args, kwargs, c"OO|O&i:choose", [c"a", c"choices", c"out", c"mode"],
///         a: required(), choices: required(), out: with(output), mode: number(0));
/// ```
///
/// One variable stands for each unit of the format string; for the kinds see the functions that
/// return a [`Unit`](crate::runtime::args::Unit). Parentheses around units read a sequence.
#[macro_export]
macro_rules! parse_tuple {
    ($args:expr, $kwargs:expr, $format:literal, [$($keyword:literal),* $(,)?],
     $($name:ident : $unit:expr),* $(,)?) => {
        $crate::parse_tuple!(@call $args, $kwargs, $format, {
            /// Pointers to constants.
            struct Names([*const ::std::ffi::c_char; [$($keyword),*].len() + 1]);
            unsafe impl Sync for Names {}
            static NAMES: Names = Names([$($keyword.as_ptr(),)* ::std::ptr::null()]);
            Some(&NAMES.0[..])
        }, $($name: $unit),*);
    };
    ($args:expr, $format:literal, $($name:ident : $unit:expr),* $(,)?) => {
        $crate::parse_tuple!(@call $args, None, $format, { None }, $($name: $unit),*);
    };
    (@call $args:expr, $kwargs:expr, $format:literal, $names:block, $($name:ident : $unit:expr),*) => {
        let arguments = $crate::runtime::args::own_nested($args, $format)?;
        #[allow(clippy::unused_unit)]
        let ($($name,)*) = {
            use $crate::runtime::args::Unit;
            #[allow(dead_code)]
            fn code<'a, 'py: 'a, U: Unit<'a, 'py>>(_: &U) -> &'static str { U::CODE }
            let (args, kwargs, format, names) = (&arguments, $kwargs, $format, $names);
            #[allow(unused_variables)]
            let lifetime = $crate::runtime::args::lifetime(args, kwargs);
            $(let mut $name = $unit;)*
            // Before the addresses are taken, which no other use of the variables may follow.
            let units: &[&'static str] = &[$(code(&$name)),*];
            #[allow(unused_mut)]
            let mut out = ::smallvec::SmallVec::<[*mut ::std::ffi::c_void; 16]>::new();
            $($name.arguments(&mut out);)*
            // SAFETY: the function checks that the variables belong to the format string, and
            // they are not moved before it returns.
            unsafe {
                $crate::runtime::args::parse_tuple_raw(args, kwargs, format, names, units, &out)?;
            }
            ($($name.finish(args.py(), lifetime)?,)*)
        };
    };
}
