//! Text of whole arrays: `array2string`, `array_repr`, `array_str`, `dtype_is_implied` and
//! `dtype_short_repr` of `_core/arrayprint.py`, `array_format` of `methods.c`.

use std::cell::RefCell;

use super::TextKind;
use super::element::{ElementFormat, ElementOptions, Elements, present_text};
use super::options::{FloatMode, Formatters, Legacy, Sign, check_threshold, current, legacy_mode};
use super::python::{char_len, item_text};
use super::scalar::{scalar_format, text_of};
use super::wrap::Layout;
use crate::args::{Dims, Strides, fmt_tuple};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::{DType, DTypeClass, IntoDType, TypeNum};
use crate::error::Result;
use crate::pytext;
use crate::strings::unicode;

/// Optional arguments of [`array2string_with`]. `None` takes the value of the active
/// [print options](super::get_printoptions).
#[derive(Clone, Debug)]
pub struct Array2StringOpts {
    pub max_line_width: Option<isize>,
    pub precision: Option<isize>,
    /// The print option `suppress`.
    pub suppress_small: Option<bool>,
    /// Goes between the elements.
    pub separator: String,
    /// Text that the caller puts in front: later lines are indented by its length.
    pub prefix: String,
    pub formatter: Option<Formatters>,
    pub threshold: Option<f64>,
    pub edgeitems: Option<isize>,
    pub sign: Option<Sign>,
    pub floatmode: Option<FloatMode>,
    /// Text that the caller appends: lines are shorter by its length.
    pub suffix: String,
    pub legacy: Option<Legacy>,
    /// Identifies the array object, so that object arrays that contain themselves are found
    /// out: the address of the Python object. Without it, arrays with the same memory and
    /// layout count as the same.
    pub identity: Option<usize>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for Array2StringOpts {
    fn default() -> Self {
        Array2StringOpts {
            max_line_width: None,
            precision: None,
            suppress_small: None,
            separator: " ".to_owned(),
            prefix: String::new(),
            formatter: None,
            threshold: None,
            edgeitems: None,
            sign: None,
            floatmode: None,
            suffix: String::new(),
            legacy: None,
            identity: None,
            __more: (),
        }
    }
}

/// Optional arguments of [`array_repr_with`]. `None` takes the value of the active
/// [print options](super::get_printoptions).
#[derive(Clone, Debug)]
pub struct ArrayReprOpts {
    pub max_line_width: Option<isize>,
    pub precision: Option<isize>,
    pub suppress_small: Option<bool>,
    /// What to call the array: the name of its class if that is not `ndarray`.
    pub class_name: String,
    /// See [`Array2StringOpts::identity`].
    pub identity: Option<usize>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ArrayReprOpts {
    fn default() -> Self {
        ArrayReprOpts {
            max_line_width: None,
            precision: None,
            suppress_small: None,
            class_name: "array".to_owned(),
            identity: None,
            __more: (),
        }
    }
}

/// Optional arguments of [`array_str_with`]. `None` takes the value of the active
/// [print options](super::get_printoptions).
#[derive(Clone, Debug, Default)]
pub struct ArrayStrOpts {
    pub max_line_width: Option<isize>,
    pub precision: Option<isize>,
    pub suppress_small: Option<bool>,
    /// See [`Array2StringOpts::identity`].
    pub identity: Option<usize>,
    #[doc(hidden)]
    pub __more: (),
}

/// What makes an array the same one again.
#[derive(Clone, PartialEq)]
enum Identity {
    Object(usize),
    Memory(*mut u8, Dims, Strides, DType),
}

thread_local! {
    /// The arrays whose text is being made.
    static ACTIVE: RefCell<Vec<Identity>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` unless it is running already for this array.
fn guarded(identity: Identity, f: impl FnOnce() -> Result<String>) -> Result<String> {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            // Dropped outside of the borrow.
            let _identity = ACTIVE.with_borrow_mut(|active| active.pop());
        }
    }
    // Dtypes can hold objects, whose comparison must not run during the borrow.
    let active = ACTIVE.with_borrow(Vec::clone);
    if active.contains(&identity) {
        return Ok("...".to_owned());
    }
    ACTIVE.with_borrow_mut(|active| active.push(identity));
    let _pop = Pop;
    f()
}

/// Text of the elements of an array: `np.array2string(a)`.
pub fn array2string(a: &NdArray) -> Result<String> {
    array2string_with(a, &Array2StringOpts::default())
}

/// `np.array2string` with all options.
///
/// Raises `ValueError` for a negative precision if there are floats to print, and whatever a
/// custom formatter fails with. Like NumPy, raises `AttributeError` for a Python object or a
/// `StringDType` string without axes if the threshold is below 1.
///
/// ```
/// use rustynumpy_core::printing::{Array2StringOpts, array2string_with};
/// use rustynumpy_core::NdArray;
///
/// let a = NdArray::from([1e-16, 1.0, 2.0]);
/// let opts = Array2StringOpts {
///     precision: Some(2),
///     separator: ",".to_owned(),
///     suppress_small: Some(true),
///     ..Default::default()
/// };
/// assert_eq!(array2string_with(&a, &opts).unwrap(), "[0.,1.,2.]");
/// ```
pub fn array2string_with(a: &NdArray, opts: &Array2StringOpts) -> Result<String> {
    check_threshold(opts.threshold)?;
    let active = current()?;
    let mut element = ElementOptions::new(&active);
    element.precision = opts.precision.unwrap_or(element.precision);
    element.threshold = opts.threshold.unwrap_or(element.threshold);
    element.edgeitems = opts.edgeitems.unwrap_or(element.edgeitems);
    element.suppress = opts.suppress_small.unwrap_or(element.suppress);
    element.sign = opts.sign.unwrap_or(element.sign);
    element.floatmode = opts.floatmode.unwrap_or(element.floatmode);
    element.legacy = opts.legacy.unwrap_or(element.legacy);
    if opts.formatter.is_some() {
        element.formatter = opts.formatter.clone();
    }
    let mut width = opts.max_line_width.unwrap_or(active.linewidth);
    if element.legacy <= Legacy::V1_13 {
        if a.ndim() == 0 && !a.dtype().has_fields() {
            return item_text(a, TextKind::Repr);
        }
    } else {
        width = width.saturating_sub(char_len(&opts.suffix) as isize);
    }
    if a.size() == 0 {
        return Ok("[]".to_owned());
    }
    let identity = match opts.identity {
        Some(id) => Identity::Object(id),
        None => Identity::Memory(
            a.data_ptr(),
            Dims::from_slice(a.shape()),
            Strides::from_slice(a.strides()),
            a.dtype().clone(),
        ),
    };
    guarded(identity, || {
        let summarise = a.size() as f64 > element.threshold;
        let data =
            if summarise { Elements::corners(a, element.edgeitems)? } else { Elements::all(a) };
        let format = ElementFormat::new(&data, &element)?;
        let layout = Layout {
            separator: &opts.separator,
            edgeitems: element.edgeitems,
            summarise,
            legacy: element.legacy,
        };
        let indent = 1 + char_len(&opts.prefix);
        layout.rows(a, 0, a.data_ptr(), indent, width, &mut |p| {
            let mut text = String::new();
            // SAFETY: the layout calls this for the elements of `a`.
            unsafe { format.write(&mut text, p)? };
            Ok(text)
        })
    })
}

/// `repr(a)`, as a call that makes the array: `array([1., 2.], dtype=float32)`.
pub fn array_repr(a: &NdArray) -> Result<String> {
    array_repr_with(a, &ArrayReprOpts::default())
}

/// `np.array_repr` with all options.
///
/// ```
/// use rustynumpy_core::printing::{ArrayReprOpts, array_repr_with};
/// use rustynumpy_core::NdArray;
///
/// let a = NdArray::from([1e-6, 4e-7, 2.0, 3.0]);
/// let opts =
///     ArrayReprOpts { precision: Some(6), suppress_small: Some(true), ..Default::default() };
/// assert_eq!(
///     array_repr_with(&a, &opts).unwrap(),
///     "array([0.000001, 0.      , 2.      , 3.      ])"
/// );
/// ```
pub fn array_repr_with(a: &NdArray, opts: &ArrayReprOpts) -> Result<String> {
    let active = current()?;
    if let Some(f) = &active.override_repr {
        return (f.0)(a);
    }
    let width = opts.max_line_width.unwrap_or(active.linewidth);
    let dtype = a.dtype();
    let old = active.legacy <= Legacy::V1_13;
    let prefix = format!("{}(", opts.class_name);
    let has_names = dtype.fields().is_some_and(|f| !f.is_empty());
    let text = if old && a.ndim() == 0 && !has_names {
        item_text(a, TextKind::Repr)?
    } else {
        let opts = Array2StringOpts {
            max_line_width: Some(width),
            precision: opts.precision,
            suppress_small: opts.suppress_small,
            separator: ", ".to_owned(),
            prefix: prefix.clone(),
            suffix: ")".to_owned(),
            identity: opts.identity,
            ..Default::default()
        };
        array2string_with(a, &opts)?
    };

    let mut extras = Vec::new();
    // NumPy means to do this from version 2.2 on, but compares with a wrong number.
    let summarised = active.legacy > Legacy::V2_2 && a.size() as f64 > active.threshold;
    if a.size() == 0 && a.shape() != [0] || summarised {
        extras.push(format!("shape={}", fmt_tuple(a.shape())));
    }
    if a.size() == 0 || !dtype_is_implied(dtype)? {
        extras.push(format!("dtype={}", dtype_short_repr(dtype)));
    }
    if extras.is_empty() {
        return Ok(format!("{prefix}{text})"));
    }
    let text = format!("{prefix}{text},");
    let extras = format!("{})", extras.join(", "));
    let last_line = &text[text.rfind('\n').map_or(0, |i| i + 1)..];
    let new_line = match old {
        true => dtype.num().is_flexible(),
        false => (char_len(last_line) + char_len(&extras) + 1) as isize > width,
    };
    Ok(match new_line {
        true => format!("{text}\n{:1$}{extras}", "", char_len(&prefix)),
        false => format!("{text} {extras}"),
    })
}

/// `str(a)`: the elements alone, or the text of the scalar if there are no axes.
pub fn array_str(a: &NdArray) -> Result<String> {
    array_str_with(a, &ArrayStrOpts::default())
}

/// `np.array_str` with all options.
pub fn array_str_with(a: &NdArray, opts: &ArrayStrOpts) -> Result<String> {
    if a.ndim() == 0 {
        let has_names = a.dtype().fields().is_some_and(|f| !f.is_empty());
        return match legacy_mode()? <= Legacy::V1_13 && !has_names {
            true => item_text(a, TextKind::Str),
            false => text_of(a, TextKind::Str),
        };
    }
    let opts = Array2StringOpts {
        max_line_width: opts.max_line_width,
        precision: opts.precision,
        suppress_small: opts.suppress_small,
        identity: opts.identity,
        ..Default::default()
    };
    array2string_with(a, &opts)
}

/// `format(a, spec)`. Only arrays without axes can be formatted with a `spec`.
pub fn array_format(a: &NdArray, spec: &str) -> Result<String> {
    if a.ndim() == 0 {
        let item = match a.dtype().num() {
            // SAFETY: the address of the only element.
            TypeNum::VString => unsafe { present_text(a.dtype(), a.data_ptr())? },
            _ => a.to_scalar()?,
        };
        return scalar_format(&item, spec);
    }
    if !spec.is_empty() {
        bail!(Type, "unsupported format string passed to numpy.ndarray.__format__");
    }
    array_str(a)
}

/// Does the text of the elements of an array tell its dtype?
///
/// ```
/// use rustynumpy_core::printing::dtype_is_implied;
///
/// assert!(dtype_is_implied("i8").unwrap());
/// assert!(!dtype_is_implied("i4").unwrap());
/// ```
pub fn dtype_is_implied(dtype: impl IntoDType) -> Result<bool> {
    let dtype = dtype.into_dtype()?;
    if dtype.has_fields() || !dtype.is_native() || dtype.scalar_type().is_some() {
        return Ok(false);
    }
    Ok(match dtype.num() {
        TypeNum::Bool => legacy_mode()? > Legacy::V1_13,
        num => matches!(num, TypeNum::Long | TypeNum::Double | TypeNum::CDouble),
    })
}

/// Short text of a dtype that gives the same dtype again: `int32`, `'<U5'`, `[('a', '<i4')]`.
pub fn dtype_short_repr(dtype: &DType) -> String {
    let modern = match dtype.class() {
        DTypeClass::Concrete(TypeNum::VString) => true,
        DTypeClass::User(u) => !u.get().is_legacy(),
        _ => false,
    };
    if modern {
        return format!("{dtype:?}");
    }
    if dtype.has_fields() {
        return dtype.to_string();
    }
    if dtype.num().is_flexible() || !dtype.is_native() {
        return format!("'{dtype}'");
    }
    let name = dtype.name();
    let is_variable = name.chars().next().is_some_and(|c| unicode::is_alpha(c as u32))
        && name.chars().all(|c| unicode::is_alnum(c as u32));
    if name.is_empty() || is_variable {
        return name;
    }
    pytext::repr_str(&name.chars().map(u32::from).collect::<Vec<_>>())
}
