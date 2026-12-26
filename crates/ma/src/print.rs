//! Text of masked arrays: `__str__`, `__repr__` and `__format__` in `ma/core.py`, and
//! `masked_print_option`.
//!
//! NumPy turns the array into one of Python objects, puts `masked_print_option` in place of the
//! masked elements, and prints that. Here `array2string` gets an array of numbers in the same
//! shape and with the same fields, and a formatter that looks up the text of each element: the
//! `repr` of the Python object, or the text for masked elements.

use std::fmt;
use std::sync::{PoisonError, RwLock};

use rustynumpy_core::create::{self, CopytoOpts, Nested, arange};
use rustynumpy_core::object;
use rustynumpy_core::printing::{
    self, Array2StringOpts, FormatFn, FormatterKey, Formatters, Legacy, array_format, array_repr,
    array_str, array2string_with, dtype_is_implied, dtype_short_repr, get_printoptions, item_repr,
    item_str, scalar_repr, scalar_str,
};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, Index, NdArray, Order, Result, Scalar, TypeNum, bail};

use crate::array::{MVoid, MaskedArray, MaskedConstant, MaskedValue, truth};
use crate::masks::{Mask, field_names, is_structured, replace_dtype_fields};

/// The type of [`MASKED_PRINT_OPTION`].
pub struct MaskedPrintOption {
    /// The text, `--` if there is none, and whether masked elements are hidden.
    state: RwLock<(Option<String>, bool)>,
}

/// How masked elements look in the text of arrays (`np.ma.masked_print_option`): `--` by default.
/// The setting is shared by all threads.
///
/// ```standalone_crate
/// use rustynumpy_ma::MaskedArray;
/// use rustynumpy_ma::array::MASKED_PRINT_OPTION;
/// let x = MaskedArray::with_mask([1i64, 2, 3], [false, true, false])?;
/// assert_eq!(x.to_string(), "[1 -- 3]");
/// MASKED_PRINT_OPTION.set_display("N/A");
/// assert_eq!(x.to_string(), "[1 N/A 3]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub static MASKED_PRINT_OPTION: MaskedPrintOption =
    MaskedPrintOption { state: RwLock::new((None, true)) };

impl MaskedPrintOption {
    fn read<R>(&self, f: impl FnOnce(&(Option<String>, bool)) -> R) -> R {
        f(&self.state.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// The text for masked elements.
    pub fn display(&self) -> String {
        self.read(|(text, _)| text.clone()).unwrap_or_else(|| "--".to_owned())
    }

    /// Set the text for masked elements.
    pub fn set_display(&self, text: impl Into<String>) {
        let text = Some(text.into());
        self.state.write().unwrap_or_else(PoisonError::into_inner).0 = text;
    }

    /// Is the text used at all?
    pub fn enabled(&self) -> bool {
        self.read(|(_, enabled)| *enabled)
    }

    /// Use the text, or, with `false`, show the [fill value](MaskedArray::fill_value) for masked
    /// elements. Records ([`MVoid`]) and the constant always use it.
    pub fn enable(&self, enabled: bool) {
        self.state.write().unwrap_or_else(PoisonError::into_inner).1 = enabled;
    }
}

impl fmt::Display for MaskedPrintOption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.display())
    }
}
impl fmt::Debug for MaskedPrintOption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Options of [`MaskedArray::to_str_with`] and [`MaskedArray::to_repr_with`].
#[derive(Clone, Debug)]
pub struct MaTextOpts {
    /// What the data are called: the name of their class if that is not `ndarray`. The `repr` is
    /// `masked_array(..)` for `array`.
    pub class_name: String,
    /// Longer axes of masked arrays with several dimensions lose their middle before anything
    /// else happens (`_print_width`).
    pub print_width: usize,
    /// The same for arrays with one dimension (`_print_width_1d`).
    pub print_width_1d: usize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaTextOpts {
    fn default() -> Self {
        MaTextOpts {
            class_name: "array".to_owned(),
            print_width: 100,
            print_width_1d: 1500,
            __more: (),
        }
    }
}

/// The elements of one dtype without fields: the whole array, or a field.
struct Leaf {
    /// Number of the first element.
    first: i64,
    data: NdArray,
    mask: NdArray,
}

/// The text of every element by its number.
struct Texts {
    leaves: Vec<Leaf>,
    /// For masked elements.
    display: String,
    /// A formatter of the user for objects.
    user: Option<FormatFn>,
}

impl Texts {
    /// `repr` of element number `i`, as an object.
    fn repr(&self, i: i64) -> Result<String> {
        let leaf = &self.leaves[self.leaves.partition_point(|leaf| leaf.first <= i) - 1];
        let mut rest = (i - leaf.first) as usize;
        let mut index = vec![Index::Int(0); leaf.data.ndim()];
        for (entry, &n) in index.iter_mut().zip(leaf.data.shape()).rev() {
            *entry = Index::Int((rest % n) as isize);
            rest /= n;
        }
        if leaf.mask.index(&index)?.item::<bool>()? {
            return match &self.user {
                Some(f) => {
                    let text = Scalar::from(self.display.as_str());
                    f(&Scalar::Object(object::runtime().from_scalar(&text)?))
                }
                None => Ok(self.display.clone()),
            };
        }
        let element = leaf.data.index(&index)?;
        match (&self.user, element.to_scalar()?) {
            (Some(f), v @ Scalar::Object(_)) => f(&v),
            (Some(f), _) => {
                // SAFETY: the address of the only element, which `element` keeps alive.
                let item = unsafe { object::runtime().load(element.dtype(), element.data_ptr())? };
                f(&Scalar::Object(item))
            }
            // Lists inside of arrays must not look like more dimensions.
            (None, Scalar::Object(v)) if object::runtime().type_name(&v) == "list" => {
                Ok(format!("list({})", object::runtime().repr(&v)?))
            }
            // Python has no such numbers: they are objects of NumPy.
            (None, v @ (Scalar::LongDouble(_) | Scalar::CLongDouble(_))) => scalar_repr(&v),
            (None, _) => item_repr(&element),
        }
    }
}

/// Something that only the thread uses which made it, although its type asks for more.
struct SameThread<T>(T);

impl<T> SameThread<T> {
    fn get(&self) -> &T {
        &self.0
    }
}
// SAFETY: `Marked::into_text` makes these and gives them to `array2string_with`, which uses and
// drops them on the same thread before it returns.
unsafe impl<T> Send for SameThread<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SameThread<T> {}

/// An array with masked elements on its way to a text.
struct Marked {
    /// Numbers of the elements, in the shape and with the fields of the data.
    numbers: NdArray,
    leaves: Vec<Leaf>,
}

impl Marked {
    fn new(data: &NdArray, mask: &NdArray) -> Result<Marked> {
        let numbers =
            create::zeros(data.shape(), replace_dtype_fields(data.dtype(), &DType::I64)?)?;
        let (mut leaves, mut next) = (Vec::new(), 0);
        collect_leaves(&numbers, data, mask, &mut leaves, &mut next)?;
        Ok(Marked { numbers, leaves })
    }

    /// `np.array2string` of the array of objects.
    fn into_text(self, opts: Array2StringOpts) -> Result<String> {
        let user = get_printoptions()?.formatter;
        let user = user.and_then(|f| {
            f.get(FormatterKey::Object).or_else(|| f.get(FormatterKey::All)).cloned()
        });
        let display = MASKED_PRINT_OPTION.display();
        let texts = SameThread(Texts { leaves: self.leaves, display, user });
        let formatter = Formatters::new().with(FormatterKey::Int, move |i| match i {
            Scalar::I64(i) | Scalar::LongLong(i) => texts.get().repr(*i),
            other => scalar_repr(other),
        });
        array2string_with(&self.numbers, &Array2StringOpts { formatter: Some(formatter), ..opts })
    }

    /// Only NumPy's own elements have a dtype, which `array2string` wants to know of a single
    /// object that it is about to shorten.
    fn check_dtype_attribute(&self) -> Result<()> {
        if self.numbers.ndim() > 0 || get_printoptions()?.threshold >= 1.0 {
            return Ok(());
        }
        for leaf in self.leaves.iter().filter(|leaf| leaf.data.ndim() == 0) {
            let class = match leaf.data.to_scalar()? {
                _ if leaf.mask.item::<bool>()? => "_MaskedPrintOption".to_owned(),
                Scalar::LongDouble(_) | Scalar::CLongDouble(_) => continue,
                Scalar::Object(v) => {
                    if object::runtime().get_attr(&v, "dtype")?.is_some() {
                        continue;
                    }
                    object::runtime().type_name(&v)
                }
                Scalar::Bool(_) => "bool".to_owned(),
                Scalar::Str(_) => "str".to_owned(),
                Scalar::Bytes(_) | Scalar::Void(_) => "bytes".to_owned(),
                Scalar::DateTime(..) | Scalar::TimeDelta(..) => {
                    let text = item_repr(&leaf.data)?;
                    match text.split_once('(') {
                        Some((class, _)) => class.to_owned(),
                        None if text == "None" => "NoneType".to_owned(),
                        None => "int".to_owned(),
                    }
                }
                _ if leaf.data.dtype().num().is_integer() => "int".to_owned(),
                _ if leaf.data.dtype().num().is_float() => "float".to_owned(),
                _ => "complex".to_owned(),
            };
            bail!(Attribute, "'{class}' object has no attribute 'dtype'");
        }
        Ok(())
    }

    /// `str` of the array of objects.
    fn into_str(self) -> Result<String> {
        if self.numbers.ndim() > 0 || self.numbers.dtype().has_fields() {
            return self.into_text(Array2StringOpts::default());
        }
        let leaf = &self.leaves[0];
        match (leaf.mask.item::<bool>()?, leaf.data.dtype().num()) {
            (true, _) => Ok(MASKED_PRINT_OPTION.display()),
            (false, TypeNum::LongDouble | TypeNum::CLongDouble) => {
                scalar_str(&leaf.data.to_scalar()?)
            }
            (false, _) => item_str(&leaf.data),
        }
    }
}

/// Number the elements of `data`, field by field.
fn collect_leaves(
    numbers: &NdArray,
    data: &NdArray,
    mask: &NdArray,
    out: &mut Vec<Leaf>,
    next: &mut i64,
) -> Result<()> {
    if is_structured(data.dtype()) {
        if !is_structured(mask.dtype()) {
            if mask.ndim() == 0 && mask.dtype().num().is_bool() {
                // The mask of a record that was given a value like this one.
                bail!(Index, "invalid index to scalar variable.");
            }
            bail!(
                Index,
                "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and \
                 integer or boolean arrays are valid indices"
            );
        }
        for name in field_names(data.dtype()) {
            let field = |a: &NdArray| a.field_view(&name);
            collect_leaves(&field(numbers)?, &field(data)?, &field(mask)?, out, next)?;
        }
        return Ok(());
    }
    let first = *next;
    *next += data.size() as i64;
    numbers.assign(&arange(first, *next, 1)?.reshape(data.shape())?)?;
    let hidden = create::zeros(data.shape(), DType::BOOL)?;
    if mask.ndim() == 0 && mask.dtype().num() == TypeNum::Void {
        // Records can have a mask that is no truth value, but a scalar with some bytes.
        if mask.dtype().has_fields() {
            bail!(Type, "Cannot cast array data from {:?} to dtype('bool').", mask.dtype());
        }
        hidden.fill(mask.tobytes(Order::C)?.iter().any(|&b| b != 0))?;
    } else if mask.ndim() == 0 {
        hidden.fill(truth(mask)?)?;
    } else {
        let opts = CopytoOpts { where_: Some(mask.clone()), ..Default::default() };
        create::copyto_with(&hidden, true, &opts)?;
    }
    if matches!(data.dtype().num(), TypeNum::DateTime | TypeNum::TimeDelta) {
        // NumPy makes objects of masked elements too, and not every time can become one.
        let data = data.ravel()?;
        for i in 0..data.size() {
            item_repr(&data.i(i)?)?;
        }
    }
    out.push(Leaf { first, data: data.clone(), mask: hidden });
    Ok(())
}

/// `str` or `repr` of a fill value, which is a scalar unless it has dimensions.
fn fill_text(fill: &NdArray, repr: bool) -> Result<String> {
    match (fill.ndim(), repr) {
        (0, false) => scalar_str(&fill.to_scalar()?),
        (0, true) => scalar_repr(&fill.to_scalar()?),
        (_, false) => array_str(fill),
        (_, true) => array_repr(fill),
    }
}

/// What takes the place of the array while it is printed (`_insert_masked_print`).
enum Shown {
    Plain(NdArray),
    Marked(Marked),
}

impl MaskedArray {
    fn shown(&self, opts: &MaTextOpts) -> Result<Shown> {
        if !MASKED_PRINT_OPTION.enabled() {
            let fill = self.fill_value()?;
            let fill = if fill.ndim() == 0 { Nested::Scalars(fill) } else { Nested::Array(fill) };
            return Ok(Shown::Plain(self.filled(fill)?));
        }
        let Mask::Array(mask) = self.mask() else { return Ok(Shown::Plain(self.data().clone())) };
        let (mut data, mut mask) = (self.data().clone(), mask.clone());
        let width = if self.ndim() > 1 { opts.print_width } else { opts.print_width_1d };
        for axis in 0..self.ndim() {
            let (n, half) = (data.shape()[axis], (width / 2) as isize);
            if n <= width {
                continue;
            }
            let cut = |a: &NdArray| -> Result<NdArray> {
                let part = |entry: Index| {
                    let mut index = vec![Index::from(..); axis];
                    index.push(entry);
                    a.index(&index)
                };
                // Without `half`, the second part is everything.
                let end = if half == 0 { Index::from(..) } else { Index::from(-half..) };
                create::concatenate(&[part((..half).into())?, part(end)?], axis as isize)
            };
            (data, mask) = (cut(&data)?, cut(&mask)?);
        }
        Ok(Shown::Marked(Marked::new(&data, &mask)?))
    }

    /// `str(x)`, which [`Display`](fmt::Display) gives as well: the elements, with
    /// [`MASKED_PRINT_OPTION`] for the masked ones.
    pub fn to_str(&self) -> Result<String> {
        self.to_str_with(&MaTextOpts::default())
    }

    /// [`MaskedArray::to_str`] with options.
    pub fn to_str_with(&self, opts: &MaTextOpts) -> Result<String> {
        match self.shown(opts)? {
            Shown::Plain(a) => array_str(&a),
            Shown::Marked(a) => a.into_str(),
        }
    }

    /// `repr(x)`, which [`Debug`](fmt::Debug) gives as well.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([1i64, 2, 3], [false, true, false])?;
    /// let text = "\
    /// masked_array(data=[1, --, 3],
    ///              mask=[False,  True, False],
    ///        fill_value=999999)";
    /// assert_eq!(x.to_repr()?, text);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn to_repr(&self) -> Result<String> {
        self.to_repr_with(&MaTextOpts::default())
    }

    /// [`MaskedArray::to_repr`] with options.
    pub fn to_repr_with(&self, opts: &MaTextOpts) -> Result<String> {
        let name = &opts.class_name;
        if get_printoptions()?.legacy <= Legacy::V1_13 {
            return self.legacy_repr(opts);
        }
        let mask = match self.mask() {
            Mask::NoMask => NdArray::from_elem(false),
            Mask::Array(m) => m.clone(),
        };
        let all_masked = |m: &NdArray| m.all(None)?.item::<bool>();
        let dtype_needed =
            !dtype_is_implied(self.dtype())? || all_masked(&mask)? || self.size() == 0;
        let keys = &["data", "mask", "fill_value", "dtype"][..if dtype_needed { 4 } else { 3 }];
        // The first line starts with the name if there is only one row, which later lines follow.
        let one_row =
            self.shape().split_last().is_none_or(|(_, outer)| outer.iter().all(|&n| n == 1));
        let start = format!("masked_{name}(");
        let width = start.chars().count() + "data".len();
        let indent = |key: &str| match (one_row, key) {
            (false, _) => "  ".to_owned(),
            (true, "data") => start.clone(),
            (true, key) => " ".repeat(width.saturating_sub(key.len()).max(2)),
        };
        let text_opts = |key: &str| Array2StringOpts {
            separator: ", ".to_owned(),
            prefix: format!("{}{key}=", indent(key)),
            suffix: ",".to_owned(),
            ..Default::default()
        };
        let mut lines = Vec::with_capacity(keys.len());
        for &key in keys {
            let text = match key {
                "data" => match self.shown(opts)? {
                    Shown::Plain(a) => array2string_with(&a, &text_opts(key))?,
                    Shown::Marked(a) => {
                        a.check_dtype_attribute()?;
                        a.into_text(text_opts(key))?
                    }
                },
                "mask" => array2string_with(&mask, &text_opts(key))?,
                "fill_value" => self.fill_value_repr()?,
                _ => dtype_short_repr(self.dtype()),
            };
            lines.push(format!("{}{key}={text}", indent(key)));
        }
        let prefix = if one_row { String::new() } else { format!("{start}\n") };
        Ok(format!("{prefix}{})", lines.join(",\n")))
    }

    fn fill_value_repr(&self) -> Result<String> {
        let fill = self.fill_value()?;
        let (kind, dtype) = (fill.dtype().kind(), self.dtype());
        if matches!(kind, 'S' | 'U') && kind == dtype.kind() {
            if fill.size() != 1 {
                bail!(Value, "can only convert an array of size 1 to a Python scalar");
            }
            return item_repr(&fill);
        }
        fill_text(&fill, fill.dtype() != dtype || dtype.num() == TypeNum::Object)
    }

    /// The text of NumPy 1.13, which ends with a newline.
    fn legacy_repr(&self, opts: &MaTextOpts) -> Result<String> {
        let name = &opts.class_name;
        let indent = " ".repeat(name.chars().count());
        let data = self.to_str_with(opts)?;
        let mask = match self.mask() {
            Mask::NoMask => "False".to_owned(),
            Mask::Array(m) => array_str(m)?,
        };
        let fill = fill_text(&self.fill_value()?, false)?;
        // Several rows start on a line of their own.
        let gap = if self.ndim() > 1 { "\n " } else { " " };
        let mut text = format!(
            "masked_{name}(data ={gap}{data},\n{indent}        mask ={gap}{mask},\n\
             {indent}  fill_value = {fill}"
        );
        if !field_names(self.dtype()).is_empty() {
            text.push_str(&format!(",\n{indent}       dtype = {}", self.dtype()));
        }
        text.push_str(")\n");
        Ok(text)
    }

    /// `format(x, spec)`. Without a `spec` this is `str(x)`, but an array without dimensions shows
    /// its value even if that is masked. Only such arrays take a `spec`.
    pub fn format(&self, spec: &str) -> Result<String> {
        if self.ndim() == 0 {
            return array_format(self.data(), spec);
        }
        if !spec.is_empty() {
            bail!(Type, "unsupported format string passed to MaskedArray.__format__");
        }
        self.to_str()
    }
}

impl MVoid {
    /// `str(r)` and `repr(r)`, which are the same: the fields, with
    /// [`MASKED_PRINT_OPTION`] for the masked ones.
    pub fn to_str(&self) -> Result<String> {
        match self.mask() {
            Mask::NoMask => array_str(self.data()),
            Mask::Array(m) => Marked::new(self.data(), m)?.into_str(),
        }
    }

    /// `format(r, spec)`, which shows the values of masked fields too.
    pub fn format(&self, spec: &str) -> Result<String> {
        self.as_array().format(spec)
    }
}

impl MaskedConstant {
    /// `format(np.ma.masked, spec)`: the text for masked elements. A `spec` is ignored with a
    /// `FutureWarning`.
    pub fn format(self, spec: &str) -> Result<String> {
        if !spec.is_empty() {
            warnings::warn(
                Category::Future,
                "Format strings passed to MaskedConstant are ignored, but in future may error or \
                 produce different behavior",
            )?;
        }
        Ok(self.to_string())
    }
}

/// Write a text, or what went wrong with it, because the traits must not fail.
fn write_or_error(f: &mut fmt::Formatter<'_>, text: Result<String>) -> fmt::Result {
    match text {
        Ok(text) => f.pad(&text),
        Err(e) => write!(f, "<unprintable: {e}>"),
    }
}

/// `str(x)`; see [`MaskedArray::to_str`]. Errors become part of the text.
impl fmt::Display for MaskedArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_str())
    }
}
/// `repr(x)`; see [`MaskedArray::to_repr`]. Errors become part of the text.
impl fmt::Debug for MaskedArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_repr())
    }
}
/// `str(r)`; see [`MVoid::to_str`]. Errors become part of the text.
impl fmt::Display for MVoid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_str())
    }
}
/// `repr(r)`, the same as `str(r)`.
impl fmt::Debug for MVoid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
/// `str(np.ma.masked)`
impl fmt::Display for MaskedConstant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&MASKED_PRINT_OPTION, f)
    }
}
/// `repr(np.ma.masked)`
impl fmt::Debug for MaskedConstant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad("masked")
    }
}
/// `str(v)` of whatever this is.
impl fmt::Display for MaskedValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MaskedValue::Masked => MaskedConstant.fmt(f),
            MaskedValue::Value(a) if a.ndim() == 0 => {
                write_or_error(f, a.to_scalar().and_then(|v| printing::scalar_str(&v)))
            }
            MaskedValue::Value(a) => fmt::Display::fmt(a, f),
            MaskedValue::Array(a) => fmt::Display::fmt(a, f),
            MaskedValue::Record(r) => fmt::Display::fmt(r, f),
        }
    }
}
